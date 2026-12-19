"""Optional stateless DLSS-NR experiment for local RGB PNGs. See NR.md for setup."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import struct
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from dlssnr import video
from dlssnr.deployment import prepare_frontend


CHECKPOINTS = {"small31": "dlss5_nr_small31.pt", "legacy71": "dlss5_nr_fp8.pt"}


def configure(pipe, tone, structure):
    # FPreprocessParameters from the pinned CUDA implementation. Its defaults
    # are example values. Use style 0 and equal skin / non-skin strengths.
    cfg = pipe.pre_configuration.clone()
    fields = struct.Struct("<5f")
    if cfg.numel() != 264 or fields.unpack_from(cfg.numpy(), 172) != (.25, .5, .25, -1., -1.):
        raise RuntimeError("Unknown DLSS-NR frontend ABI. Check the pinned revision.")
    fields.pack_into(cfg.numpy(), 172, tone, structure, 0., structure, structure)
    pipe.pre_configuration = cfg
    pipe.pre = prepare_frontend(video.PREPROCESS_NAMES[pipe.precision], cfg,
                                list(pipe.pre_inputs), list(pipe.pre_outputs))


def load_sr(path):
    # Real-ESRGAN general-x4v3 uses 33 Conv/PReLU pairs and a subpixel head.
    layers = []
    for i in range(33):
        layers.extend((nn.Conv2d(64 if i else 3, 64, 3, padding=1), nn.PReLU(64)))
    layers.append(nn.Conv2d(64, 48, 3, padding=1))
    net = nn.Sequential(*layers)
    state = torch.load(path, map_location="cpu", weights_only=True)["params"]
    net.load_state_dict({k.removeprefix("body."): v for k, v in state.items()})
    return net.eval().to(device="cuda", dtype=torch.half, memory_format=torch.channels_last)


def upscale(net, rgb):
    x = rgb.permute(2, 0, 1).unsqueeze(0)
    if net is None:
        y = F.interpolate(x, scale_factor=1.5, mode="bicubic", align_corners=False)
        return y[0].permute(1, 2, 0).clamp_(0, 1)
    x = x.half()
    y = F.pixel_shuffle(net(x), 4)
    y.add_(F.interpolate(x, scale_factor=4, mode="nearest")).clamp_(0, 1)
    # 2560x1440 -> 3840x2160. Area filtering keeps fine textures when reducing 4x.
    y = F.interpolate(y, scale_factor=1.5 / 4, mode="area")
    return y[0].permute(1, 2, 0).float()


def export(rgb, path):
    if not torch.isfinite(rgb).all().item():
        raise ValueError(f"Nonfinite RGB in {path}")
    pixels = rgb.mul(255).round_().clamp_(0, 255).byte().contiguous().cpu().numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        Image.fromarray(pixels).save(f, format="PNG", compress_level=1)


def bench(fn, repeats):
    # One preflight with validation precedes the warmups.
    for _ in range(3):
        fn()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(repeats + 1)]
    for event in events[:-1]:
        event.record()
        fn()
    events[-1].record()
    events[-1].synchronize()
    return round(median(a.elapsed_time(b) for a, b in zip(events, events[1:])), 3)


@torch.inference_mode()
def process(args):
    weights = video.load_native_model(args.weights / CHECKPOINTS[args.model], model=args.model)
    sr = load_sr(args.sr) if args.sr else None
    resize = args.sr or args.bicubic
    pipe = None
    for path in args.inputs:
        start = perf_counter()
        with Image.open(path) as image:
            pixels = np.array(image.convert("RGB"))
        h, w = pixels.shape[:2]
        if resize:
            if sorted((h, w)) != [1440, 2560]:
                raise ValueError("Upscaling requires 2560x1440 or 1440x2560")
            h, w = h * 3 // 2, w * 3 // 2
        stats = dict(image=path.name, model=args.model, size=f"{w}x{h}", seed=args.seed,
                     tone=args.tone, structure=args.structure, repeats=args.benchmark,
                     upscale="realesr" if args.sr else "bicubic" if args.bicubic else None)
        if pipe is None or pipe.current.shape[:2] != (h, w):
            del pipe
            torch.cuda.empty_cache()
            pipe = video.FramePipeline(model=args.model, precision="fp8", weights=weights,
                                       valid_width=w, valid_height=h, seed=args.seed)
            configure(pipe, args.tone, args.structure)
        torch.cuda.reset_peak_memory_stats()
        source = torch.from_numpy(pixels).to("cuda").float().div_(255)
        rgb = upscale(sr, source) if resize else source
        pipe.current[..., :3].copy_(rgb)
        pipe.current[..., 3].fill_(1.)
        pipe.run()
        result = pipe.valid_rgb()
        export(result, args.output / (path.stem + ".png"))
        stats["file_ms"] = round(1000 * (perf_counter() - start), 2)
        stats["peak_torch_mib"] = torch.cuda.max_memory_allocated() // 2**20
        if args.save_sr:
            export(rgb, args.save_sr / (path.stem + ".png"))
        if args.benchmark:
            stats["nr_ms"] = bench(lambda: pipe.run(validate=False), args.benchmark)
            if resize:
                stats["sr_ms"] = bench(lambda frame=source: upscale(sr, frame), args.benchmark)
        print(json.dumps(stats), flush=True)
        del source, rgb, result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", choices=CHECKPOINTS, default="small31")
    parser.add_argument("--weights", type=Path,
                        default=Path(os.getenv("H3_MODELS", "models")) / "dlssnr")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--tone", type=float, default=0.)
    parser.add_argument("--structure", type=float, default=1.)
    parser.add_argument("--benchmark", type=int, default=0, metavar="REPEATS")
    scaling = parser.add_mutually_exclusive_group()
    scaling.add_argument("--bicubic", action="store_true", help="Use bicubic as the 1440p control")
    scaling.add_argument("--sr", type=Path, help="Optional realesr-general-x4v3.pth for 1440p input")
    parser.add_argument("--save-sr", type=Path, help="Also save SR output before neural rendering")
    args = parser.parse_args()
    if args.save_sr and not (args.sr or args.bicubic):
        parser.error("--save-sr requires --sr or --bicubic")
    if args.benchmark < 0 or not all(0 <= v <= 2 for v in (args.tone, args.structure)):
        parser.error("Expected a nonnegative repeat count and tone/structure in [0,2]")
    process(args)
