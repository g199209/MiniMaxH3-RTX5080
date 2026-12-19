"""Collapse a full Comfy-style H3 video time embedder to the 8-column AdaLN format."""
import argparse
import json
import math
import os
from pathlib import Path
import struct
import tempfile

import torch
import torch.nn.functional as F
from safetensors import safe_open


def coordinates(weights, grid=1025, rank=8):
    """Fit one shared basis to the smooth time curve, before per-block projection."""
    def linear(x, name):
        return F.linear(x, weights[name + ".weight"].double(), weights[name + ".bias"].double())

    t = torch.linspace(0, 1, grid, dtype=torch.float64)
    frequencies = torch.exp(-math.log(10000.) * torch.arange(128, dtype=t.dtype) / 128)
    phase = t[:, None] * frequencies
    inputs = torch.cat([phase.cos(), phase.sin()], dim=1)
    curve = F.silu(linear(F.silu(linear(inputs, "proj_in")), "proj_out"))
    center = curve.mean(0)
    centered = curve - center
    _, _, vt = torch.linalg.svd(centered, full_matrices=False)
    basis = vt[:rank].T.contiguous()
    table = centered @ basis
    error = (centered - table @ basis.T).norm() / curve.norm()
    if not (error < 1e-3):
        raise ValueError(f"Poor AdaLN basis fit, relative L2 {error:.6g}")
    print(f"curve_relative_l2={error:.6g}")
    return table.float(), center.float(), basis.float()


def collapse(weight, bias, center, basis, device):
    if weight.shape != (bias.numel(), center.numel()):
        raise ValueError("Unexpected AdaLN dimensions")
    # A single full projection has 260 million elements. Process it in row strips.
    output = []
    offset = []
    for chunk, b in zip(weight.split(8192), bias.split(8192), strict=True):
        x = chunk.to(device=device, dtype=torch.float32)
        offset.append((b.to(device=device, dtype=torch.float32) + x @ center).half().cpu())
        output.append((x @ basis).half().cpu())
    y, z = torch.cat(output), torch.cat(offset)
    if not torch.isfinite(y).all() or not torch.isfinite(z).all():
        raise ValueError("Nonfinite pruned projection")
    return y, z


def prune(source, dest, device):
    if dest.exists():
        raise FileExistsError(dest)
    with safe_open(source, framework="pt", device="cpu") as model:
        names = set(model.keys())
        prefix = "model.diffusion_model." if "model.diffusion_model.time_embedder.proj_in.weight" in names else ""
        time = prefix + "time_embedder."
        if time + "proj_in.weight" not in names or prefix + "audio_patch_proj.weight" not in names:
            raise ValueError("Expected an unpruned H3 video checkpoint with time_embedder")
        weights = {key[len(time):]: model.get_tensor(key) for key in names if key.startswith(time)}
        table, center, basis = coordinates(weights)
        center, basis = center.to(device), basis.to(device)
        replace = {prefix + "adaln_t_table": table}
        for i in range(51):
            layer = f"blocks.{i}" if i < 50 else "final_layer"
            group = prefix + layer + ".adaln_proj.linear."
            w, b = group + "weight", group + "bias"
            replace[w], replace[b] = collapse(model.get_tensor(w), model.get_tensor(b), center, basis, device)
        header = {}
        if model.metadata():
            header["__metadata__"] = model.metadata()
        # Retain original float formats on the remaining tensors. Stream the payload in
        # file order so both the input and output can exceed physical memory.
        offset = 0
        keys = [key for key in model.offset_keys() if not key.startswith(time)] + [prefix + "adaln_t_table"]
        for key in keys:
            tensor = replace[key] if key in replace else model.get_tensor(key)
            dtype = {torch.float32: "F32", torch.float16: "F16", torch.bfloat16: "BF16"}[tensor.dtype]
            end = offset + tensor.nbytes
            header[key] = dict(dtype=dtype, shape=list(tensor.shape), data_offsets=[offset, end])
            offset = end
        raw = json.dumps(header, separators=(",", ":")).encode()
        raw += b" " * (-len(raw) % 8)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=dest.parent) as dst:
            dst.write(struct.pack("<Q", len(raw)))
            dst.write(raw)
            for key in keys:
                tensor = replace[key] if key in replace else model.get_tensor(key)
                dst.write(memoryview(tensor.reshape(-1).view(torch.uint8).numpy()))
            dst.flush()
            with safe_open(dst.name, framework="pt") as result:
                if len(result.keys()) != len(keys):
                    raise ValueError("Incomplete output")
            os.link(dst.name, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(min(8, torch.get_num_threads()))
    torch.set_float32_matmul_precision("highest")
    prune(args.input, args.output, args.device)
