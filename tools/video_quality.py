"""Compare H3 videos against a shared reference. Run separately from timing."""
import argparse
import csv
from pathlib import Path
import sys

import cv2
import numpy as np
import piq
import timm
import torch
import torch.nn.functional as F


def rgb(frame):
    return torch.from_numpy(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)


def features(model, frames, device):
    # Preserve the whole shot and round the long side to a whole patch.
    images = torch.stack(frames).to(device).float().div_(255)
    height, width = images.shape[-2:]
    size = [16 * round(14 * x / min(height, width)) for x in (height, width)]
    images = F.interpolate(images, size, mode="bilinear", align_corners=False)
    mean = images.new_tensor([.485, .456, .406])[:, None, None]
    std = images.new_tensor([.229, .224, .225])[:, None, None]
    return F.normalize(model((images - mean) / std).float(), dim=1)


def measure(path, model, ref, device):
    capture = cv2.VideoCapture(str(path))
    batch, vectors, motion, brisque, sharpness = [], [], [], [], []
    prev = None
    count = 0
    expected = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            batch.append(rgb(frame))
            if count % 10 == 0:
                # Measure spatial quality at the actual output size.
                x = batch[-1][None].to(device).float().div_(255)
                brisque.append(piq.brisque(x).item())
                y = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                gx = cv2.Sobel(y, cv2.CV_32F, 1, 0, scale=1 / 8)
                gy = cv2.Sobel(y, cv2.CV_32F, 0, 1, scale=1 / 8)
                sharpness.append(np.sqrt((gx * gx + gy * gy).mean()))
            if len(batch) == 8:
                vectors.append(features(model, batch, device))
                batch.clear()
            # Fixed spatial scale for motion across full and preview renders.
            h, w = frame.shape[:2]
            dims = tuple(round(448 * a / max(h, w)) for a in (w, h))
            gray = cv2.cvtColor(cv2.resize(frame, dims, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            if prev is not None:
                flow = cv2.calcOpticalFlowFarneback(prev, gray, None, .5, 3, 15, 3, 5, 1.2, 0)
                motion.append(cv2.magnitude(flow[..., 0], flow[..., 1]).mean())
            prev = gray
            count += 1
    finally:
        capture.release()
    if count < 2 or (expected and count != expected):
        raise ValueError(f"Could not decode all frames of {path}: {count}/{expected}")
    if batch:
        vectors.append(features(model, batch, device))
    x = torch.cat(vectors)
    # VBench subject consistency aggregation over adjacent and first-frame pairs.
    adjacent = (x[1:] * x[:-1]).sum(1).clamp_min(0)
    first = (x[1:] @ x[0]).clamp_min(0)
    scores = [(x @ ref).mean().item(), (adjacent + first).mean().item() / 2,
              np.mean(motion), np.mean(brisque), np.mean(sharpness)]
    if not np.isfinite(scores).all():
        raise ValueError(f"Non-finite score in {path}")
    return [path.name, count, *(f"{s:.5f}" for s in scores)]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dino", type=Path, required=True)
    parser.add_argument("--ref", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("clips", type=Path, nargs="+")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    model = timm.create_model("vit_base_patch16_224", num_classes=0, dynamic_img_size=True)
    model.load_state_dict(torch.load(args.dino, map_location="cpu", weights_only=True))
    model.eval().to(args.device)
    source = cv2.imread(str(args.ref))
    if source is None:
        parser.error(f"Cannot load {args.ref}")
    ref = features(model, [rgb(source)], args.device)[0]
    out = csv.writer(sys.stdout)
    out.writerow(["clip", "frames", "dino_ref", "dino_consistency", "flow_px_per_frame",
                  "brisque", "sobel_rms"])
    for path in args.clips:
        out.writerow(measure(path, model, ref, args.device))
        sys.stdout.flush()


if __name__ == "__main__":
    main()
