"""Pack the Small31 FP8 checkpoint once for the optional h3 video --dlss module."""
import argparse
import hashlib
from pathlib import Path

from dlssnr import video
from dlssnr.deployment import load_extension

# The module uses the native record order of the pinned SM120 extension.
SHA256 = "69edb4578a02ac1a8f72756c1a5ea7319d82052dce8c75b31e247e3f92dd5d1a"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("-o", "--output", type=Path, default=Path("models/video/dlss/small31.fp8"))
    args = parser.parse_args()
    ops = load_extension()
    model = video.load_native_model(args.input, model="small31")
    records = [model.kernel_record(role, kind=kind, precision="fp8", device="cpu").contiguous().numpy()
               for role, kind in [(0, "preprocess"), (70, "postprocess")]]
    records.extend(model.archive.records[name].data for name in ops.record_names_small31_fp8())
    digest = hashlib.sha256()
    for record in records:
        digest.update(record)
    if digest.hexdigest() != SHA256:
        raise ValueError("Unexpected Small31 weights or extension record order")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        f.writelines(records)
    print(args.output)


if __name__ == "__main__":
    main()
