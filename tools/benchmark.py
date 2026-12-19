"""Measure independent h3 processes, including loading, PNG writes and teardown."""
import argparse
import contextlib
import ctypes as ct
import hashlib
from pathlib import Path
import re
import struct
import subprocess
import time
import tempfile

PROMPT = ("A photograph of a yellow sailboat near a green tropical island on a "
          "sunny day, bright turquoise ocean, puffy clouds in the blue sky.")


class Memory(ct.Structure):
    _fields_ = [("version", ct.c_uint)] + [
        (k, ct.c_uint64) for k in ("total", "reserved", "free", "used")
    ]


def vram():
    nvml = ct.CDLL("libnvidia-ml.so.1")
    device = ct.c_void_p()
    if nvml.nvmlInit_v2() or nvml.nvmlDeviceGetHandleByIndex_v2(0, ct.byref(device)):
        raise RuntimeError("NVML initialization failed")
    mem = Memory(version=ct.sizeof(Memory) | (2 << 24))

    def sample():
        if nvml.nvmlDeviceGetMemoryInfo_v2(device, ct.byref(mem)):
            raise RuntimeError("NVML v2 memory query failed")
        return mem.used // 2**20

    return sample


def benchmark(args, count, sample):
    if args.keep:
        target_dir = args.keep / f"{args.size}-{count}"
        target_dir.mkdir(parents=True, exist_ok=False)
        directory = contextlib.nullcontext(target_dir)
    else:
        directory = tempfile.TemporaryDirectory(dir=args.work)
    with directory as tmp:
        path = Path(tmp)
        target = path / "one.png" if count == 1 else path
        cmd = [args.binary, "generate", "--seed", str(args.seed), "--size", args.size,
               "--prompt", args.prompt, "--count", str(count), "-o", str(target)]
        if args.attention:
            cmd.extend(["--attention", args.attention])
        if args.fast:
            cmd.append("--fast")
        if args.profile:
            cmd.append("--profile")
        for ref in args.ref:
            cmd.extend(["--ref", ref])
        log = path / "run.log"
        start_mem = peak = sample()
        first_png = None
        with log.open("w") as f, log.open("rb") as progress:
            start = time.perf_counter()
            with subprocess.Popen(cmd, stderr=f, stdout=f) as proc:
                try:
                    while proc.poll() is None:
                        if time.perf_counter() - start > args.timeout:
                            raise TimeoutError(f"count={count}")
                        if first_png is None:
                            # The CLI flushes a line after libpng closes each file.
                            if b".png seed=" in progress.read():
                                first_png = time.perf_counter() - start
                        peak = max(peak, sample())
                        time.sleep(0.05)
                finally:
                    if proc.poll() is None:
                        proc.kill()
            elapsed = time.perf_counter() - start
        if first_png is None:
            first_png = elapsed
        text = log.read_text()
        if proc.returncode:
            raise RuntimeError(text)
        hashes = set()
        for pic in path.glob("*.png"):
            data = pic.read_bytes()
            if data[:8] != b"\x89PNG\r\n\x1a\n" or struct.unpack(">II", data[16:24]) != tuple(map(int, args.size.split("x"))):
                raise RuntimeError("invalid PNG size")
            hashes.add(hashlib.sha256(data).digest())
        if len(hashes) != count:
            raise RuntimeError("missing or duplicate image")
        steps = [float(x) for x in re.findall(r"^denoise_ms=([\d.]+)", text, re.M)]
        resident = re.search(r"resident=(\d+)/", text)[1]
        print(f"{count},{elapsed:.3f},{elapsed/count:.3f},{count*60/elapsed:.2f},"
              f"{sum(steps)/count:.1f},{start_mem},{peak},{resident},{first_png:.3f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="build/h3")
    parser.add_argument("--work", default="build")
    parser.add_argument("--size", default="1920x1088")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--keep", type=Path, help="Retain PNGs and run logs below this directory")
    parser.add_argument("--attention", choices=("fp4", "fp8", "auto"))
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--ref", action="append", default=[])
    parser.add_argument("--timeout", type=float, default=240)
    parser.add_argument("counts", type=int, nargs="*", default=[4])
    options = parser.parse_args()
    get_mem = vram()
    print("count,wall_s,s_per_image,images_per_min,denoise_ms_per_image,start_mib,peak_mib,resident,first_png_s", flush=True)
    for value in options.counts:
        benchmark(options, value, get_mem)
