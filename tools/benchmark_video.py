"""Measure both local H3 video presets with one prompt and reference."""
import argparse
import csv
from pathlib import Path
import re
import subprocess
import sys
import time

STAGES = ("text", "pack", "video_load", "denoise", "encoder_init", "decode", "mux",
          "video_vae", "audio_vae")


def run(args, prompt, seed, preset):
    clip = args.output / f"{preset}-{seed}.mp4"
    cmd = [args.binary, "video", "--profile", "--ref", args.ref, "--seed", str(seed),
           "--prompt", prompt, "-o", clip]
    if args.models:
        cmd.extend(["--models", args.models])
    if preset == "preview":
        cmd.append("--fast-preview")
    elif preset == "full":
        cmd.append("--no-step-reuse")
    log = clip.with_suffix(".log")
    with log.open("x") as stream:
        start = time.perf_counter()
        result = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT)
        elapsed = time.perf_counter() - start
    text = log.read_text()
    if result.returncode:
        raise RuntimeError(text)
    if text.count("gpu_reuse_ms=") != (2 if preset == "default" else 0):
        raise RuntimeError(f"Unexpected residual reuse count in {log}")
    subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", clip, "-f", "null", "-"], check=True)
    times = dict(re.findall(r"^(\w+)_ms=([0-9.]+)$", text, re.MULTILINE))
    times.setdefault("encoder_init", "0")  # Previous builds started FFmpeg inside mux_ms.
    # These overlap within decode_ms. Older builds only timed the overall decode.
    times.setdefault("video_vae", "")
    times.setdefault("audio_vae", "")
    attn = sum(float(t) for t in re.findall(r"gpu_attn_ms=([0-9.]+)", text))
    return [clip.name, *(times[stage] for stage in STAGES), f"{attn:.2f}", f"{elapsed:.3f}"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("build/h3"))
    parser.add_argument("--models", type=Path)
    parser.add_argument("--ref", type=Path, required=True)
    parser.add_argument("--prompt-file", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026])
    parser.add_argument("--compare-reuse", action="store_true",
                        help="Compare default and --no-step-reuse, reversing order on alternate seeds")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prompt = args.prompt_file.read_text().rstrip("\n")
    args.output.mkdir(parents=True, exist_ok=False)
    out = csv.writer(sys.stdout)
    out.writerow(["clip", *(s + "_ms" for s in STAGES), "attention_ms", "wall_s"])
    for index, seed in enumerate(args.seeds):
        presets = ("preview", "default")
        if args.compare_reuse:
            presets = ("default", "full") if index % 2 else ("full", "default")
        for preset in presets:
            out.writerow(run(args, prompt, seed, preset))
            sys.stdout.flush()


if __name__ == "__main__":
    main()
