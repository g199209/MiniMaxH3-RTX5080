"""Integration test for the local SM120 video CLI with real NVFP4 weights."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def probe(path):
    result = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", path])
    return {s["codec_type"]: s for s in json.loads(result)["streams"]}


def check(path, silent, size, codec):
    streams = probe(path)
    video = streams["video"]
    if video["codec_name"] != codec or video["pix_fmt"] != "yuv420p":
        raise ValueError(f"Unexpected video codec or pixel format in {path}")
    if abs(float(video["duration"]) - 2) > .001 or abs(float(video["start_time"])) > .001:
        raise ValueError(f"Unexpected video timing in {path}")
    if (video["width"], video["height"], video["r_frame_rate"], video["nb_frames"]) != (
            *size, "24/1", "48"):
        raise ValueError(f"Unexpected video stream in {path}")
    if silent != ("audio" not in streams):
        raise ValueError(f"Unexpected audio mode in {path}")
    if not silent:
        audio = streams["audio"]
        if (audio["codec_name"] != "aac" or audio["channels"] != 2 or audio["sample_rate"] != "32000"
                or abs(float(audio["duration"]) - 2) > .04 or abs(float(audio["start_time"])) > .001):
            raise ValueError(f"Unexpected audio format in {path}")
    subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", path, "-f", "null", "-"], check=True)


def test(args, folder):
    root = args.models or Path(os.environ.get("H3_MODELS", "models")) / "video"
    folded = root / "diffusion_models" / "sulphur-3-ref2va-flex.h3"

    def render(name, prompt, *options, size=(640, 384), schedule="flex", steps=6, reuse=True):
        output = folder / f"{name}.mp4"
        command = [args.binary.resolve(), "video", "--profile", "--seed", "2026",
                   "--duration", "2", "--prompt", prompt, "-o", output, *options]
        if size:
            command[2:2] = ["--size", f"{size[0]}x{size[1]}"]
        if args.models:
            command += ["--models", args.models]
        # The harness uses ffmpeg and ffprobe. The runtime must work without them.
        result = subprocess.run(command, stderr=subprocess.PIPE, text=True, env=dict(os.environ, PATH=""))
        sys.stderr.write(result.stderr)
        result.check_returncode()
        timings = dict(line.split("=", 1) for line in result.stderr.splitlines()
                       if line.startswith(("video_vae_ms=", "audio_vae_ms=")))
        generated = "--silent" not in options and "--reuse-audio" not in options
        if float(timings["video_vae_ms"]) <= 0 or (float(timings["audio_vae_ms"]) > 0) != generated:
            raise ValueError(f"Unexpected VAE stages in {name}")
        hits = 2 if reuse else 0
        if any(result.stderr.count(key) != hits for key in ("gpu_cache_ms=", "gpu_reuse_ms=")):
            raise ValueError(f"Unexpected cache or reuse count in {name}")
        checkpoint = "sulphur-3-ref2va-nvfp4.safetensors"
        adapter = 'adapter="pika_h3_flex_ref2va_' if schedule == "flex" else 'adapter="minimax_h3_ref2v_turbo_'
        if folded.is_file() and schedule == "flex" and "--lora" not in options:
            checkpoint, adapter = folded.name, 'adapter=""'
        attention = options[options.index("--attention") + 1] if "--attention" in options else "fp4"
        mode = options[options.index("--encoder") + 1] if "--encoder" in options else "av1"
        codec = "h264" if mode in ("x264", "nvenc") else mode
        encoder = "libx264" if mode == "x264" else f"{codec}_nvenc"
        if ("host_rgb_bytes=0" in result.stderr) != (mode != "x264"):
            raise ValueError(f"Unexpected VAE frame transfer in {name}")
        cq = options[options.index("--cq") + 1] if "--cq" in options else {
            "av1": "24", "hevc": "18", "h264": "17"}[codec]
        quality = "crf=17" if mode == "x264" else f"cq={cq}"
        for expected in (f'model="{checkpoint}"', adapter, f'attention={attention}',
                         f"encoder={encoder} {quality}",
                         f"schedule={schedule} steps={steps} ", f"step_reuse={'on' if reuse else 'off'}"):
            if expected not in result.stderr:
                raise ValueError(f"Missing {expected} in {name}")
        canvas = size or ((448, 256) if "--fast-preview" in options else (1344, 768))
        uhd = {(1344, 768): (3840, 2160), (768, 1344): (2160, 3840)}
        vsr = canvas in uhd and "--fast-preview" not in options and "--no-vsr" not in options and mode != "x264"
        if ("vsr_init_ms=" in result.stderr) != vsr:
            raise ValueError(f"Unexpected VSR selection in {name}")
        if ("dlss_init_ms=" in result.stderr) != ("--dlss" in options):
            raise ValueError(f"Unexpected DLSS selection in {name}")
        check(output, "--silent" in options, uhd[canvas] if vsr else canvas, codec)
        return output

    motion = "A kingfisher on a branch looks around and sings. A stream bubbles nearby."
    clip = render("text", motion)
    frames = []
    for timestamp in ("0", "1.9"):
        frame = folder / f"{timestamp}.png"
        subprocess.run(["ffmpeg", "-v", "error", "-i", clip, "-ss", timestamp, "-frames:v", "1", frame],
                       check=True)
        frames.append(frame)
    first, last = frames
    render("start", motion, "--first-frame", first, "--encoder", "hevc")
    render("end", motion, "--last-frame", last, "--silent", "--encoder", "x264")
    render("both", motion, "--first-frame", first, "--last-frame", last, "--encoder", "h264")
    render("reuse", motion, "--ref", first, "--step-reuse", "--cq", "23.46", "--encoder", "av1")
    render("full", motion, "--ref", first, "--no-step-reuse", "--encoder", "nvenc", reuse=False)
    render("reference", motion, "--ref", first, "--ref", clip, "--reuse-audio", clip)
    uhd = render("uhd", motion, "--ref", first, size=None)
    if args.dlss:
        enhanced = render("dlss", motion, "--dlss", "--ref", first, size=None)

        def stream_hash(path, stream):
            return subprocess.check_output(["ffmpeg", "-v", "error", "-i", path, "-map", stream,
                                            "-c", "copy", "-f", "hash", "-hash", "sha256", "-"])

        if stream_hash(uhd, "0:v") == stream_hash(enhanced, "0:v"):
            raise ValueError("DLSS produced the same video as VSR alone")
        if stream_hash(uhd, "0:a") != stream_hash(enhanced, "0:a"):
            raise ValueError("DLSS changed the audio")
    render("native", motion, "--ref", first, "--no-vsr", size=None)
    render("preview", motion, "--fast-preview", "--ref", first, size=None, schedule="turbo", steps=2,
           reuse=False)
    render("override", motion, "--steps", "4", "--attention", "auto", "--fast-preview", "--lora", "flex",
           "--silent", size=(256, 448), steps=4, reuse=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("build/h3"))
    parser.add_argument("--models", type=Path)
    parser.add_argument("--dlss", action="store_true", help="also test the optional Small31 module")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        test(args, Path(folder))
