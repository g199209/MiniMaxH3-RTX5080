"""Integration test for the local SM120 video CLI with real NVFP4 weights."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile


def probe(path):
    result = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", path])
    return {s["codec_type"]: s for s in json.loads(result)["streams"]}


def check(path, silent):
    streams = probe(path)
    video = streams["video"]
    if (video["width"], video["height"], video["r_frame_rate"], video["nb_frames"]) != (
            640, 384, "24/1", "48"):
        raise ValueError(f"Unexpected video stream in {path}")
    if silent != ("audio" not in streams):
        raise ValueError(f"Unexpected audio mode in {path}")
    if not silent:
        audio = streams["audio"]
        if audio["channels"] != 2 or audio["sample_rate"] != "32000" or abs(float(audio["duration"]) - 2) > .04:
            raise ValueError(f"Unexpected audio format in {path}")
    subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", path, "-f", "null", "-"], check=True)


def test(args, folder):
    def render(name, prompt, *options):
        output = folder / f"{name}.mp4"
        command = [args.binary, "video", "--seed", "2026", "--size", "640x384",
                   "--duration", "2", "--prompt", prompt, "-o", output, *options]
        if args.models:
            command += ["--models", args.models]
        subprocess.run(command, check=True)
        check(output, "--silent" in options)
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
    render("start", motion, "--first-frame", first)
    render("end", motion, "--last-frame", last, "--silent")
    render("both", motion, "--first-frame", first, "--last-frame", last)
    render("reference", motion, "--ref", first, "--ref", clip, "--reuse-audio", clip)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("build/h3"))
    parser.add_argument("--models", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        test(args, Path(folder))
