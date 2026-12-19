"""Run the fixed H3 scenes locally and build an offline full-resolution comparison."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess
from urllib.parse import quote

PROMPTS = Path(__file__).resolve().parents[1] / "tests" / "prompts"
# Initial inspection points (official, local) can differ because the API samples independently.
SCENES = [
    ("detailed", "运河", 3840, 2176, [.10, .59], [.12, .58]),
    ("portrait", "人像", 2176, 3840, [.47, .28], [.37, .34]),
    ("still-life", "静物", 3840, 2176, [.73, .44], [.72, .37]),
    ("landscape", "湖景", 3840, 2176, [.64, .73], [.73, .68]),
    ("original", "运河 · 大图", 5472, 3072, [.16, .38], [.18, .37]),
]


def check_image(path, width, height):
    with path.open("rb") as f:
        header = f.read(24)
    if header[:8] != b"\x89PNG\r\n\x1a\n" or header[16:] != struct.pack(">II", width, height):
        raise ValueError(f"Expected {width}x{height} PNG at {path}")


def image_url(path, root):
    """Keep every image under the directory served by an isolated HTML preview."""
    path, root = path.resolve(), root.resolve()
    if not path.is_relative_to(root):
        # Different sources can have the same filename. Use content addresses
        # so refreshing the report also refreshes cached external images.
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        dest = root / "assets" / (digest.hexdigest() + ".png")
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists() or dest.stat().st_size != path.stat().st_size:
            shutil.copyfile(path, dest)
        path = dest
    return quote(path.relative_to(root).as_posix())


def run(options):
    scenes = []
    for key, title, w, h, api_point, local_point in SCENES:
        prompt = (PROMPTS / f"{key}.txt").read_text(encoding="utf-8").strip()
        size = f"{w}x{h}"
        images = []
        if options.official:
            ref = options.official / ("large.png" if key == "original" else f"{key}.png")
            check_image(ref, w, h)
            meta = ref.with_suffix(".json")
            if meta.exists() and json.loads(meta.read_text())["revised_prompt"].strip() != prompt:
                raise ValueError(f"Prompt mismatch for {ref}")
            images.append(["MiniMax 官方", image_url(ref, options.output), api_point])
        for group, label, flags in [("baseline", "本地 · Fast", ["--fast"]), ("final", "本地 · 默认", [])]:
            png = options.output / group / f"{key}.png"
            log = png.with_suffix(".log")
            if not options.report_only:
                png.parent.mkdir(parents=True, exist_ok=True)
                command = [options.binary, "generate", "--size", size, "--prompt", prompt,
                           "--count", "1", "--seed", str(options.seed), "--profile", "-o", png, *flags]
                with log.open("x") as f:
                    subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, check=True)
            check_image(png, w, h)
            text = log.read_text()
            timing = re.search(r"^denoise_ms=([.\d]+)", text, re.M)
            if f"size={size} count=1 seed={options.seed} " not in text or not timing:
                raise ValueError(f"Check size, seed and timing in {log}")
            if "refine_last=" in text and f"refine_last={int(group == 'final')}" not in text:
                raise ValueError(f"Check --fast in {log}")
            seconds = float(timing[1]) / 1000
            print(f"{key} {group} denoise {seconds:.3f} s", flush=True)
            images.append([f"{label} · DiT {seconds:.2f} s", image_url(png, options.output), local_point])
        scenes.append(dict(title=title, size=size, prompt=prompt, images=images))
    write_report(scenes, options.output, options.seed)


def write_report(scenes, output, seed):
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    data = json.dumps(scenes, ensure_ascii=False).replace("<", r"\u003c")
    page = template.replace("__SEED__", str(seed)).replace("__DATA__", data)
    (output / "index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="build/h3")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--official", type=Path, help="Local folder of official PNGs")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--report-only", action="store_true", help="Rebuild the viewer from existing files")
    run(parser.parse_args())
