"""Compare native H3, stateless neural rendering and 1440p upscaling offline."""
import argparse
import os
from pathlib import Path
from urllib.parse import quote

from quality import PROMPTS, SCENES, check_image, write_report

# The lower-resolution generation has a different composition, even with the same seed.
SR_POINTS = {
    "detailed": [.21, .62],
    "portrait": [.39, .29],
    "still-life": [.63, .49],
    "landscape": [.66, .77],
    "original": [.23, .43],
}


def report(root, native, official, seed):
    scenes = []
    for key, title, w, h, api_point, point in SCENES:
        up = (3840, 2160) if w > h else (2160, 3840)
        low = SR_POINTS[key]
        filename = key + ".png"

        def entry(label, path, pos, group, size):
            check_image(path, *size)
            return [label, quote(os.path.relpath(path, root)), pos, group]

        base = entry("H3", native / filename, point, 0, (w, h))
        native_images = [base]
        sr_images = [entry("Real-ESRGAN", root / "sr" / filename, low, 1, up)]
        for name, folder, sr_folder in [("Small31", "small31", "sr-nr"), ("Legacy71", "legacy71", "sr-legacy")]:
            native_images.append(entry(f"H3 + {name}", root / folder / filename, point, 0, (w, h)))
            sr_images.append(entry(f"SR + {name}", root / sr_folder / filename, low, 1, up))
        ref = official / ("large.png" if key == "original" else filename)
        comparison = [entry("MiniMax 官方", ref, api_point, 2, (w, h)), base, sr_images[-1]]
        linked = "三张取景联动，tone 0，structure 1。"
        modes = {
            "原生分辨率 · DLSS-NR": dict(images=native_images, size=f"{w}x{h}", hint=linked),
            "1440p → 4K · SR + DLSS-NR": dict(images=sr_images, size="%dx%d" % up, hint=linked),
            "官方与两条本地路径": dict(images=comparison, size=f"{w}x{h} / SR {' × '.join(map(str, up))}",
                                   hint="构图不同，三张可独立取景。"),
        }
        if (root / "bicubic-nr").exists():
            control = [entry("Bicubic", root / "bicubic" / filename, low, 1, up),
                       entry("Bicubic + Legacy71", root / "bicubic-nr" / filename, low, 1, up),
                       sr_images[-1]]
            modes["1440p → 4K · Bicubic 对照"] = dict(images=control, size="%dx%d" % up, hint=linked)
        scenes.append(dict(title=title, prompt=(PROMPTS / f"{key}.txt").read_text().strip(), modes=modes))
    write_report(scenes, root, seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/nr"))
    parser.add_argument("--native", type=Path, default=Path("outputs/quality/final"))
    parser.add_argument("--official", type=Path, default=Path("outputs/official/study"))
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    report(args.output, args.native, args.official, args.seed)
