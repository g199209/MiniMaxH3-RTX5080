# Optional DLSS-NR experiment

The default H3 CLI stays independent of this experiment. The second process runs the community [DLSS5-Pytorch implementation](https://github.com/DylanWaken/DLSS5-Pytorch/tree/09befd1ef418c8d23be8db8d33cb8fa1c2b009db) on a single RGB frame at a time. It uses the model's stateless FP8 path with no motion, history or depth inputs. The tests did not run NVIDIA's NGX DLL. Neural rendering keeps the input dimensions. The optional upscaling stage runs first.

## Measurements

RTX 5080, four 3840×2160 PNG outputs, short canal prompt, H3 seeds 2026–2029 and fixed NR noise seed 2026. Each row uses the H3 run at the indicated resolution followed by a separate process for all four PNGs. Wall time includes process startup, model loading, file transfers and encoding. Rows sharing the same H3 resolution reuse the same files and H3 time.

| H3 size | Second process | H3 (s) | Post (s) | Total (s) |
|---|---|---:|---:|---:|
| 3840×2160 | None | 33.50 | 0 | 33.50 |
| 3840×2160 | Legacy71 | 33.50 | 5.60 | 39.10 |
| 2560×1440 | Real-ESRGAN + Legacy71 | 18.14 | 6.16 | 24.30 |
| 2560×1440 | Bicubic + Legacy71 | 18.14 | 4.60 | 22.74 |

Single PNG processing with Legacy71 took 3.25 s in a fresh process. For GPU timings the RGB texture was already resident. CUDA events covered preprocess, the network and postprocess. Each median uses 20 iterations after validation and three warmups. Peak PyTorch allocations for the 4K tests were about 2.3 GiB for Small31 and 3.1 GiB for Legacy71, measured in the standalone tool.

| Input | Small31 (ms) | Legacy71 (ms) |
|---|---:|---:|
| 3840×2160 | 9.54 | 15.14 |
| 3840×2176, detailed canal | 9.25 | 15.12 |
| 2176×3840, portrait | 9.77 | 15.11 |
| 5472×3072 | 19.08 | 29.60 |

On these five scenes, Legacy71 changed skin and surface detail but left the broken railing geometry. Small31 softened fine porcelain lines. In the 1440p branch Real-ESRGAN took about 185–189 ms per frame and smoothed skin texture. Bicubic took about 0.57 ms and produced softer architecture. Keep native H3 for detailed outputs. Compare crops before enabling any enhancement. Different generation resolutions change the composition even at the same seed.

## Setup

Tested with Linux under WSL2, PyTorch 2.9.1+cu128, CUDA Toolkit 12.8 for the extension, Python 3.12, NumPy, Pillow, setuptools and Ninja. CUDA 13.3 remains the H3 build toolkit. Use a fresh checkout for the optional dependency. Git LFS provides its model files. Review the [upstream notice](https://github.com/DylanWaken/DLSS5-Pytorch/blob/09befd1ef418c8d23be8db8d33cb8fa1c2b009db/NOTICE) for model provenance.

```sh
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/DylanWaken/DLSS5-Pytorch.git build/nr/repo
(
  cd build/nr/repo
  GIT_LFS_SKIP_SMUDGE=1 git checkout 09befd1ef418c8d23be8db8d33cb8fa1c2b009db
  git lfs pull --include='ckpts/dlss5_nr_fp8.pt,ckpts/dlss5_nr_small31.pt'
  export CUDA_HOME=/usr/local/cuda-12.8
  export PATH="$CUDA_HOME/bin:$PATH"
  TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=5 python3 setup.py build_ext --inplace
)
mkdir -p models/dlssnr
cp build/nr/repo/ckpts/dlss5_nr_{fp8,small31}.{pt,json} models/dlssnr/
export PYTHONPATH="$PWD/build/nr/repo"
```

The script reads weights from `$H3_MODELS/dlssnr` or `models/dlssnr`. Use `--weights DIR` to override this. The [optional SRVGG checkpoint](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth) comes from [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN). The benchmark used SHA-256 `8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292`. Its 4× pixel-shuffle output is area-filtered to 1.5×.

## Compare

Run in the project root using the fixed [H3 quality set](README.md#compare-image-quality). Each invocation expects unused output names. The controls follow the five conditioning fields in the [independent reference](https://github.com/mauri870/dlssnr-pytorch/blob/a2b8a9915c8973675dea190c74f1f1ab7aa97039/dlssnr/io.py). The trial sets style 0, tone 0 and structure 1. These controls reduced a color cast observed with the example configuration. Vary `--tone` and `--structure` from 0 to 2 to explore alternatives.

```sh
export PYTHONPATH="$PWD/build/nr/repo"
for model in small31 legacy71; do
  python3 tools/neural_render.py --model "$model" --output "outputs/nr/$model" \
    --benchmark 20 outputs/quality/final/*.png
done
for prompt in tests/prompts/*.txt; do
  size=2560x1440
  if [ "$(basename "$prompt")" = portrait.txt ]; then size=1440x2560; fi
  build/h3 generate --size "$size" --seed 2026 --count 1 --prompt "$(cat "$prompt")" \
    -o "outputs/nr/low/$(basename "$prompt" .txt).png"
done
python3 tools/neural_render.py --sr models/dlssnr/realesr-general-x4v3.pth \
  --save-sr outputs/nr/sr --output outputs/nr/sr-nr --benchmark 7 outputs/nr/low/*.png
python3 tools/neural_render.py --model legacy71 --output outputs/nr/sr-legacy outputs/nr/sr/*.png
python3 tools/neural_render.py --model legacy71 --bicubic --save-sr outputs/nr/bicubic \
  --output outputs/nr/bicubic-nr outputs/nr/low/*.png
python3 tools/nr_report.py --official outputs/official/study
```

Open `outputs/nr/index.html` locally. The viewer expects the five official PNGs described in the README. The SR comparison reads the saved 8-bit intermediate for Legacy71. The four-image timing above used `--model legacy71 --sr models/dlssnr/realesr-general-x4v3.pth` in one postprocessing process, keeping the intermediate on the GPU. The JSON field `file_ms` excludes checkpoint loading, optional SR export and benchmark repetitions.
