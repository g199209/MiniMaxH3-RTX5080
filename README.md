# MiniMax H3 on RTX 5080

A one-shot Linux CLI for local MiniMax H3 image and video generation on the 16 GB RTX 5080. The C++ and CUDA runtime shares its streamed Qwen3-VL encoder, NVFP4 rank-32 transformer projections and dense attention kernels across both workloads.

- `h3 generate` produces RGB PNG images from text and optional image references.
- [`h3 video`](VIDEO.md) produces an MP4 with AV1 NVENC (CQ 24) and synchronized stereo AAC by default. It accepts text, opening and closing frames and image, video and audio references.
  Sulphur-3 Ref2VA runs Pika Flex with step reuse at 1344×768. NVIDIA VSR Ultra exports 3840×2160 by default. Add [`--dlss`](VIDEO.md#optional-dlss-neural-rendering) for Small31 FP8 neural rendering after VSR. Use `--no-vsr` to keep the original 1344×768 frames. Use `--no-step-reuse` for full evaluation or `--fast-preview` for a 448×256 Turbo draft with the same duration and audio settings.
- [`h3 convert`](VIDEO.md#offline-conversion) converts supported video weights and can fold acceleration LoRAs before quantization.

## Build

Tested on Ubuntu 24.04 under WSL2 with a CUDA 13.5-capable host driver, CUDA Toolkit 13.3, cuDNN 9.29 for CUDA 13, and CMake 4.1.2. The build needs a C++23 compiler, nvcc with C++20 support, and the development headers for CUDA and cuDNN. The engine targets SM120. The NVFP4 attention translation unit targets `sm_120a` for architecture-specific Tensor Core instructions.

```sh
sudo apt-get install -y git build-essential ninja-build libpng-dev libjpeg-dev libicu-dev nlohmann-json3-dev \
    pkg-config libavcodec-dev libavformat-dev libavutil-dev libavfilter-dev libswscale-dev
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 4
ctest --test-dir build --output-on-failure
```

CMake downloads the pinned NVIDIA cuDNN frontend headers and verifies the archive. For an offline build set `-DFETCHCONTENT_SOURCE_DIR_FRONTEND=...` to a local cuDNN frontend v1.19.1 checkout. The runtime uses CUDA, cuBLASLt, cuDNN, ICU, libpng and libjpeg. The video build additionally fetches [Tela v0.5.20](https://github.com/sfumato-ai/tela/tree/v0.5.20) at a pinned commit and statically links H3 components. For offline builds pass `-DFETCHCONTENT_SOURCE_DIR_TELA=...` with the Tela repository root. Use `-DH3_VIDEO=OFF` for an image-only build. Benchmarking, comparison and optional checkpoint preparation use Python 3.

Video builds fetch pinned [Maxine VFX headers](https://github.com/NVIDIA-Maxine/Maxine-VFX-SDK/tree/f12bd18929e9065cff4f24cb93ac5f4202dc1c4a) and the Linux x86-64 [NVIDIA VFX runtime](https://pypi.org/project/nvidia-vfx/0.2.1.0/). CMake extracts the native libraries from the wheel without installing Python packages. Keep the generated `vfx/` directory beside the video-enabled executable, including for preview and native output. The driver must support [NVIDIA Video Super Resolution](https://docs.nvidia.com/maxine/vfx/latest/Filters/VideoSuperResolution.html) for the default export. For offline builds set `FETCHCONTENT_SOURCE_DIR_VFX_HEADERS` to the SDK repository root and `FETCHCONTENT_SOURCE_DIR_VFX_RUNTIME` to the root of the unpacked Linux wheel.

Video builds link the FFmpeg libraries in process. Use a CUDA-enabled FFmpeg build with the [selected encoder](VIDEO.md#video-encoding), including `av1_nvenc` and `aac` for default output. CMake finds the development packages through `pkg-config`. The video-enabled executable needs those shared libraries at startup, even for image commands. An image-only build with `-DH3_VIDEO=OFF` has no FFmpeg dependency. The CLI runs without external `ffmpeg` or `ffprobe` executables. The optional Python smoke and benchmark scripts use these tools for independent verification.

## Image models

Place the following files together on the local Linux filesystem. Use `--models DIR` to override `H3_MODELS`. The default is `models` in the current working directory. It does not download weights.

```text
models/
├── minimax-h3-image-nvfp4.safetensors
├── minimax_h3_image_vae_fp16.safetensors
├── qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
└── assets/qwen2-tokenizer/
    ├── merges.txt
    └── vocab.json
```

The DiT uses the self-contained rank-32 NVFP4 checkpoint from sfumato-ai. The Qwen3-VL and VAE files use the Comfy-Org layout. The VAE includes the reference encoder. Scale tensors and the PDD schedule come from the checkpoints. The tokenizer uses the Qwen2 BPE files and fixed H3 image token IDs. The model files and tokenizer assets remain under their respective upstream terms.

`models.sha256` lists the files used for validation. The optional `tokenizer_config.json` sits next to `vocab.json`. The tokenizer checksums include the Windows line endings of the tested files. The parser accepts LF and CRLF.

```sh
export H3_MODELS="$PWD/models"
manifest="$PWD/models.sha256"
(cd "$H3_MODELS" && sha256sum -c "$manifest")
cmake --build build --target test_encoder
build/test_encoder
```

## Generate

Run from the project root for four UHD images.

```sh
build/h3 generate --size 3840x2160 --seed 42 \
  --prompt "A portrait of a red fox in snow, winter sunlight, pine forest" -o uhd/
```

UHD uses the 3840×2176 diffusion grid. PNG export crops eight pixels from the top and bottom to keep the native pixel scale. Use `--size 3840x2176` for the full canvas.

### More examples

```sh
build/h3 generate --prompt "A red fox standing in snow under pine trees" \
  --size 1920x1088 --seed 42 --count 1 -o fox.png

build/h3 generate --prompt "The fox from Picture 1 in a field of yellow flowers" \
  --ref fox.png --seed 43 -o variations/

build/h3 generate --prompt "The fox from Picture 1 sitting on the boat from Picture 2" \
  --ref fox.png --ref boat.jpg --seed 44 --count 1 -o at-sea.png
```

- `--size` defaults to 1920x1088. Except for UHD, both dimensions must be multiples of 32 and at least 256. The pixel limit is 20,000,000 pixels. Use `--size 5472x3072` for a native 16.81 MP canvas. Available VRAM and sequence length also constrain larger jobs.
- Repeat `--ref` for PNG or JPEG inputs, in prompt order. Each reference is resized on a 32-pixel grid with a target short edge of 1024 and a maximum long edge of 2048.
- `--count` defaults to four. Use an output directory (default `outputs/`) or pass `--count 1` to write one PNG. Seeds advance by one from `--seed`. If omitted, the CLI generates a starting seed and prints it. Pre-existing output files are rejected.
- `--rng mt19937` keeps the original generator. Use `--rng philox` for channel-major Philox4x32-10 noise when checking an image against Tela.
- The default applies a second NVFP4 projection to the activation quantization residual in the final DiT step. It also multiplies that last update by 1.15 to reduce grain. Use `--fast` to skip both changes and follow the checkpoint schedule exactly.
- `--attention auto` is the default. At 4,096 or more total DiT tokens it uses NVFP4 in the middle 40 blocks and FP8 in the first 3 and last 7. Shorter sequences stay on FP8. Reference images contribute to the token count.
- `--attention fp4` selects native NVFP4 attention for all 50 DiT blocks. This is the fastest UHD mode in the [eight-image benchmark](BENCHMARK.md). For fine patterns, distant architecture and other sensitive details, `--attention fp8` retains the previous cuDNN path. Changing precision can also change composition for the same seed.
- `--profile` reports per-step latent RMS and CUDA event totals for the DiT. Standard runs report stage timings on stderr and output paths with seeds on stdout.

The CLI computes conditioning once per invocation. When the VRAM budget allows room for the VAE, `decode_schedule=per_seed` decodes each image immediately. The first file is ready as soon as its path and seed are printed. PNG encoding overlaps the next denoising pass. At 8,192 or more tokens it can stream up to eight blocks through a shared device slot to make room for early decoding. With less available VRAM, `decode_schedule=after_dit` keeps latents in host memory and decodes after releasing the DiT. This schedule also handles `--count 1`.

See [measurements](BENCHMARK.md) for stage timings and the tradeoff between first PNG latency and weight residency.

## Compare image quality

Run five fixed prompts at their original sizes with both modes. The prompts in [tests/prompts](tests/prompts) match the `revised_prompt` fields from MiniMax H3 Image. The local pairs use seed 2026 by default. The API sampled independently.

```sh
python3 tools/quality.py --output outputs/comparison
```

Open `outputs/comparison/index.html` and click on a preview to move the 100% crops. The two local crops move together. To add the official column, pass `--official DIR` with local copies of `detailed.png`, `portrait.png`, `still-life.png`, `landscape.png` and `large.png`. Matching JSON sidecars, if present, are checked for prompt agreement. Use `--report-only` to rebuild the page from the existing images and logs. The script makes no API requests. The viewer copies external PNGs into an `assets/` subdirectory. Keep the report directory together when moving or serving it.

## Implementation

- Background workers queue readahead for two layers at a time. A bounded ring of pinned buffers stages weight transfers. Qwen streams 50 layers, expanding Comfy NVFP4 into BF16 for each projection. Reference images feed both the vision transformer and the causal VAE encoder.
- The SM120 path uses cuBLASLt NVFP4 with per-16 activation scales and BF16 rank-32 correction. Dedicated kernels fuse adaptive RMSNorm and NVFP4 packing. The rank-32 up projections run inside the QKV, SwiGLU and residual kernels using BF16 Tensor Core instructions. VAE patch assembly and overlap blending run on the GPU. The native attention kernel evaluates dense QK and PV with block-scaled E2M1 operands and FP32 accumulators. K centering and per-group scale selection reduce quantization error. Each CTA stages two K/V tiles and uses online softmax, with the denominator computed from the same packed probabilities as the numerator. cuDNN executes FP8 DiT attention and BF16 encoder and decoder attention.
- The VRAM planner checks CUDA and NVML before allocating the DiT. When necessary it distributes nonresident blocks across the forward pass and prefetches them through a device slot on a separate stream. Up to 16 blocks can be staged in pinned host memory. Desktop memory use can change while a job runs.
- The image implementation used Tela as a reference for tensor layouts and numerical comparisons. The video build reuses its AV codecs, conditioning layout, sampler primitives and quantizer. Running the CLI requires no separate Tela installation.

## License

[AGPL-3.0](LICENSE)
