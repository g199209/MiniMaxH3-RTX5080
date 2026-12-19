# MiniMax H3 Image on RTX 5080

A single-process Linux CLI for text-to-image and multi-reference generation on the 16 GB RTX 5080. The engine implements Qwen3-VL, the 50-block H3 Image DiT with six PDD steps, and both directions of the image VAE in C++ and CUDA. It writes RGB PNG files. All inference runs locally.

## Build

Tested on Ubuntu 24.04 under WSL2 with a CUDA 13.5-capable host driver, CUDA Toolkit 13.3, cuDNN 9.29 for CUDA 13, and CMake 4.1.2. The build needs a C++23 compiler, nvcc with C++20 support, and the development headers for CUDA and cuDNN. The engine targets SM120. The NVFP4 attention translation unit targets `sm_120a` for architecture-specific Tensor Core instructions.

```sh
sudo apt-get install -y build-essential ninja-build libpng-dev libjpeg-dev libicu-dev nlohmann-json3-dev
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 4
ctest --test-dir build --output-on-failure
```

CMake downloads the pinned NVIDIA cuDNN frontend headers and verifies the archive. For an offline build set `-DFETCHCONTENT_SOURCE_DIR_FRONTEND=...` to a local cuDNN frontend v1.19.1 checkout. The runtime uses CUDA, cuBLASLt, cuDNN, ICU, libpng and libjpeg. Python is only used by the benchmark script.

## Models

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

- `--size` defaults to 1920x1088. Except for UHD, both dimensions must be multiples of 32 and at least 256. The pixel limit is 16 Mi pixels. Available VRAM and sequence length also constrain larger jobs.
- Repeat `--ref` for PNG or JPEG inputs, in prompt order. Each reference is resized on a 32-pixel grid with a target short edge of 1024 and a maximum long edge of 2048.
- `--count` defaults to four. Use an output directory (default `outputs/`) or pass `--count 1` to write one PNG. Seeds advance by one from `--seed`. If omitted, the CLI generates a starting seed and prints it. Pre-existing output files are rejected.
- `--rng mt19937` keeps the original generator. Use `--rng philox` for channel-major Philox4x32-10 noise when checking an image against Tela.
- `--attention auto` is the default. At 4,096 or more total DiT tokens it uses NVFP4 in the middle 40 blocks and FP8 in the first 3 and last 7. Shorter sequences stay on FP8. Reference images contribute to the token count.
- `--attention fp4` selects native NVFP4 attention for all 50 DiT blocks. This is the fastest UHD mode in the [eight-image benchmark](BENCHMARK.md). For fine patterns, distant architecture and other sensitive details, `--attention fp8` retains the previous cuDNN path. Changing precision can also change composition for the same seed.
- `--profile` reports per-step latent RMS and CUDA event totals for the DiT. Standard runs report stage timings on stderr and output paths with seeds on stdout.

The CLI computes conditioning once per invocation. When the VAE fits alongside all 50 DiT blocks with room for scratch buffers and desktop usage, `decode_schedule=per_seed` decodes each image immediately. The first file is ready as soon as its path and seed are printed. PNG encoding overlaps the next denoising pass. With less available VRAM, `decode_schedule=after_dit` keeps latents in host memory and decodes after releasing the DiT. This schedule also handles `--count 1`.

On the tested RTX 5080, four UHD images took about 29 s with the first PNG ready in about 11 s using per-seed decoding. See [the benchmark](BENCHMARK.md) for the test conditions and memory tradeoff.

## Implementation

- Background workers queue readahead for two layers at a time. A bounded ring of pinned buffers stages weight transfers. Qwen streams 50 layers, expanding Comfy NVFP4 into BF16 for each projection. Reference images feed both the vision transformer and the causal VAE encoder.
- The SM120 path uses cuBLASLt NVFP4 with per-16 activation scales and BF16 rank-32 correction. Dedicated kernels fuse adaptive RMSNorm and NVFP4 packing. The rank-32 up projections run inside the QKV, SwiGLU and residual kernels using BF16 Tensor Core instructions. VAE patch assembly and overlap blending run on the GPU. The native attention kernel evaluates dense QK and PV with block-scaled E2M1 operands and FP32 accumulators. K centering and per-group scale selection reduce quantization error. Each CTA stages two K/V tiles and uses online softmax, with the denominator computed from the same packed probabilities as the numerator. cuDNN executes FP8 DiT attention and BF16 encoder and decoder attention.
- The VRAM planner checks CUDA and NVML before allocating the DiT. When necessary it distributes nonresident blocks across the forward pass and prefetches them through a device slot on a separate stream. Up to 16 blocks can be staged in pinned host memory. Desktop memory use can change while a job runs.
- The engine supports this checkpoint family and image inference only. The [Tela v0.5.20 source](https://github.com/sfumato-ai/tela/tree/v0.5.20) served as a reference for tensor layouts and numerical comparisons. Running the CLI requires no Tela installation.

## License

[AGPL-3.0](LICENSE)
