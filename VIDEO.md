# Local H3 video

Build the [main CLI](README.md#build). Run one process per clip. The default output is a 5-second, 3840×2160, 24 FPS AV1 MP4 with 32 kHz stereo AAC. Use a fresh output name for each invocation.

All three modes use **Sulphur-3 Ref2VA** for text, first/last frames and references.

| Preset | Canvas → MP4 | LoRA | Steps | Attention | Output |
|---|---|---|---:|---|---|
| Default (step reuse) | 1344×768 → 3840×2160 | Pika Flex Ref2VA | 6 | FP4 | `output.mp4` |
| `--no-step-reuse` | 1344×768 → 3840×2160 | Pika Flex Ref2VA | 6 | FP4 | `output.mp4` |
| `--fast-preview` | 448×256 | Ref2VA Turbo | 2 | FP4 | `preview.mp4` |

Use a preview to check the subject, action and camera motion. It preserves the duration, frame rate and audio mode. Composition and sound can change when rendering at full size with the same seed. Explicit options take precedence in either order. For example, use `--fast-preview --size 256x448` for portrait or `--fast-preview --steps 4` for the Turbo adapter's original step count. A different `--lora` or `--schedule` selects its own step count unless you pass `--steps`.

Both full-size modes use [folded Flex](#offline-conversion) when installed. With only the portable checkpoint they load the Flex adapter at runtime. To reproduce the earlier runtime Flex preset, use `--lora flex --attention auto --no-step-reuse`. Preview keeps the runtime Turbo adapter for motion and detail.

```sh
build/h3 video --fast-preview --ref fox.png --seed 2026 --prompt "The fox in <Picture 1> turns toward the camera."
build/h3 video --ref fox.png --seed 2026 --prompt "The fox in <Picture 1> turns toward the camera."
```

### Output resolution

`--size` sets the generation canvas. By default the CLI generates at 1344×768, crops six rows from both the top and bottom, and applies NVIDIA VSR Ultra to produce 3840×2160. With `--size 768x1344`, it crops six columns from each side and exports 2160×3840. Both paths preserve the aspect ratio of the cropped image. The DiT token count and VAE dimensions stay at the generation size.

Use `--no-vsr` to export the full canvas without cropping or scaling. Other canvas sizes, `--fast-preview` and CPU `--encoder x264` always keep the original dimensions. All NVENC codecs use the same resolution rules. The CLI logs `output_size` and `vsr` before inference.

```sh
build/h3 video --prompt "A kingfisher dives into a stream." -o uhd.mp4
build/h3 video --no-vsr --prompt "A kingfisher dives into a stream." -o native.mp4
build/h3 video --size 768x1344 --prompt "A kingfisher dives into a stream." -o portrait.mp4
```

### Optional DLSS neural rendering

```sh
build/h3 video --dlss --prompt "A ceramic artist turns to the camera in soft window light." -o artist.mp4
```

`--dlss` enables Small31 FP8 at full strength on the 4K VSR output. The default remains VSR Ultra alone. This feature uses the community [DLSS-NR CUDA implementation](https://github.com/DylanWaken/DLSS5-Pytorch/tree/09befd1ef418c8d23be8db8d33cb8fa1c2b009db) in the same Linux process. It accepts the 1344×768 and 768×1344 canvases with any supported NVENC encoder. The CLI rejects `--fast-preview`, `--no-vsr`, CPU x264 and other canvas sizes when combined with `--dlss`.

NVIDIA Optical Flow estimates backward motion on the cropped VAE frames. The module scales these vectors to the 4K grid and uses them to reproject the previous neural output. The first frame uses zero motion and disables history blending. History continues across VAE chunks until the clip ends. The result goes directly to the existing CUDA NV12 conversion and NVENC. `--profile` reports `dlss_init_ms` inside the video decode interval.

#### One-time setup

The standard build skips the optional dependencies. For `--dlss`, use the NVIDIA Optical Flow driver library, the pinned SM120 extension and a matching LibTorch installation. Tested with PyTorch and LibTorch 2.9.1+cu128. Build the extension with CUDA 12.8 and keep the H3 build on CUDA 13.3. The native module needs the LibTorch libraries on the dynamic loader path. Python is only used to build the extension and prepare the checkpoint.

Run from the project root after configuring the [standard build](README.md#build). Set `LIBTORCH` to the LibTorch installation root. The extension checkout uses Git LFS for the checkpoint. If you already have the Small31 file, supply it to the packing command and skip the LFS pull.

```sh
export NR_SRC="$PWD/build/dlssnr-src"
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/DylanWaken/DLSS5-Pytorch.git "$NR_SRC"
(
    cd "$NR_SRC"
    GIT_LFS_SKIP_SMUDGE=1 git checkout 09befd1ef418c8d23be8db8d33cb8fa1c2b009db
    git lfs pull --include='ckpts/dlss5_nr_small31.pt'
    export CUDA_HOME=/usr/local/cuda-12.8
    export PATH="$CUDA_HOME/bin:$PATH"
    TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=4 python3 setup.py build_ext --inplace
)
cmake -S . -B build -DH3_DLSS_SOURCE_DIR="$NR_SRC" -DCMAKE_PREFIX_PATH="$LIBTORCH"
cmake --build build --target h3 -j 4
PYTHONPATH="$NR_SRC" python3 tools/pack_dlss.py "$NR_SRC/ckpts/dlss5_nr_small31.pt"
```

Keep `build/dlss/` beside the executable. The packed weights live at `dlss/small31.fp8` under the video model root. For a custom `--models VIDEO_DIR`, pass `-o VIDEO_DIR/dlss/small31.fp8` to the packer. The packer checks the FP8 record order and digest and requires a new output file. The CLI loads the optional module only when `--dlss` is present. For an offline build, `FETCHCONTENT_SOURCE_DIR_OPTICAL_FLOW` can point at the unpacked [Optical Flow headers](https://github.com/NVIDIA/NVIDIAOpticalFlowSDK/tree/edb50da3cf849840d680249aa6dbef248ebce2ca).

### Video encoding

Media I/O runs in process. The build requires `libavcodec` and `libavformat` 60+, `libavutil` 58+, `libavfilter` 9+ and `libswscale` 7+. Keep their shared libraries available at runtime. The CLI checks encoder registration before inference. The driver must support the chosen NVENC codec.

For NVENC, the VAE emits finalized RGB chunks on its CUDA stream. The CLI selects the final frames before scaling. VSR uses a pair of reusable CUDA RGBA8 buffers, one effect per clip and the VAE stream. A CUDA kernel writes limited-range BT.601 NV12 into device-backed FFmpeg frames. The NVENC backend of `libavcodec` shares the inference CUDA context. Only compressed video packets reach the CPU for MP4 muxing. Stereo AAC encoding runs on the CPU at 192 kbps unless `--silent` is set. The CPU x264 option uses host RGB and software conversion.

Video references use NVDEC when available and fall back to software decoding. Reference conditioning still uses host RGB for Qwen and VAE input. Neither reference decoding nor export launches a subprocess.

The log reports `host_rgb_bytes=0` for NVENC. Compare the sum of `encoder_init_ms`, `decode_ms` and `mux_ms` across builds. Most encoding now occurs inside `decode_ms`, and `mux_ms` includes draining the encoder, AAC and MP4 finalization.

With `--profile`, the CLI also reports `video_vae_ms` and `audio_vae_ms`. These are overlapping wall times inside `decode_ms`. Video timing includes VSR and submission to NVENC. When VSR is active, `vsr_init_ms` measures the initial setup inside `video_vae_ms`. Audio timing includes any remaining wait for the audio weights and the work on a separate CUDA stream. It is zero for `--silent` and `--reuse-audio`. See the [VAE measurements](BENCHMARK.md#video-vae).

| Option | FFmpeg encoder | Preset | Default quality |
|---|---|---|---|
| `--encoder av1` (default) | `av1_nvenc` | P5 | CQ 24 |
| `--encoder hevc` | `hevc_nvenc` | P5 | CQ 18 |
| `--encoder h264` or legacy `--encoder nvenc` | `h264_nvenc` | P5 | CQ 17 |
| `--encoder x264` | `libx264` (CPU) | fast | CRF 17 |

Use `--cq N` with NVENC for a custom quality target. Fractional values are accepted in the range 1–63 for AV1 and 1–51 for HEVC and H.264. AV1 and HEVC use VBR with a 100 Mbps ceiling and a 200 Mbit buffer. All modes use 8-bit `yuv420p` and MP4 fast start.

### Step reuse

Six-step Flex enables residual reuse by default. Use `--no-step-reuse` to evaluate all 50 blocks at every step. Preview, other schedules and other step counts automatically disable reuse. Existing commands with `--step-reuse` still work for six-step Flex and report an error for incompatible options. The startup log shows `step_reuse=on` or `step_reuse=off`.

```sh
build/h3 video --no-step-reuse --ref fox.png --seed 2026 \
    --prompt "The fox in <Picture 1> turns toward the camera." -o full.mp4
```

Steps 1 and 2 run in full. Steps 3 and 5 also run in full and save the joint hidden-state change across blocks 4 through 31 (one-based). Steps 4 and 6 apply the preceding change to their own input at block 4, then recompute blocks 32 through 50. All executed attention layers remain dense. The sampler still performs six updates. The residual lives on the GPU for one clip and requires 10,752 bytes per sequence row (about 409 MiB at 39,932 rows).

This approximation can change detail, movement and generated audio at the same seed. Prefer `--no-step-reuse` for audio-sensitive work. Use `--profile` to see `gpu_cache_ms` on steps 3 and 5 and `gpu_reuse_ms` on steps 4 and 6.

## Video models

Use a Linux filesystem for all inputs to the runtime. The default model directory is `models/video` or `$H3_MODELS/video`. The video subcommand accepts `--models DIR` pointing directly at that directory. Keep the files for the desired tasks and share the encoder, tokenizer and VAEs.

```text
models/video/
  text_encoders/
    qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
    qwen2-tokenizer/{vocab.json,merges.txt,tokenizer_config.json}
  vae/
    minimax_h3_video_vae_int8_convrot.safetensors
    minimax_h3_audio_vae_fp32.safetensors
  diffusion_models/
    sulphur-3-ref2va-nvfp4.safetensors
    sulphur-3-ref2va-flex.h3  (optional, accelerates the full-size preset)
  loras/
    pika_h3_flex_ref2va_v1_bf16.safetensors
    minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors
```

Convert [Sulphur-3](https://huggingface.co/SulphurAI/Sulphur-3)'s `s3_ref2va.safetensors` once using the [offline converter](#offline-conversion). The Qwen checkpoint and tokenizer already used for images can be linked here. Use the [Comfy-Org H3 files](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main) for the VAEs, Qwen and acceleration adapters. Optional [FL2VA and Ref2VA NVFP4 weights](https://huggingface.co/sfumato-ai/MiniMax-H3-NVFP4/tree/main/dit) and [Singularity v1.3 NVFP4](https://huggingface.co/sfumato-ai/MiniMax-H3-Singularity/tree/main/v1.3) work directly. [Checksums](video-models.sha256) identify the specific test files, including optional models. The tested local Ref2VA is an earlier calibration. The Sulphur-3 output hashes can vary with calibration and toolchain. See [measured performance](BENCHMARK.md#video-inference).

| `--model` | Default task | Default schedule |
|---|---|---|
| `fl2va` | Text or first and/or last frame | Flex, 6 LCM updates |
| `ref2va` | One or more reference assets, optionally with keyframes | Turbo, 4 LCM updates |
| `singularity` | v1.3 hybrid, text or references | Base, 25 Euler updates |
| `singularity-v2` | Converted `singularity-v2-nvfp4.safetensors` | Base |
| `sulphur-3` | Converted `sulphur-3-nvfp4.safetensors`, text or keyframes | Base |
| `sulphur-3-ref2va` (default) | Text, keyframes or references | Flex, 6 LCM updates |
| File path | Explicit compatible video DiT | Base |

Use `--lora none` with the default model alias for base weights with 25 Euler steps. `--lora flex`, `--lora turbo` or `--lora FILE` add a runtime adapter on top of the SVDQuant residual. The supported acceleration layout uses rank 384 for joint QKV and 128 for the other projections. The optional FL Turbo and FL Flex filenames are `minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors` and `pika_h3_flex_fl2va_v1_bf16.safetensors`. An explicit `--steps N` overrides the preset step count.

### LoRA selection

| Options | Checkpoint and adapter |
|---|---|
| Default | Folded Flex when installed, otherwise base plus runtime Flex |
| `--fast-preview` | Base plus runtime Turbo |
| `--lora flex` | Base plus runtime Flex, even when folded Flex is installed |
| `--model FILE` with recognized folded Flex | Flex schedule with no runtime adapter |
| Folded Flex file with `--lora flex`, `--lora turbo`, `--lora FILE` or `--fast-preview` | Rejected before GPU initialization |

Use `--lora` at most once. `--lora none` disables runtime adapters. It cannot remove a LoRA already folded into a file. The CLI infers the schedule for recognized folded Flex and Turbo files and rejects conflicting schedules. For custom folds specify the intended schedule. The startup log shows the selected checkpoint, runtime adapter and schedule.

## Generation

```sh
build/h3 video --prompt "A blue kingfisher on a wet branch turns its head and sings over a bubbling stream." \
  --seed 2026 --profile -o bird.mp4

build/h3 video --first-frame start.png --last-frame end.png \
  --prompt "The camera tracks a fox walking across the snow." -o crossing.mp4

build/h3 video --ref fox.png --ref motion.mp4 --ref birds.wav \
  --prompt "The fox from <Picture 1> walks as in <Video 1>. Birdsong in the distance." \
  --duration 5 --size 1344x768 -o meadow.mp4

build/h3 video --model singularity --ref scene.jpg --lora turbo \
  --prompt "Slowly approach the red boat in <Picture 1>. Mist drifts across the water." -o lake.mp4
```

- Omit either keyframe to use only the other. The model conditions on the endpoints. Their exact pixels may change.
- Repeat `--ref` for PNG/JPEG images, MP4/MKV/MOV/WebM video or WAV/MP3/M4A/FLAC/AAC audio. References are indexed separately by type. Audio tracks from videos precede standalone audio. Reference video is sampled at 24 FPS for the VAE and 2 FPS in pairs for Qwen. Use `--reuse-audio FILE` for a fixed soundtrack instead of a soft audio reference. Short reused audio is padded and long audio is trimmed to output duration. `--silent` omits the final audio track.
- `--size` uses multiples of 32. `--duration` accepts integer seconds from 1 to 15. Short clips below four seconds are useful smoke tests. The model uses a 5 + 17k frame lattice. The mux stage uniformly selects frames including both endpoints and retimes generated audio to the requested duration.
- The CLI passes prompts directly to the encoder. See the [H3 prompt guide](https://github.com/MiniMax-AI/MiniMax-H3/tree/main/skills/h3-prompt-writing/references) for shot descriptions, dialogue and sound. This is local base inference without hosted prompt rewriting or 2K regeneration.
- `--attention auto` uses the same hybrid policy as image generation. Force `fp4` or `fp8` for comparisons. `--profile` emits per-step GPU event times. Text and vision have a combined 16,384-token budget. The AV sequence limit is 131,072 rows, including all reference and target rows. VRAM and host memory can limit the usable size sooner. Dense attention scales quadratically with sequence length.

## Offline conversion

The common runtime consumes self-contained NVFP4 with E2M1 codes, group size 16, E4M3 scales, a smooth factor per input channel and rank-32 BF16 corrections. The four main projections per transformer block are quantized. The refiner and heads use floating point. Use pruned Comfy BF16 or INT8 ConvRot sources. Native NVFP4 models already conforming to this layout need no conversion.

For the two Sulphur-3 Ref2VA presets, convert the BF16 source twice. The second command folds Pika Flex **before** NVFP4 quantization, then packs the file for SM120. The resulting checkpoint takes another 12.83 GB. It can change the scene at a fixed seed.

```sh
build/h3 convert --input s3_ref2va.safetensors -o models/video/diffusion_models/sulphur-3-ref2va-nvfp4.safetensors
build/h3 convert --input s3_ref2va.safetensors \
  --fold models/video/loras/pika_h3_flex_ref2va_v1_bf16.safetensors \
  -o models/video/diffusion_models/sulphur-3-ref2va-flex.h3
```

Only the regular `sulphur-3-ref2va` preset looks up this exact folded filename. Explicit `--lora` or `--schedule` bypasses this lookup.

New folded exports carry `h3.folded_lora` metadata in both formats. Packing a portable folded checkpoint preserves this marker. Allow space for an intermediate and final file when exporting with `--fold`. The converter rejects duplicate files and multiple recognized acceleration adapters.

Legacy files without metadata use the stems `flex`, `turbo`, `*-flex` or `*-turbo` for identification. Other legacy packed files reject runtime LoRAs. Use the original base file for runtime adapters. Unmarked portable files with other names are treated as base weights, so keep the suffix on old folded exports.

The same converter supports the other video checkpoints.

```sh
build/h3 convert --input s3.safetensors -o models/video/diffusion_models/sulphur-3-nvfp4.safetensors

build/h3 convert --input minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --fold models/video/loras/pika_h3_flex_fl2va_v1_bf16.safetensors -o flex.h3
build/h3 video --model ./flex.h3 --schedule flex --prompt "A falling leaf lands on a pond." -o leaf.mp4
```

Use `.safetensors` for the portable NVFP4 output. The optional `.h3` export first converts to NVFP4 if needed, then precomputes cuBLASLt scale tiling and folds smoothing into the rank-32 down factors. Blocks can be uploaded contiguously. The private tensor namespace distinguishes these files from portable checkpoints. For a quantize-and-pack operation allow disk space for both outputs during conversion.

The build places `assets/h3-act-scales.safetensors` beside the executable. Keep it there when moving the converter or provide `--act-scales FILE`. `--hessians DIR` optionally supplies existing calibration data. The default conversion uses the bundled activation statistics, so results can differ from models with separately collected per-model Hessians.

### Additional input formats

[Singularity v2](https://huggingface.co/WarmBloodAban/Minimax-h3_Singularity) in full Comfy BF16 form first needs the time embedder mapped to an eight-dimensional basis. The optional Python tool uses PyTorch and safetensors, fits the post-SiLU time curve at 1,025 samples, and projects all 51 AdaLN layers. Allow about 40 GB for the intermediate file. The runtime never imports Python.

```sh
python3 tools/prepare_video.py full-bf16.safetensors pruned.safetensors
build/h3 convert --input pruned.safetensors -o models/video/diffusion_models/singularity-v2-nvfp4.safetensors
```

For [Sulphur-3](https://huggingface.co/SulphurAI/Sulphur-3) use the BF16 source directly. The optional Corrector is a separate network and is outside this pipeline. If only the grouped `asym_w4a8_int8` checkpoint is available, install `comfy-kitchen==0.2.39` and run `python3 tools/prepare_video.py --w4a8 input.safetensors pruned.safetensors` before conversion. Expect additional error from requantizing 4-bit weights.

## Validation

```sh
ctest --test-dir build --output-on-failure
python3 -m unittest discover -s tests
python3 tests/video_smoke.py --binary build/h3
```

The last command requires the default Sulphur-3 Ref2VA checkpoint, both adapters and all four video encoders listed above. It runs the CLI with an empty PATH, then uses external `ffmpeg` and `ffprobe` to verify the files. It generates eleven short clips covering text, keyframes, mixed references, step reuse, full evaluation, UHD, native output, preview and explicit overrides. It checks the model, adapter, schedule, step and reuse counts, host RGB usage, codec, pixel format, size, frame count, timing, audio mode and decode integrity. Add `--dlss` to the smoke command to render a twelfth clip and check that neural rendering changes the video while retaining identical AAC packets.

## Comparing performance and quality

Run each build with the same reference and seeds, using a new output directory. The timer includes process startup and shutdown. The benchmark checks MP4 decoding after the timer stops. See the [results and reference fingerprint](BENCHMARK.md#sulphur-3-ref2va-presets).

```sh
python3 tools/benchmark_video.py --ref fox.png --prompt-file tests/prompts/video-fox.txt \
    --seeds 2026 2027 --output outputs/trial
```

Add `--compare-reuse` to compare `default` (reuse) with `full` (`--no-step-reuse`). The script alternates execution order across seeds and retains the log and MP4 for each run.

Run quality evaluation separately to keep GPU memory and timing independent. The optional evaluator uses Python with NumPy, OpenCV, PyTorch, torchvision, timm and PIQ. The tested versions include PyTorch 2.9.1, torchvision 0.24.1, timm 1.0.22 and PIQ 0.8.0. Download the [DINO ViT-B/16 backbone](https://dl.fbaipublicfiles.com/dino/dino_vitbase16_pretrain/dino_vitbase16_pretrain.pth) into the local metrics directory. PIQ downloads [BRISQUE weights](https://github.com/photosynthesis-team/piq/releases/download/v0.4.0/brisque_svm_weights.pt) on first use or reads them from `$TORCH_HOME/hub/checkpoints`.

```sh
export TORCH_HOME=models/video/metrics
python3 tools/video_quality.py --dino "$TORCH_HOME/dino_vitbase16_pretrain.pth" \
    --ref fox.png outputs/trial/*.mp4 > outputs/trial/quality.csv
```

- `dino_ref` averages cosine similarity to the reference over all frames. Full-frame features include the background.
- `dino_consistency` uses the [VBench subject consistency aggregation](https://github.com/Vchitect/VBench/blob/master/vbench/subject_consistency.py). It averages similarity to the preceding frame and the first frame. This local implementation rounds the resized long edge to a multiple of 16 for timm.
- `flow_px_per_frame` averages the magnitude of Farnebäck optical flow over adjacent frames, scaling the long edge to 448 pixels. Camera movement contributes. Read this alongside consistency to spot loss of motion.
- `brisque` and `sobel_rms` sample every tenth frame at native resolution. Compare within the same preset. Lower BRISQUE indicates fewer predicted spatial distortions. Higher Sobel RMS means stronger edges, including those from noise. Both can miss motion artifacts.
