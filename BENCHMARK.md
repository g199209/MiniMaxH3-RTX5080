# RTX 5080 measurements

## Video inference

### Optional Small31 neural rendering

A three-second portrait clip used seed 2026, the default 1344×768 canvas, 3840×2160 VSR Ultra output, 72 frames and AV1 CQ 24 on the RTX 5080. The first process used `--dlss`, the second omitted it. Decoder and export timings include encoder setup, VAE decode, VSR, any neural rendering, NVENC, audio and mux.

| Mode | Decode and export (s) | CLI wall (s) |
|---|---:|---:|
| VSR Ultra | 4.56 | 27.62 |
| VSR Ultra + Small31 FP8 | 6.50 | 28.41 |

The extra decode and export time was 1.95 s in this pair. Loading varied across processes. The two files had identical AAC packets. The default and fast preview outputs each matched their pre-change MP4 byte for byte. A separate one-second portrait-orientation trace recorded 24 Small31 preprocess and postprocess calls for 24 exported frames. Nsight Systems reported no device-to-host transfers between the first neural input preparation and the last NV12 conversion.

### Default 4K export with NVIDIA VSR Ultra

The [fox shot](tests/prompts/video-fox.txt) used seed 2026 and the default Sulphur-3 Ref2VA configuration on an RTX 5080. Each CLI invocation generated 120 frames and stereo audio at 24 FPS for five seconds. Timings are in seconds. The VSR setup column is included in decode and export, which sums encoder initialization, decode and mux. The CLI column also includes startup, inference and teardown. Device-wide memory usage was sampled every 200 ms with `nvidia-smi`.

| Run | Output | VSR setup | Decode and export | CLI | Peak GPU memory (MiB) |
|---|---|---:|---:|---:|---:|
| Default | 3840×2160 | 0.392 | 7.538 | 52.88 | 15,477 |
| `--no-vsr` | 1344×768 | — | 6.192 | 47.88 | 15,481 |
| `--fast-preview` | 448×256 | — | 1.251 | 9.90 | 15,128 |
| Default repeat | 3840×2160 | 0.398 | 7.146 | 47.14 | 15,163 |

The 4K path added 0.95–1.35 s to decode and export, including the larger NVENC surfaces and bitstream. Text encoding and DiT loading together varied from 5.61 to 8.79 s in the two default runs. Both 4K files were byte-identical. Their AAC packets matched native output. The native and preview clips matched the corresponding pre-VSR files byte for byte. These runs used a populated driver cache.

A separate Nsight Systems run used a silent one-second portrait clip. Of 39 VAE frames, the CLI selected 24. Each selected frame had one center crop and RGBA packing kernel and one NV12 conversion. The SDK transferred packed RGBA to and from CUDA arrays. No device-to-host transfers occurred from the first crop through the end of export. The encoded file contained 24 frames at 2160×3840.

The earlier video measurements below use native export. Use `--no-vsr` to reproduce that output geometry.

### Video DiT linear projections

The [fox shot](tests/prompts/video-fox.txt) used seed 2026, Sulphur-3 Ref2VA, 120 output frames, stereo audio and AV1 CQ 24. Each mode ran twice per build, alternating baseline (`1c84ae0`) and optimized (`d7d1751`) processes with `--profile`. The table reports means in seconds. Projections sum the CUDA event times for QKV, output, FC1, FC2 and the final gated residual. They include packing and rank-32 corrections.

| Mode | Build | QKV | Output | FC1 | FC2 | Residual | Projections | DiT | CLI wall |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1344×768 Flex | Before | 4.356 | 1.878 | 4.541 | 3.692 | 0.345 | 14.812 | 33.869 | 46.99 |
| 1344×768 Flex | After | 4.125 | 1.815 | 4.323 | 3.483 | 0.344 | 14.090 | 33.210 | 47.19 |
| 448×256 Turbo | Before | 0.363 | 0.119 | 0.302 | 0.210 | 0.016 | 1.010 | 1.158 | 9.56 |
| 448×256 Turbo | After | 0.346 | 0.116 | 0.289 | 0.204 | 0.017 | 0.972 | 1.118 | 10.16 |

The two default runs saved 0.58 and 0.86 s in projections. Preview saved 42 and 35 ms. Startup and model loading varied more than the GPU savings. Default wall times were 46.05 and 47.93 s before, 47.78 and 46.60 s after. Both modes produced byte-identical MP4s across builds.

For aligned video projections with at least 4,096 padded rows, the first lookup for a shape checks up to 16 cuBLASLt candidates for a zero-workspace 256×128 tile. The leading heuristic remains the fallback. The fused RMSNorm packer loads weights, smooth scales and modulation parameters in 128-bit vectors. One experiment used 4,096-row chunks and ran the rank-32 down projection immediately after packing. It took 13.86 s for projections but changed the output, so the default retains 16,384-row chunks.

#### Kernel measurements

Separate Nsight Systems traces of the default clip measured 2,928 NVFP4 GEMMs across 244 block evaluations. Each projection handled 39,932 rows in two full chunks and a tail. Total GEMM time fell from 10.049 to 9.683 s. The 1,464 RMSNorm packing calls fell from 0.820 to 0.627 s. The earlier trace predates the VAE update and uses the same DiT projection code as the baseline.

Nsight Compute used the folded weights of block 17, synthetic activations and 16,384 rows. The warm GEMMs reached 88.9% (QKV), 90.7% (output), 87.7% (FC1) and 94.7% (FC2) tensor pipeline activity relative to peak sustained elapsed cycles. RMSNorm packing reached 79.4% of peak sustained DRAM throughput, up from 59.5%.

The largest remaining packing kernel, SwiGLU with rank-32 correction and FP4 quantization, took 1.220 s in the full run and reached 83.0% DRAM throughput in isolation. The four rank-32 down projections combined took 0.807 s. The FC2 path writes BF16 SwiGLU output for the rank-32 branch and reads it back. Removing this round trip would avoid about 559 GB of logical traffic across the clip (39,932 × 244 × 14,336 × 4 bytes). Any fused implementation must also cover the cost of the rank-32 reduction.

### Video VAE

The [fox shot](tests/prompts/video-fox.txt) used seed 2026, 120 output frames, generated stereo audio and the default AV1 encoder. The old CLI was `80fd005`. The final pair ran the optimized CLI first at each size. Each invocation started a fresh process. All times are seconds. The video and audio columns overlap inside decode. Video includes GPU conversion and NVENC submission. The last column includes all loading and inference.

| Mode | Version | Video VAE | Audio VAE | Decode | Encoder init + decode + mux | CLI wall |
|---|---|---:|---:|---:|---:|---:|
| 1344×768 | Before | — | — | 6.386 | 6.644 | 47.82 |
| 1344×768 | After | 5.815 | 0.436 | 5.889 | 6.091 | 46.60 |
| 448×256 | Before | — | — | 1.231 | 1.447 | 9.77 |
| 448×256 | After | 0.899 | 0.403 | 0.997 | 1.183 | 9.70 |

The final MP4s matched their respective baselines byte for byte. The decode savings were 0.50 s and 0.23 s. Independent startup and loading costs also affect wall time. The generated-audio decoder runs concurrently with the video decoder, using a nonblocking CUDA stream and a separate scratch arena (368 MB for 207 audio ticks). Silent and fixed-soundtrack runs bypass that worker.

#### Decoder experiments

Nsight Systems measured 5.82 s from the first video tile to the last finalized chunk in the original 1344×768 trace. The 36 transformer layers ran for seven temporal chunks. The biggest costs were INT8 SwiGLU (1.93 s), other INT8 GEMMs (1.82 s), attention with QKV preparation (0.92 s), and quantization including the residual and RMSNorm kernels (0.75 s). Nsight Compute on isolated projections at 43,128 rows measured 83.9% tensor pipeline activity for SwiGLU, 87.2% for QKV, 85.4% for the output projection and 93.6% for FC2.

Replaying the same latent without DiT, audio or encoding isolated the effect of batching. Three warm runs per configuration with interleaved order gave medians of 5.688 s with 24 tiles and 5.580 s with four. Decoder scratch fell from 3,825 to 2,772 MiB. The 124 RGB frames matched exactly. This change applies to 4×6 and 6×4 INT8 video tile grids. Preview already uses two tiles.

The existing fused SwiGLU and quantization path took 5.66 s against a 5.65 s control and changed the RGB output. Reducing the tile height from 256 to 224 brought the isolated decode down to 4.91 s, but VMAF against the original decoder fell to 97.68 mean and 86.27 minimum. A 288-pixel tile height took 4.87 s with 90.26 mean VMAF. These relative scores measure deviation from the baseline, using uncompressed frames before NVENC. The production decoder keeps the original tile dimensions and overlap.

### MP4 export

The CLI defaults to AV1 NVENC P5 at CQ 24. The previous pipe-based export took 0.675 s after decode on the 1344×768 fox clip (seed 2026). The new path converts and submits each chunk while decoding, so comparing only the final `mux_ms` would overstate the gain.

Replaying one DiT result with the same VAE, 120 output frames and stereo audio gave the following times. Each path ran once to warm up and three more times in interleaved order. The timer includes VAE decode, frame selection, conversion, encoder initialization, encoding, MP4 muxing and teardown. Both VMAF measurements used the same source frames converted to YUV420P. The AAC bitstreams matched.

| Output path | Median (s) | Range (s) | VMAF | MP4 bytes |
|---|---:|---:|---:|---:|
| Host RGB → pipe → FFmpeg | 6.230 | 6.218–6.304 | 97.705 | 5,590,489 |
| CUDA RGB → NV12 → NVENC | 5.920 | 5.855–5.963 | 97.684 | 5,591,884 |

The median saving was 310 ms (5.0% of decode and export). In independent CLI runs including the entire model, the measured times were 47.18 s and 47.21 s respectively. A 448×256 silent Nsight Systems trace showed eight VAE RGB downloads in the previous build (124 source frames, 42,663,936 bytes). The device path ran 120 conversion kernels with no device-to-host transfers from the first finalized frame onward.

In the full 1344×768 trace, 120 CUDA conversion kernels ran. The only CUDA device-to-host copy after the first finalized chunk was 1,324,800 bytes, matching the audio VAE output (207 ticks × 800 samples × 2 channels × 4 bytes). No raw video frames were downloaded. The CPU still receives the encoded bitstream for muxing.

#### Encoder comparison before in-process export

The sweep compared encoders against the original 120 RGB frames converted to YUV420P, with identical AAC audio. At a mean VMAF target of 98, HEVC CQ 18 scored 98.17 at 7.87 MB and AV1 CQ 23.46 scored 98.16 at 6.03 MB. Median export times over 12 alternating runs after warmup were 495 ms and 565 ms respectively. Both used P5 and the [VBR settings](VIDEO.md#video-encoding) in the CLI.

The video timings below predate the switch to AV1 and used H.264 NVENC.

### Current defaults and remaining costs

With the same fox input and seed 2026, the default six-step Flex process took 47.74 s versus 55.73 s with `--no-step-reuse`. The full run went first. The default, full and preview MP4s each matched the corresponding earlier result byte for byte.

| Mode | Attention | Other DiT | Qwen | DiT load | Decode | Wall |
|---|---:|---:|---:|---:|---:|---:|
| Default | 18.79 | 14.71 | 3.14 | 2.55 | 6.24 | 47.74 |
| `--no-step-reuse` | 23.08 | 17.97 | 3.41 | 2.57 | 6.32 | 55.73 |

Times are seconds. Attention and other DiT sum to the denoising stage. The default spent 14.28 s in the four projection stages, including packing, low-rank corrections and related kernels. A separate synthetic NVFP4 GEMM test used 32 MiB workspace and seven cuBLASLt candidates per shape. It tested 16,384 and 7,168 rows for each projection. Weighting the measured medians by two full chunks and one tail across 244 block evaluations gave potential savings of 0.51 and 0.52 s in two runs. The [later projection measurements](#video-dit-linear-projections) cover the new tile preference.

A separate prototype reused blocks 4–31 from step 3 on step 4 of a four-step Flex run. It took 38.20 s overall and 23.56 s in DiT. Against the earlier four-step dense clip, DINO reference was 0.8573 versus 0.8567 and flow was 2.38 versus 2.40 px/frame. The default six-step clip had stronger edges (Sobel RMS 8.53 versus 7.70) and lower motion (1.91 px/frame). This single-seed experiment is excluded from the CLI. `--steps 4` continues to run full evaluation.

### Cross-step reuse

The [default step reuse mode](VIDEO.md#step-reuse) keeps the six Flex sampler updates and dense attention. On steps 3 and 5, for the mapping F through blocks 4–31, save the BF16 difference F(x) − x. On the next step, replace just that block range by y + F(x) − x, where y is the new input. New sampler noise makes y different from x. The outer 22 blocks still run. The two hits save 56 of 300 block evaluations. One joint residual occupies 409.46 MiB at 39,932 rows and is released before VAE decode.

The same build ran both modes in alternating order using the fox prompt and reference below. The RTX 5080 generated 120 frames at 1344×768, 24 FPS, with stereo audio. Each row represents a fresh CLI invocation. Attention is included in DiT. Times are seconds.

| Seed | Mode | Qwen | DiT load | Attention | DiT | Wall | DINO reference | Consistency | Flow | BRISQUE | Sobel RMS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2027 | Dense | 12.49 | 5.56 | 23.41 | 41.83 | 71.36 | 0.86345 | 0.97761 | 1.689 | 23.70 | 8.91 |
| 2027 | Reuse | 5.13 | 3.65 | 19.07 | 34.22 | 53.46 | 0.86360 | 0.97760 | 1.686 | 24.00 | 8.87 |
| 2026 | Reuse | 4.36 | 45.72 | 19.03 | 34.02 | 93.99 | 0.86225 | 0.97740 | 1.905 | 23.88 | 8.53 |
| 2026 | Dense | 4.30 | 3.09 | 23.50 | 41.81 | 59.16 | 0.86136 | 0.97961 | 1.901 | 24.39 | 8.51 |

Mean DiT time fell from 41.82 to 34.12 s (18.4%). Loading dominated the variation in wall time. A repeat of the slow seed 2026 reuse run spent 4.45 s loading DiT, 34.04 s denoising and 53.51 s overall. Its MP4 matched the first reuse run byte for byte.

The two seeds retained the fox's walk and head turn, with small changes in placement and texture. FFmpeg SSIM across all channels was 0.861 for seed 2026 and 0.888 for seed 2027. The generated stereo waveform's RMS level rose by 7.53 and 14.12 dB respectively. These measurements cover one wildlife shot with quiet ambient sound. Use `--no-step-reuse` for audio-sensitive work.

To run the same pair in both orders, append `--compare-reuse` to the [video benchmark](VIDEO.md#comparing-performance-and-quality) and set `--seeds 2027 2026`.

#### Selecting steps and blocks

For the seed 2026 fox run we sampled 64 video rows after every block. Each value below averages cosine similarity between matching rows of consecutive steps across 50 blocks. Attention uses all 7,168 channels before output projection. Hidden state uses the first 1,024 channels after the MLP residual. The sampling run was separate from timing.

| Step pair | Attention | Hidden state |
|---|---:|---:|
| 1 → 2 | 0.492 | 0.212 |
| 2 → 3 | 0.625 | 0.298 |
| 3 → 4 | 0.706 | 0.361 |
| 4 → 5 | 0.784 | 0.447 |
| 5 → 6 | 0.864 | 0.587 |

The following prototype sweep used the same reference, seed 2026, 1344×768 and 120 frames with generated audio. All timings measure denoising only. Blocks and steps are one-based. The first row uses the uninstrumented dense baseline.

| Reused data | Hit steps | DiT (s) | DINO reference | Consistency | Flow (px/frame) | BRISQUE | Sobel RMS |
|---|---|---:|---:|---:|---:|---:|---:|
| None | — | 41.47 | 0.8614 | 0.9796 | 1.90 | 24.39 | 8.51 |
| Blocks 5–14 | 6 | 40.33 | 0.8625 | 0.9789 | 1.90 | 23.92 | 8.54 |
| Blocks 7–18 | 4, 6 | 38.60 | 0.8588 | 0.9773 | 1.90 | 24.28 | 8.51 |
| Blocks 7–18 | 2, 4, 6 | 37.58 | 0.8607 | 0.9769 | 2.02 | 24.56 | 8.15 |
| Blocks 4–21 | 4, 6 | 36.70 | 0.8627 | 0.9783 | 1.89 | 24.47 | 8.45 |
| Blocks 4–21 | 2, 4, 6 | 34.25 | 0.8663 | 0.9802 | 2.31 | 26.07 | 8.04 |
| Blocks 4–31 | 4, 6 | 34.13 | 0.8623 | 0.9774 | 1.91 | 23.88 | 8.53 |
| FP8 attention outputs, 14 layers | 4, 6 | 39.26 | 0.8590 | 0.9795 | 1.88 | 24.37 | 8.14 |

The 14-layer attention cache took 3.73 GiB and left 28 resident blocks. Reusing the 4–21 residual as early as step 2 changed the opening pose and motion despite high DINO scores. The 4–31 residual on steps 4 and 6 kept the walk and head turn closer to the dense clip at comparable cost. Both the audio and video streams participate in the residual, so the generated soundtrack can change.

### Dense attention scheduling and the 85% target

The following historical measurements used full evaluation. Pass `--no-step-reuse` to reproduce their six-step Flex execution policy.

The follow-up to `930ab5f` kept dense FP4 attention and the original softmax. The block now finishes using its previous shared slot before each warp waits for the next TMA tile. The reduction starts from the first pair of scores and the kernel issues PV before accumulating the matching probability mass. These operations preserve the order of additions within each accumulator.

Nsight Compute measured the main `flash4` kernel using FP8 QKV captured after RoPE on the first step of the seed 2026 fox clip. Each input has 39,932 rows, 56 heads and 128 channels per head. Layer numbering starts at one. Each row compares the same captured input. All three BF16 output buffers matched byte for byte.

| Layer | Tensor pipeline before | After | SM cycles before (M) | After (M) |
|---|---:|---:|---:|---:|
| 4 | 70.59% | 72.02% | 194.15 | 190.31 |
| 24 | 71.17% | 72.53% | 192.58 | 188.97 |
| 46 | 71.54% | 72.92% | 191.58 | 187.96 |

On the complete seed 2026 Flex render, attention went from 23.65 to 23.31 s and denoising from 41.70 to 41.47 s. Wall time went from 56.28 to 58.48 s, so the small kernel improvement did not produce an end-to-end win on that run. Both the full-size and preview MP4s matched their respective baselines byte for byte. Compute Sanitizer passed memcheck, racecheck and synccheck on the 513-row test.

At layer 24 the optimized kernel spent 24.75% of active warp cycles waiting on fixed-latency dependencies, 24.67% on math pipeline throttling, 9.44% at barriers and 0.71% on long scoreboard stalls. These are per-warp counters. The metric for the utilization target is `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`.

With the same tensor work, 85% would require about 161 M elapsed cycles, down from 189 M. Replacing softmax and probability scaling with direct FP4 conversion on the same input took 155 M cycles and reached 88.24%, but yielded invalid attention. Overlapping QK with the previous tile's PV lowered barrier stalls but raised math pipeline contention. Several split-warp schedules spilled registers and were slower.

#### Sparse attention quality experiment

For the same seed 2026 shot, an experimental mask retained all conditioning and local video keys, sampling one in four distant video keys on just the middle two steps. The comparison used 1344×768, 120 frames, stereo audio and four Flex steps on both sides. Each time is one process. The [quality protocol](VIDEO.md#comparing-performance-and-quality) evaluates the resulting MP4s.

| Attention | GPU attention (s) | DiT (s) | Wall (s) | DINO reference | DINO consistency | Flow (px/frame) | Sobel RMS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense | 15.80 | 27.87 | 42.67 | 0.8567 | 0.9783 | 2.40 | 7.68 |
| Sparse middle steps | 11.08 | 23.11 | 39.53 | 0.8579 | 0.9730 | 2.48 | 7.17 |

The sparse clip lost edge detail. Sampling one in eight distant video keys on all six steps took 39.87 s but introduced visible noise and reduced reference similarity to 0.7480. These experiments were excluded from the CLI. Flex remains dense with six steps by default. Use `--steps 4` to compare the shorter dense schedule.

### SM120 dense attention

The RTX 5080 tests used the same [fox prompt](tests/prompts/video-fox.txt) and reference as the Sulphur-3 runs below. Each process generated five seconds of video with stereo audio at 24 FPS. The baseline was `fd4b1e8`. Seed 2026 ran baseline first, seed 2027 ran the new build first. All times are in seconds. CUDA events bracket the complete attention stage including FP8 to NVFP4 packing. DiT includes attention. Wall also includes loading, conditioning, decoding, output and teardown.

| Preset | Seed | Attention before → after | DiT before → after | Wall before → after |
|---|---:|---:|---:|---:|
| Flex 1344×768 | 2026 | 27.105 → 23.649 | 45.22 → 41.70 | 62.69 → 56.28 |
| Flex 1344×768 | 2027 | 27.423 → 23.822 | 45.77 → 42.00 | 64.50 → 56.42 |
| Turbo 448×256 | 2026 | 0.160 → 0.145 | 1.166 → 1.175 | 9.76 → 10.46 |
| Turbo 448×256 | 2027 | 0.160 → 0.142 | 1.182 → 1.188 | 14.22 → 10.62 |

All four pairs of MP4s matched byte for byte. Full-size attention saved 3.53 s on average (12.9%). The measured wall time difference also includes substantial variation in Qwen, DiT loading and decoding. Preview saved 16 ms in attention with no measurable improvement in overall denoising.

The kernel still evaluates all query/key pairs and accumulates in FP32. A single TMA transaction brings each 9 KiB KV tile into one of two shared memory slots. A transaction barrier tracks each slot across iterations. The kernel reuses group maxima from online softmax to quantize probabilities, exchanges packed E4M3 scales between lane pairs and loads the two V scales for each pair of MMA fragments together.

Nsight Compute on synthetic FP8 QKV at 39,932 rows and 56 heads of width 128 measured the following counters for the main `flash4` kernel. GPU clocks varied between runs. Elapsed cycles fell 13.6%. The kernel used 128 registers per thread with no spills. Compute Sanitizer reported no errors in memcheck, racecheck or synccheck at 513 rows.

| Counter | Before | After |
|---|---:|---:|
| SM frequency | 2.67 GHz | 2.58 GHz |
| Elapsed cycles | 224.26 M | 193.66 M |
| Tensor pipeline active, elapsed | 61.15% | 70.80% |
| DRAM throughput | 1.93% | 2.24% |
| L2 hit rate | 99.16% | 99.49% |
| Achieved occupancy | 33.25% | 33.24% |

With the same benchmark linked against the old and new kernels in ABBA order, median times for 39,932 rows were 92.64, 82.08, 82.40 and 93.54 ms. For 4,988 rows they were 1.70, 1.55, 1.56 and 1.72 ms.

To estimate remaining overhead, a separate diagnostic replaced online softmax and probability scaling with direct FP4 conversion of the scores. This retained the KV transfers and all 33 MMA instructions per warp per tile but produced invalid attention values. It ran in 64–66 ms versus 81–83 ms after warmup for the complete operation. The gap includes scheduling changes and gives a scale for the cost of normalization. The shipping kernel computes full softmax. With 23.74 s spent in attention per five-second Flex clip, each further 5% reduction would save about 1.19 s.

The optional benchmark runs without model files. It reports the median and range of five CUDA event batches after warmup. Pass a single row count to isolate a shape. Run profiling separately from timing.

```sh
cmake --build build --target bench_attention
build/bench_attention
ncu --kernel-name regex:flash4 --launch-skip 1 --launch-count 1 --clock-control none \
    --section SpeedOfLight --section Occupancy --section MemoryWorkloadAnalysis \
    --metrics sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed build/bench_attention 39932
```

### Sulphur-3 Ref2VA presets

Each row measures a new CLI process on the 16 GB RTX 5080 under WSL2 with `--profile`, 120 frames at 24 FPS and stereo audio. The [fox prompt](tests/prompts/video-fox.txt) and reference were fixed (PNG SHA256 `4dac9e2afd537d0199401caa0d49ce49dd161558d8c96adab601586d2de8bb95`). All times are seconds. Attention is part of denoising. Wall includes loading, NVENC, audio, muxing and shutdown. Filesystem cache state varies between runs.

| Preset | Seed | Build | Qwen | DiT load | Attention | Denoise | Decode | Wall |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 1344×768, Flex 6 | 2026 | Before | 4.01 | 3.42 | 35.19 | 59.12 | 7.56 | 76.20 |
| 1344×768, Flex 6 | 2026 | Optimized | 3.33 | 1.78 | 27.19 | 45.33 | 6.38 | 58.97 |
| 1344×768, Flex 6 | 2027 | Before | 4.03 | 4.08 | 34.93 | 58.71 | 7.49 | 76.55 |
| 1344×768, Flex 6 | 2027 | Optimized | 3.32 | 2.67 | 27.06 | 45.09 | 6.28 | 59.71 |
| 448×256, Turbo 2 | 2026 | Before | 3.66 | 2.91 | 0.16 | 1.17 | 2.38 | 11.50 |
| 448×256, Turbo 2 | 2026 | Optimized | 3.39 | 3.19 | 0.16 | 1.18 | 1.42 | 10.62 |

The baseline is `10b8aa9`. Seed 2026 used the final CLI. Seed 2027 used the same optimized kernels and presets with explicit FP4 during tuning. The full-size preset has 39,932 rows. Folding Flex before quantization and using FP4 for all 50 blocks reduced denoising to 47.25 s in an intermediate run. The warp-level softmax check then skips updating accumulator scales whenever a tile leaves all row maxima unchanged. The final attention stage accounts for 60% of denoising. Preparing the folded checkpoint took 50.64 s once and requires an additional 12.83 GB.

The 4,988-row preview already used FP4. Starting decoder preparation during sampling and overlapping Qwen and refiner reads with earlier work reduced startup and decode overhead. Repeated runs ranged from 11.50 to 11.64 s before and 10.22 to 10.62 s during final tuning. Qwen plus DiT loading still took 6.58 s on the final run. Doubling the layer prefetch window from two to four increased wall time in the preview sweep.

#### Quality checks

The [local evaluator](VIDEO.md#comparing-performance-and-quality) uses all 120 frames for DINO and optical flow and 12 frames for spatial statistics. Compare motion within a seed. A large decrease can make consistency look better while changing the action.

| Preset | Seed | Variant | DINO reference | DINO consistency | Flow (px/frame) | BRISQUE ↓ | Sobel RMS |
|---|---:|---|---:|---:|---:|---:|---:|
| Flex | 2026 | Before | 0.8491 | 0.9737 | 2.16 | 28.36 | 7.59 |
| Flex | 2026 | Optimized | 0.8614 | 0.9796 | 1.90 | 24.39 | 8.51 |
| Flex | 2027 | Before | 0.8415 | 0.9674 | 2.67 | 29.27 | 7.46 |
| Flex | 2027 | Optimized | 0.8635 | 0.9776 | 1.69 | 23.70 | 8.91 |
| Turbo | 2026 | Runtime, before and after | 0.8269 | 0.9447 | 3.47 | 24.56 | 11.66 |
| Turbo | 2026 | Folded, 2 steps | 0.7885 | 0.9570 | 2.28 | 9.68 | 10.04 |
| Turbo | 2026 | Folded, 3 steps | 0.8366 | 0.9788 | 2.93 | 24.28 | 11.42 |

Both full-size renders retained the rightward walk and turn toward the camera. Mean motion decreased by 12% and 37% across seeds. The old and new preview MP4s matched for seed 2026. The experimental two-step folded Turbo clip showed trails on moving legs despite a lower BRISQUE score. Three steps improved the outlines but changed the motion. The preview keeps the runtime adapter.

In a separate silent sweep at 448×256 with the same fox, Turbo at 1, 2, 3 and 4 steps took 0.60, 1.18, 1.75 and 2.35 s of denoising respectively (11.91, 12.12, 12.22 and 13.38 s wall). One step blurred the moving legs. Two steps kept the action readable. At this size Qwen and DiT loading dominate wall time, so filesystem cache state can outweigh a one-step difference.

### MiniMax FL2VA and Ref2VA

Each row measures one fresh CLI process at 1344×768, 24 FPS on the 16 GB RTX 5080 under WSL2. Wall time includes loading weights, decoding video and stereo audio, H.264 NVENC, AAC and MP4 muxing. Stage times are in seconds. The table uses seed 2026, profiling enabled and a warm or partially warm filesystem cache. Input and adapter choice affect the number of model evaluations. Flex uses six LCM steps, Turbo uses four.

| Task | Clip (s) | Attention | Tokens | Resident blocks | Qwen | Denoise | Decode | Wall |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| T2VA, Flex | 5 | fp4 | 37811 | 38 | 3.27 | 48.08 | 7.60 | 65.01 |
| I2VA, Flex | 5 | auto | 39777 | 38 | 3.98 | 58.56 | 7.66 | 76.65 |
| Ref2VA, Turbo | 5 | auto | 39932 | 37 | 3.98 | 39.17 | 7.50 | 57.43 |
| Ref2VA, Turbo | 5 | fp4 | 39932 | 38 | 4.15 | 34.99 | 7.56 | 53.22 |
| Ref2VA, Turbo | 10 | auto | 75510 | 32 | 5.10 | 113.42 | 13.36 | 139.82 |
| Ref2VA, Turbo | 15 | fp4 | 111186 | 23 | 3.72 | 190.32 | 18.71 | 222.39 |

The five-second reference runs used the same fox image and prompt. FP4 cut denoising from 39.17 s to 34.99 s, with visible changes to fur, background and the generated soundtrack. The two longer runs used the same lake reference. All target frames participate in global attention. Projection tiles cover at most 16,384 rows per launch. A separate early 15-second run with auto attention took 261.54 s, of which 224.28 s was denoising.

### Converter and residency checks

- The locally prepared Sulphur-3 video checkpoint took 39.00 s to convert from 40.23 GB BF16 to 12.83 GB NVFP4. The 1,532 tensor names, dimensions and storage types match the tested FL2VA, Ref2VA and Singularity v1.3 files after prefix normalization. Three seconds of 896×512 video with a kingfisher prompt took 43.82 s at 25 Euler steps and 20.93 s with Flex at six LCM steps. Denoising took 29.43 s and 8.48 s respectively.
- Singularity v1.3 generated a two-second 640×384 text-only clip in 22.25 s and a reference-conditioned clip with Turbo in 16.20 s. The full Singularity v2 variant was not benchmarked. A partial test of the original Singularity v2 time embedder and first AdaLN projection had a relative L2 error of 0.00020 over nine timesteps after the rank-eight fit. The grouped W4A8 path was exercised on one real Sulphur-3 projection.

- Pruned FL2VA INT8 to rank-32 NVFP4 took 38.91 s and produced a 12.83 GB file. The same conversion with Flex folded in took 39.66 s. Both used generic H3 activation scales.
- At 896×512 for three seconds, folding Flex into the same source checkpoint reduced DiT time from 8.59 s to 7.05 s. Resident blocks increased from 44 to 50. Folding before quantization changed the rendered scene.
- A separate comparison kept the converted model fixed and changed only the file layout. A five-second sample used 45 resident blocks, took 65.00 s with the packed file and 64.97 s with the portable file, and produced identical MP4 hashes. The portable file is sufficient for normal use.
- Video Qwen now uses the shared layer-streaming image engine. In a three-second text test its encoding time fell from 5.97 s to 3.21 s. The two-second mixed reference test took 4.34 s in Qwen versus 5.05 s before. Video conditioning includes temporal frame pairs.

See the [CLI and model guide](VIDEO.md) for inputs, schedules, conversion and integration tests.

## Native 5472×3072 and quality comparisons

All times include a fresh CLI process, loading, decoding, PNG output and teardown unless labeled as a stage. The benchmark checked image sizes and uniqueness and polled NVML every 50 ms. The four-image runs use consecutive seeds 2026–2029. The large canvas uses the short canal prompt.

| Mode | Images | Wall (s) | First PNG (s) | Mean denoise (s) | Peak VRAM (MiB) | Resident blocks |
|---|---:|---:|---:|---:|---:|---:|
| Before refinement | 1 | 22.20 | 22.00 | 13.68 | 15,364 | 50 |
| `--fast` | 1 | 22.61 | 22.51 | 14.74 | 14,735 | 50 |
| Default | 1 | 24.50 | 24.10 | 14.74 | 15,316 | 48 |
| Default, repeat | 1 | 30.46 | 30.18 | 14.90 | 15,560 | 50 |
| Refined, decode after DiT | 4 | 80.16 | 76.34 | 14.76 | 15,329 | 50 |
| Default, per-seed decode under load | 4 | 85.35 | 37.68 | 14.78 | 15,419 | 47 |
| Default, per-seed decode | 4 | 71.40 | 22.91 | 14.80 | 15,312 | 46 |

The default schedule reserved room for the VAE and streamed three or four DiT blocks through one shared slot. The four PNGs matched the deferred run in both tests. On the busier host, text encoding and DiT loading took 17.53 s combined, compared with 5.27 s when the load subsided. Denoising stayed close to 14.8 s per image. The `--fast` repeat matched the original single-pass output. Its QKV stage took 2.95 s versus 2.17 s on the first refined run, so stage timings varied across invocations.

```sh
python3 tools/benchmark.py --size 5472x3072 --seed 2026 --profile \
  --prompt "$(cat tests/prompts/original.txt)" --keep outputs/native 1 4
```

### Fixed scenes

The comparison uses the same prompt as the official revised text. Both local modes use seed 2026 and auto attention. Times below cover denoising only. The baseline is the single-pass NVFP4 path before refinement. The last step now projects the quantization error with the same weight matrix, accumulating into the BF16 output. A 1.15 multiplier on that last update was selected visually for lower grain on skin and water. It changes the integration step, so `--fast` disables both adjustments. No extra full diffusion step or RGB filter is used.

| Scene | Size | Baseline (s) | Refined (s) |
|---|---|---:|---:|
| Canal, detailed | 3840×2176 | 5.58 | 6.16 |
| Portrait | 2176×3840 | 5.51 | 6.11 |
| Still life | 3840×2176 | 5.51 | 6.05 |
| Mountain lake | 3840×2176 | 5.55 | 6.11 |

On these samples the new mode reduced speckling on smooth surfaces and cleaned up edges on the canal steps. Fine rails, spokes and distant window grids are still less coherent than in the official sample. The API used independent noise, so the [comparison viewer](README.md#compare-image-quality) allows independent crops on the official side.

The 3840×2160 four-image run with the detailed prompt took 47.57 s under host load. Text encoding and DiT loading took 17.04 s combined. Mean denoising was 6.07 s. The repeat took 43.89 s with the first PNG ready at 24.10 s and mean denoising of 6.04 s. The older measurements below used different prompts and cache conditions. Pass `--fast` to reproduce their precision settings.

## Earlier four-image UHD benchmark

For four 3840×2160 text-to-image PNGs in one process, the first file was ready in **11.15 s** on average and all four took **29.20 s**. The CLI now defaults to four images. Specify the UHD size explicitly.

| Version | Wall (s) | First PNG (s) | Denoise, all four (s) | Decode, all four (s) | Peak VRAM (MiB) |
|---|---:|---:|---:|---:|---:|
| c0e4e44, run 1 | 31.757 | 29.648 | 21.23 | 2.41 | 14,108 |
| Two-layer readahead and per-seed decoding, run 1 | 29.155 | 11.227 | 21.28 | 2.37 | 14,993 |
| Two-layer readahead and per-seed decoding, run 2 | 29.246 | 11.065 | 21.50 | 2.40 | 15,105 |
| c0e4e44, run 2 | 31.252 | 29.187 | 21.54 | 2.43 | 14,012 |

The table follows execution order. Each row was a fresh CLI process on the RTX 5080 with the fox prompt below, seeds 42–45, auto attention, profiling enabled and 50/50 resident blocks. The harness sampled NVML and checked for the first flushed PNG completion message every 50 ms. File cache state was left intact. The four PNGs matched the baseline hashes on both runs.

Average time to the first PNG fell 62.1% and wall time fell 7.3%. Text encoding and loading fell from 3.64 to 2.79 s. Refiner and block loading together fell from 2.64 to 1.52 s. The early decoder borrows idle MLP storage and uses about 1 GiB more board memory than the previous schedule. When VRAM is tight the CLI defers decoding until the DiT releases its allocations. A separate run with the canal prompt and no `--count` produced four UHD images in 31.06 s.

The remaining four-image budget includes 21.39 s of denoising (7.21 s attention, 13.68 s in the four projection stages) and 2.38 s of decoding. Holding these stages fixed, eliminating all remaining overhead would leave 23.77 s. The profiler groups some low-rank corrections with their consumers.

A separate all-FP4 run took 20.29 s of denoising, about 1.1 s less than auto across four images. Wall time reached 31.21 s because text encoding and model loading took longer in this run. Auto remains the default.

To reproduce the earlier workload, use the fox command below with `--fast --attention auto`, a fresh output directory and count 4. The benchmark defaults to count 4 when no positional counts are supplied.

## Earlier eight-image UHD attention benchmark on SM120

With eight 3840×2160 images per CLI invocation, the default hybrid path took **54.10 s**. This reduced wall time by **14.7%** and attention time by **39.5%** relative to FP8 on the same build. The fastest mode was all FP4, saving a further 0.87 s across all eight images.

| `--attention` | NVFP4 / FP8 blocks | Wall (s) | s/image | Images/min | Mean denoise (s) | Mean attention (s) | Start / peak VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fp8` | 0 / 50 | 63.390 | 7.924 | 7.57 | 6.449 | 2.958 | 1691 / 13832 |
| `auto` | 40 / 10 | 54.095 | 6.762 | 8.87 | 5.322 | 1.791 | 1693 / 13839 |
| `fp4` | 50 / 0 | 53.225 | 6.653 | 9.02 | 5.089 | 1.510 | 1700 / 14497 |

The three rows were measured in that order in separate processes with the same binary, prompt below, seeds 42–49, default RNG, 8,239 rows, six PDD steps, and all 50 blocks resident. Each measurement includes loading and saving all eight distinct PNGs. The benchmark samples device-wide memory every 50 ms, including the desktop. Attention includes QKV preparation, quantization and the entire SDPA operation. Page cache state and clocks vary. These single-run measurements are most useful for comparing stage times.

At 4,096 tokens or more, auto uses FP8 for the first three and last seven blocks of each step. The middle forty use native FP4 for both QK and PV. At smaller sizes auto keeps FP8. This is a quality and performance choice based on the tested scenes. In the canal sample, all-FP4 generation gave more irregular window frames and bicycle geometry. A separate UHD run with one reference image and 11,780 tokens took 20.24 s inside the process, including 8.56 s denoising.

Nsight Compute on the production FP4 kernel at 8,243 rows measured 4.25 ms per call, 56.8% Tensor pipeline utilization, 6.9% DRAM throughput and 98.35% L2 hit rate. SASS contained `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X`. The kernel uses 128 registers/thread and the report showed zero spill requests. The profiler run was separate from the timed runs. CTest checks a partial final tile and nonuniform logits against an independent scalar implementation. Compute Sanitizer reported zero memory errors and zero shared-memory hazards on the tested cases.

To repeat the three measurements, use the reproduction command in the next section with `--attention fp8`, `--attention auto` or `--attention fp4` and choose a fresh output directory each time.

## Earlier UHD measurements with FP8 attention

On this RTX 5080, eight 3840×2160 text-to-image PNGs took **66.52 s** including startup, weight loading, all six PDD steps per seed, VAE decoding, PNG writes and exit. The model works at 3840×2176 throughout. UHD export drops eight pixel rows from each edge along the vertical axis.

| Build | PNG size | Wall (s) | Mean denoise (s) | Mean decode (s) | Resident blocks |
|---|---|---:|---:|---:|---:|
| 23dee26 | 3840×2176 | 72.62 | 7.222 | 0.811 | 46 |
| Fused QKV and SwiGLU correction, GPU VAE assembly | 3840×2160 | 67.09 | 6.756 | 0.631 | 43 |
| Added gated correction and fused normalization | 3840×2160 | 69.35 | 6.463 | 0.620 | 42 |
| 1607e09, reduced workspace | 3840×2160 | 66.52 | 6.465 | 0.629 | 44 |

These are single runs of the same prompt and seeds 42–49 with profiling enabled. The original CLI wrote the full canvas. The updated CLI generated the same number of tokens and wrote the UHD crop. The last run averaged 7.22 images/min. NVML reported 4,348 MiB used before startup and a peak of 15,383 MiB including the desktop. File cache and desktop load varied. In particular the last two builds had nearly identical denoising times, with most of their wall-time difference coming from loading weights.

Nsight Systems originally attributed 34% of GPU kernel time to FP8 SDPA and 30% to NVFP4 GEMMs. The optimized path folds the rank-32 expansions into QKV preparation, SwiGLU packing and gated residual updates. The measured attention stage now includes QKV correction and takes about 2.99 s/image. The VAE uses 60-tile groups, cuBLASLt bias epilogues and GPU overlap blending. The final run saved 6.06 s in denoising and 1.45 s in decoding across eight images.

The original FP8 timing can be revisited by keeping the explicit FP8 flag below. Configure the model path per README.

```sh
python3 tools/benchmark.py --size 3840x2160 --seed 42 --profile --attention fp8 --keep outputs/uhd-bench \
  --prompt "A wildlife photograph of a single red fox sitting in fresh snow, chest up portrait, centered, both ears in frame, looking directly into the lens. Bright amber eyes, fine white whiskers, orange winter coat with a white bib. Soft morning light catches the guard hairs along its ears. Dark evergreen forest softly blurred behind, fine falling snow, natural color, crisp focus on the eyes." 8
```

The default seed generator is unchanged. The optional `--rng philox` path was used to check two 3840×2176 prompts against Tela v0.5.20 for obvious errors in the image pipeline. It is independent of the timings above.

## Earlier 1920×1088 measurements

For 1920×1088 text-to-image, use **`--count 32` for sustained generation**. This was the smallest count reaching 90% of the highest measured throughput. It delivered 93.7% of the throughput at 64 images and completed 49.5 seconds sooner. For a single preview pass `--count 1`. This earlier build decoded all images after denoising.

## End-to-end sweep

RTX 5080 16 GB, Intel Core i7-14700K, WSL2, Ubuntu 24.04, CUDA Toolkit 13.3, cuDNN 9.29. One fresh process per row, counts in ascending order, the same sailboat prompt, seed 123 and consecutive seeds, six PDD steps, no references. Each process starts with no model allocations or conditioning cache. Linux page cache was left intact. Wall time includes process startup, loading weights, encoding text, sampling, decoding, writing all PNGs and process exit. Time per image is the amortized wall time. Denoising excludes initial loading and includes per-step transfers. NVML v2 sampled device-wide VRAM every 50 ms including the desktop. The benchmark checked dimensions and distinct file hashes for all 127 images.

| Count | Wall (s) | s/image | Images/min | Denoise (ms/image) | Start / peak VRAM (MiB) | Resident blocks |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 9.760 | 9.760 | 6.15 | 1408.2 | 3991 / 15268 | 48 |
| 2 | 10.314 | 5.157 | 11.63 | 1372.6 | 3961 / 15378 | 50 |
| 4 | 14.204 | 3.551 | 16.90 | 1371.1 | 3873 / 15384 | 47 |
| 8 | 19.631 | 2.454 | 24.45 | 1383.6 | 4293 / 15493 | 48 |
| 16 | 33.921 | 2.120 | 28.30 | 1438.3 | 4210 / 15453 | 48 |
| 32 | 56.584 | 1.768 | 33.93 | 1319.1 | 3964 / 15384 | 50 |
| 64 | 106.059 | 1.657 | 36.21 | 1324.4 | 3684 / 15495 | 50 |

Run `python3 tools/benchmark.py 1 2 4 8 16 32 64` with the model directory configured as in [README](README.md). Provide specific counts as positional arguments. Use repeated `--ref` flags and `--prompt` to measure a different workload. The harness uses the standard library and NVML, creates a temporary output directory per process and deletes it after verification. The script reports a single observation per count. Disk cache, GPU clocks and concurrent desktop usage affect results.

## Optimization experiments

- Four seeds with the initial synchronous loader and a newly loaded decoder per image took 17.60 s. The pinned upload ring, decoder reuse and asynchronous PNG writer took 15.10 s. Layer readahead brought a subsequent run to 14.73 s. These wall times include variation in filesystem cache state.
- In a forced 46/50 residency test, the nonblocking transfer stream and four evenly spaced host blocks produced the same four PNG hashes as the resident path. A single GPU slot receives these packed blocks in turn. The stall recorded immediately before consuming them was under 0.1 ms per image. Transfer traffic still competes for memory bandwidth.
- At 2,069 rows, CUDA events measured about 425 ms/image in the BF16 attention stage after warmup. Fusing QK RMSNorm, RoPE and conversion for FP8 SDPA reduced it to about 247 ms. This changes floating point results. The final decoder also includes QK RMSNorm for its interleaved heads.
- A prototype grouped the four large GEMMs across seeds and kept attention independent per image. Four images took 5.50 s of denoising at batch 1, 5.47 s at batch 2, and 5.42 s at batch 4. The corresponding end-to-end times were 13.41, 14.48 and 14.39 s. Larger batches reduced the number of resident blocks. The shipped implementation shares weights and conditioning across the entire invocation and uses batch 1.
- Fusing SwiGLU with NVFP4 packing reduced the combined SwiGLU and second MLP projection from about 276 to 235 ms per warm image. The kernel also writes the BF16 input for the rank-32 correction.
- A separate final-build test used a fox JPEG and a lake PNG at 1920×1088 with two consecutive seeds. The model processed 9,266 rows with 44 resident blocks. The process finished in 28.49 s, including 5.59 s for Qwen, 0.60 s for the reference VAE, and 8.59 and 8.38 s of denoising. Attention took 3.75 and 3.68 s respectively. Reference images add both vision and VAE tokens. The sweep above applies to text-only generation.

Model loading dominates single-image wall time. For repeated images the four projection stages, including NVFP4 quantization and low-rank correction, together take roughly 0.98 s of a 1.32 s denoising pass. Additional throughput work should measure these stages and the attention cost separately.
