# RTX 5080 measurements

For 1920×1088 text-to-image, use **`--count 32` for sustained generation**. This was the smallest count reaching 90% of the highest measured throughput. It delivered 93.7% of the throughput at 64 images and completed 49.5 seconds sooner. For a quick preview use the default count of one. Images are decoded after the denoising phase of the whole invocation.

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

Run `python3 tools/benchmark.py` with the model directory configured as in [README](README.md). Provide specific counts as positional arguments. Use repeated `--ref` flags and `--prompt` to measure a different workload. The harness uses the standard library and NVML, creates a temporary output directory per process and deletes it after verification. The script reports a single observation per count. Disk cache, GPU clocks and concurrent desktop usage affect results.

## Optimization experiments

- Four seeds with the initial synchronous loader and a newly loaded decoder per image took 17.60 s. The pinned upload ring, decoder reuse and asynchronous PNG writer took 15.10 s. Layer readahead brought a subsequent run to 14.73 s. These wall times include variation in filesystem cache state.
- In a forced 46/50 residency test, the nonblocking transfer stream and four evenly spaced host blocks produced the same four PNG hashes as the resident path. A single GPU slot receives these packed blocks in turn. The stall recorded immediately before consuming them was under 0.1 ms per image. Transfer traffic still competes for memory bandwidth.
- At 2,069 rows, CUDA events measured about 425 ms/image in the BF16 attention stage after warmup. Fusing QK RMSNorm, RoPE and conversion for FP8 SDPA reduced it to about 247 ms. This changes floating point results. The final decoder also includes QK RMSNorm for its interleaved heads.
- A prototype grouped the four large GEMMs across seeds and kept attention independent per image. Four images took 5.50 s of denoising at batch 1, 5.47 s at batch 2, and 5.42 s at batch 4. The corresponding end-to-end times were 13.41, 14.48 and 14.39 s. Larger batches reduced the number of resident blocks. The shipped implementation shares weights and conditioning across the entire invocation and uses batch 1.
- Fusing SwiGLU with NVFP4 packing reduced the combined SwiGLU and second MLP projection from about 276 to 235 ms per warm image. The kernel also writes the BF16 input for the rank-32 correction.
- A separate final-build test used a fox JPEG and a lake PNG at 1920×1088 with two consecutive seeds. The model processed 9,266 rows with 44 resident blocks. The process finished in 28.49 s, including 5.59 s for Qwen, 0.60 s for the reference VAE, and 8.59 and 8.38 s of denoising. Attention took 3.75 and 3.68 s respectively. Reference images add both vision and VAE tokens. The sweep above applies to text-only generation.

Model loading dominates single-image wall time. For repeated images the four projection stages, including NVFP4 quantization and low-rank correction, together take roughly 0.98 s of a 1.32 s denoising pass. Additional throughput work should measure these stages and the attention cost separately.
