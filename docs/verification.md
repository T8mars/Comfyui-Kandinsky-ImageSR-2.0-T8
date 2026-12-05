# Verification

## 1.1.0 — native-resolution restoration

The published [BF16 single file](https://huggingface.co/t8star/Kandinsky-ImageSR-2.0-Comfy) uses official model revision [44f9514](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0/tree/44f95143faaac940723baba66e82ad01e8f0cba7) and runtime [908daa1](https://github.com/kandinskylab/kandinsky-image-sr/tree/908daa1a26cf942b1ecb06a0b02cab5776e39bb6). Both original weight files matched their published SHA-256 checksums before packing; the packed tensor payloads were re-read and verified.

**Single-file size:** 8,097,611,550 bytes. **SHA-256:** `c3e6cae95990e2bbf40263135f2f82ddcd8e5ea65107c1b17ea35a8d2af26cb9`.

**Test setup:** Windows, RTX 4060 Ti 16 GB, ComfyUI 0.46.0, PyTorch 2.11.0+cu128, Diffusers 0.41.0. A 337×303 crop of the scikit-image astronaut sample (NASA) was processed at creativity 4, and a larger 1043×347 input exercised overlapping ×1 tiles at creativity 0 and 8.

| Test | Result |
| --- | --- |
| ×1 native-size output | 337×303, different pixels from the input; default strength 0.05 |
| ×2 / ×4 outputs | 674×606 and 1348×1212 |
| Independent pinned upstream vs. T8 packed path | Float32 tensors exactly equal at all three scales, including both multi-tile ×1 tests |
| Official-format directory vs. T8 single file in ComfyUI | RGB PNG pixels exactly equal at ×1, ×2 and ×4 |
| Original 10.42 GB v1.0.0 model | ×2/×4 RGB pixels exactly equal to previously recorded v1.0.0 outputs |

[Reproduction commands](usage.md#verification).

The official Q8_0, INT8 ConvRot and W4A8 ConvRot files matched the upstream SHA-256 values and all three scales saved valid RGB PNGs in an isolated ComfyUI server with `low_vram`. The official Kandinsky Lab extension and the T8star node also registered together in the Q8 test.

## Quantized formats

337×303 input, creativity 4, eager `full_gpu`, two warm runs per scale. Times exclude the first load and PNG export but include the node's per-request device movement. Each quantized run is compared with the BF16 baseline from the same session; absolute timings varied between sessions. VRAM is peak PyTorch allocated memory (not total board use). PSNR is relative to float RGB BF16 for this image, not a general quality score. The eager BF16 allocated peak was 10.95 GiB at ×1 and 10.98 GiB at ×4.

| Transformer | Scale | Warm median | Matched BF16 | Allocated peak | PSNR vs. BF16 |
| --- | --- | ---: | ---: | ---: | ---: |
| GGUF Q8_0 | ×1 | 4.99 s | 7.53 s | 7.52 GiB | 55.26 dB |
| GGUF Q8_0 | ×4 | 13.86 s | 14.32 s | 7.55 GiB | 50.56 dB |
| INT8 ConvRot | ×1 | 6.56 s | 9.46 s | 7.39 GiB | 53.67 dB |
| INT8 ConvRot | ×4 | 19.05 s | 18.03 s | 7.41 GiB | 47.45 dB |
| W4A8 ConvRot | ×1 | 4.84 s | 8.94 s | 5.69 GiB | 44.18 dB |
| W4A8 ConvRot | ×4 | 13.53 s | 16.04 s | 5.71 GiB | 38.82 dB |

GGUF Q8_0 is the first format to try if the BF16 model does not fit. INT8 did not speed up ×4 on this system despite using less VRAM. W4A8 used the least VRAM, but differed the most from BF16 on this image.

## Optional compilation

BF16 with `dit_and_vae_decoder`, same input and settings, compared with a separate eager run. The first compiled ×1 request, including loading and compilation, took 129.02 s; ×4 used the warmed compiler cache. Compiled results are **not** pixel-identical to eager. Compilation stays off by default.

| Scale | Eager warm median | Compiled warm median | Compiled allocated peak | RGB PNG MAE (0–255) |
| --- | ---: | ---: | ---: | ---: |
| ×1 | 7.53 s | 7.82 s | 9.08 GiB | 0.275 |
| ×4 | 14.32 s | 13.02 s | 9.10 GiB | 0.374 |

The Windows tests used Triton for Windows 3.6.0.post26 and the MSVC v143 toolchain from Visual Studio 2022. The MSVC 2019 toolchain failed to build the W4A8 Triton launcher in the standalone benchmark; switching to the 2022 toolchain resolved that failure.
