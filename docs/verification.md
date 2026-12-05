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

## First measured format comparison

337×303 input, creativity 4, eager `full_gpu`, two warm runs per scale. Times include the node's per-request device movement, not first load or PNG export. VRAM is peak PyTorch allocated memory. PSNR is relative to float RGB BF16 output for this one input, not a general quality score.

| Format | Scale | Warm median | Allocated peak | PSNR |
| --- | --- | --- | --- | --- |
| BF16 | ×1 | 7.53 s | 10.95 GiB | Reference |
| BF16 | ×4 | 14.32 s | 10.98 GiB | Reference |
| GGUF Q8_0 | ×1 | 4.99 s | 7.52 GiB | 55.26 dB |
| GGUF Q8_0 | ×4 | 13.86 s | 7.55 GiB | 50.56 dB |
