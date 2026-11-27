# Full-model verification

The complete release was downloaded from [Kandinsky Lab](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0/tree/7d5b5ed7def0b45b98f398c0b295a6b1658863db). All four source weight files matched their Hugging Face LFS SHA-256 digests. The packed file was then reopened, its 1,001 tensors checked, and the tensor byte ranges compared with the originals.

**Environment:** Windows, RTX 4060 Ti 16 GB, ComfyUI 0.46.0, PyTorch 2.11.0+cu128, Diffusers 0.41.0. Both formats ran in an isolated ComfyUI server with BF16, `low_vram`, and `creativity=4`. The input was a 337×303 RGB crop of the bundled scikit-image astronaut sample (NASA).

| Factor | RGB output | Packed vs. official sharded release |
| --- | --- | --- |
| ×2 | 674×606 | Pixel-identical |
| ×4 | 1348×1212 | Pixel-identical; overlapping tiles exercised |

**Packed checkpoint SHA-256:** `5b60ea4bbecfcec3e589aa9d41303105bfa2b3e2d840d04b0983ef5b9750ce0f`.

These results verify the tested input and settings, not peak VRAM or performance on arbitrary resolutions. To reproduce with your own image, see the [test commands](usage.md#verification).
