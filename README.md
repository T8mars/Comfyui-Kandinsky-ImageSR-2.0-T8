# Kandinsky ImageSR 2.0 · ComfyUI (T8star)

**English** · [简体中文](README.zh-CN.md)

A ComfyUI node for **×2 and ×4 image super-resolution** using the [official Kandinsky ImageSR 2.0 pipeline](https://github.com/kandinskylab/kandinsky-image-sr). One lossless checkpoint contains the original DiT, FLUX VAE, and inference configuration. No separate VAE or text encoder is needed.

## Install and run

1. In **ComfyUI Manager**, search for `kandinsky-imagesr-2-t8` (publisher `t8star`), install, and restart. To install manually, clone into `ComfyUI/custom_nodes/` and run `python -m pip install -r requirements.txt` from the node directory using ComfyUI's Python. Git is needed for the pinned upstream dependency.
2. Download [Kandinsky-ImageSR-2.0-single.safetensors (10.42 GB)](https://huggingface.co/t8star/Kandinsky-ImageSR-2.0-Comfy/resolve/main/Kandinsky-ImageSR-2.0-single.safetensors) into `ComfyUI/models/diffusion_models/`.
3. Open the [example workflow](example_workflows/Kandinsky-ImageSR-2.0-single.json), choose an input image, and run **Kandinsky ImageSR 2.0 Upscale**. Don't connect the file to the generic `Load Checkpoint` node.

Requires Python ≥ 3.10, CUDA PyTorch ≥ 2.6, and an NVIDIA GPU with native BF16. The default `low_vram` mode offloads DiT blocks. `creativity` ranges from 0–8 (default 4). For the original sharded model and advanced usage, see the [usage guide](docs/usage.md).

## Verification and licenses

Tested with full weights on an RTX 4060 Ti 16 GB: **×2 and ×4 outputs matched the official sharded release pixel for pixel**. [Verification](docs/verification.md) · [Hugging Face model card](https://huggingface.co/t8star/Kandinsky-ImageSR-2.0-Comfy).

This independent node is [MIT-licensed](LICENSE). Kandinsky Lab's DiT is MIT; the bundled FLUX.1-schnell VAE is Apache-2.0.

## T8star links

[Bilibili](https://space.bilibili.com/385085361) · [YouTube](https://www.youtube.com/@T8star-Aix/) · [API (referral)](https://www.zzai.app/sign-up?aff=5f4w) · [Free Gallery](https://www.openzhenzhen.com) · [Online AI Apps (invite)](https://www.runninghub.ai/zh-cn/user-center/1907375370302308353/userPost?inviteCode=rh-v1121) · [ComfyUI Bundle](https://pan.quark.cn/s/264edb7e36bd) · [Hugging Face](https://huggingface.co/t8star)
