# Kandinsky ImageSR 2.0 · ComfyUI (T8star)

**English** · [简体中文](README.zh-CN.md)

Restore images at their original resolution (**×1**) or upscale them (**×2 / ×4**) with [Kandinsky Lab's pipeline](https://github.com/kandinskylab/kandinsky-image-sr). The new lossless BF16 checkpoint contains the DiT, FLUX VAE and configuration. The original ×2/×4 checkpoint and workflows remain supported.

## New in v1.2.0

- Optional TorchAO FP8, FlashAttention 2, VAE encoder compilation, and VAE autotuning.
- Offline standalone CPU inference with the same BF16 single file. CPU inference is a CLI feature, not a ComfyUI CPU node.
- Experimental dual-GPU tiling; not yet verified on a physical two-GPU system. FlashAttention 3 is not included.

## Install and run

1. Install `kandinsky-imagesr-2-t8` (publisher `t8star`) from [Comfy Registry](https://registry.comfy.org/nodes/kandinsky-imagesr-2-t8) once the version is active in Manager. For manual installation, clone into `ComfyUI/custom_nodes/` and run `python -m pip install -r requirements.txt` using ComfyUI's Python. The pinned upstream runtime ships with this node; there is no Git URL in the dependency manifest.
2. Download the [BF16 ×1/×2/×4 single file](https://huggingface.co/t8star/Kandinsky-ImageSR-2.0-Comfy/resolve/main/Kandinsky-ImageSR-2.0-BF16-x1x2x4-single.safetensors) into `ComfyUI/models/diffusion_models/`.
3. Restart ComfyUI, open the [×1 restoration workflow](example_workflows/Kandinsky-ImageSR-2.0-restore-x1.json), and choose an image. Use **Kandinsky ImageSR 2.0 Upscale**, not the generic Load Checkpoint node.

The default creativity level is 4; at ×1 this is `t=0.05` on the new model. Requires Python ≥ 3.10, CUDA PyTorch ≥ 2.6 and native NVIDIA BF16. [Usage, model folders, acceleration and CPU CLI](docs/usage.md) · [Verification](docs/verification.md).

## Licenses

Independent [MIT](LICENSE) adaptation. [Bundled runtime and provenance](_upstream/SOURCE.json) · [Model card and component licenses](https://huggingface.co/t8star/Kandinsky-ImageSR-2.0-Comfy).

## T8star links

[Bilibili](https://space.bilibili.com/385085361) · [YouTube](https://www.youtube.com/@T8star-Aix/) · [API (referral)](https://www.zzai.app/sign-up?aff=5f4w) · [Free Gallery](https://www.openzhenzhen.com) · [Online AI Apps (invite)](https://www.runninghub.ai/zh-cn/user-center/1907375370302308353/userPost?inviteCode=rh-v1121) · [ComfyUI Bundle](https://pan.quark.cn/s/264edb7e36bd) · [Hugging Face](https://huggingface.co/t8star)
