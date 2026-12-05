# Changes

## 1.2.0

- Support the official TorchAO FP8 transformer directory format, including low-VRAM execution.
- Add opt-in FlashAttention 2, VAE encoder compilation, and autotuning of both VAE stages. Keep native SDPA and compilation off by default.
- Add offline standalone CPU inference for the existing BF16 models, with an opt-in compatibility mode for CPUs without fast BF16 kernels.
- Add experimental dual-CUDA tile scheduling. This path has unit coverage but has not been validated on two physical GPUs.
- Keep the existing BF16 model downloads and workflows compatible. FlashAttention 3 is not included.

## 1.1.1

- Record runtime provenance hashes from the canonical LF Git files so they match Registry archives on all platforms. No inference changes.

## 1.1.0

- Add native-resolution ×1 restoration from Kandinsky Lab's new BF16 release; ×2 and ×4 remain available.
- Add the new all-in-one BF16 checkpoint and ×1 workflow without breaking existing files or workflows.
- Add optional official GGUF Q8_0, INT8 ConvRot and W4A8 ConvRot transformers, and opt-in Inductor compilation.
- Bundle a pinned, MIT-licensed runtime; use normal package dependencies instead of Git URL requirements.

## 1.0.0

- Initial ×2 / ×4 release with a lossless single checkpoint and official Diffusers folder support.
