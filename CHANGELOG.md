# Changes

## 1.1.1

- Record runtime provenance hashes from the canonical LF Git files so they match Registry archives on all platforms. No inference changes.

## 1.1.0

- Add native-resolution ×1 restoration from Kandinsky Lab's new BF16 release; ×2 and ×4 remain available.
- Add the new all-in-one BF16 checkpoint and ×1 workflow without breaking existing files or workflows.
- Add optional official GGUF Q8_0, INT8 ConvRot and W4A8 ConvRot transformers, and opt-in Inductor compilation.
- Bundle a pinned, MIT-licensed runtime; use normal package dependencies instead of Git URL requirements.

## 1.0.0

- Initial ×2 / ×4 release with a lossless single checkpoint and official Diffusers folder support.
