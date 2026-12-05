"""ComfyUI graph interface. No Diffusers imports or model reads on module import."""

from pathlib import Path

import torch

from .packed import LEGACY_PACKED_NAME, PACKED_NAME, is_fp8_directory, is_packed_checkpoint
from .runtime import ATTENTION_MODES, COMPILE_MODES, MEMORY_MODES, MODEL_NAME, PipelineRuntime, bundle_marker

RUNTIME = PipelineRuntime()
NO_OVERRIDE = "none"
QUANT_DIR = "Kandinsky-ImageSR-2.0-quantized"


def model_roots():
    import folder_paths

    return [Path(p) for p in folder_paths.get_folder_paths("diffusion_models")]


def model_names():
    names = {MODEL_NAME}  # Retain the official choice even before the bundle is downloaded.
    for root in model_roots():
        if not root.is_dir():
            continue
        for folder in root.iterdir():
            if not folder.is_dir():
                if is_packed_checkpoint(folder):
                    names.add(folder.name)
                continue
            try:
                metadata = bundle_marker(folder)
            except (OSError, ValueError):
                continue
            if isinstance(metadata, dict) and metadata.get("_class_name") == "KandinskyImageSRPipeline":
                names.add(folder.name)
    priority = [name for name in (PACKED_NAME, LEGACY_PACKED_NAME, MODEL_NAME) if name in names]
    return [*priority, *sorted(names - set(priority))]


def resolve_bundle(name):
    if not isinstance(name, str) or not name or name in {".", ".."} or any(c in name for c in "/\\:"):
        raise ValueError("Select an ImageSR bundle folder or single-file checkpoint from the model list.")
    roots = model_roots()
    folders = [root / name for root in roots]
    for folder in folders:
        if (folder / "model_index.json").is_file():
            return folder.resolve()
        if is_packed_checkpoint(folder):
            return folder.resolve()
    for folder in folders:
        if folder.is_dir():
            return folder.resolve()  # Report the missing metadata at the selected location.
    raise FileNotFoundError(
        f"ImageSR 2.0 model '{name}' was not found in ComfyUI's diffusion_models folders: "
        f"{', '.join(map(str, roots))}. See README for the official download command."
    )


def quant_model_paths():
    models = {}
    for root in model_roots():
        subdir = root / QUANT_DIR
        if not subdir.is_dir():
            continue
        for file in subdir.iterdir():
            if (file.is_file() and file.suffix.lower() in (".gguf", ".safetensors")) or is_fp8_directory(file):
                models.setdefault(file.name, file.resolve())
    return models


def secondary_devices():
    if torch.version.hip is not None:
        return [NO_OVERRIDE]
    return [NO_OVERRIDE, *(f"cuda:{index}" for index in range(torch.cuda.device_count()))]


class KandinskyImageSR2Upscale:
    CATEGORY = "image/upscaling"
    DESCRIPTION = "Enhance at native resolution or upscale with the official Kandinsky ImageSR 2.0 pipeline."
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "upscale"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "model": (model_names(), {"tooltip": "An original Diffusers bundle or ImageSR single-file checkpoint under diffusion_models."}),
                "upscale_factor": (["x4", "x2", "x1"], {"default": "x4"}),
                "creativity": ("INT", {"default": 4, "min": 0, "max": 8, "tooltip": "Official calibration; 4 is the model default."}),
                "memory_mode": (list(MEMORY_MODES), {"default": "low_vram", "tooltip": "Low VRAM streams DiT blocks from RAM. Full GPU keeps both models on GPU during this node's execution."}),
            },
            "optional": {
                "transformer_weights": ([NO_OVERRIDE, *sorted(quant_model_paths())], {"default": NO_OVERRIDE, "tooltip": "Official GGUF/INT8/W4A8 files or a TorchAO FP8 folder in diffusion_models/Kandinsky-ImageSR-2.0-quantized. Uses the matching base config and VAE."}),
                "compile_mode": (list(COMPILE_MODES), {"default": "off", "tooltip": "Optional Inductor compilation. VAE autotune compiles both VAE stages. DiT compilation needs full_gpu."}),
                "attention": (list(ATTENTION_MODES), {"default": "native", "tooltip": "native is PyTorch SDPA. flash explicitly selects FlashAttention-2."}),
                "secondary_device": (secondary_devices(), {"default": NO_OVERRIDE, "tooltip": "Run tiles on a second CUDA GPU. Requires full_gpu and enough VRAM for one full replica on each GPU."}),
            },
        }

    def upscale(self, image, model, upscale_factor, creativity, memory_mode, transformer_weights=NO_OVERRIDE,
                compile_mode="off", attention="native", secondary_device=NO_OVERRIDE):
        import comfy.model_management as mm
        from comfy.utils import ProgressBar

        if not isinstance(image, torch.Tensor) or image.ndim != 4 or image.shape[-1] != 3 or min(image.shape) < 1:
            raise ValueError("Expected a non-empty ComfyUI IMAGE batch [B,H,W,3].")
        if not image.is_floating_point():
            raise ValueError("ComfyUI IMAGE must contain RGB floating-point pixels in [0, 1].")
        if upscale_factor not in ("x1", "x2", "x4") or memory_mode not in MEMORY_MODES or compile_mode not in COMPILE_MODES:
            raise ValueError("Invalid ImageSR upscale factor or memory mode.")
        if type(creativity) is not int or not 0 <= creativity <= 8:
            raise ValueError("ImageSR creativity must be an integer from 0 to 8.")

        folder = resolve_bundle(model)
        quant = None if transformer_weights == NO_OVERRIDE else quant_model_paths().get(transformer_weights)
        if transformer_weights != NO_OVERRIDE and quant is None:
            raise FileNotFoundError(f"Put the official quantized transformer in diffusion_models/{QUANT_DIR}.")
        device = torch.device(mm.get_torch_device())
        if device.type != "cuda" or torch.version.hip is not None:
            raise RuntimeError("Kandinsky ImageSR 2.0 currently requires NVIDIA CUDA with native BF16 support.")
        progress = ProgressBar(image.shape[0])
        try:
            result = RUNTIME.upscale(
                folder, image, device=device, factor=int(upscale_factor[1:]), creativity=creativity,
                memory_mode=memory_mode, before_image=mm.throw_exception_if_processing_interrupted,
                after_image=lambda: progress.update(1), transformer_weights=quant, compile_mode=compile_mode,
                attention=attention, secondary_device=None if secondary_device == NO_OVERRIDE else secondary_device,
            )
        except torch.cuda.OutOfMemoryError as exc:
            raise RuntimeError(
                "ImageSR 2.0 ran out of CUDA memory. Turn off the second GPU and use low_vram, "
                "free other GPU allocations, or try a smaller image (the stitching canvas grows with output size)."
            ) from exc
        return (result,)
