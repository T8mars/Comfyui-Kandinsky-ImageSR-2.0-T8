"""Lightweight adapter around the unmodified official Diffusers pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from threading import Lock
from importlib.util import find_spec

import torch

from .packed import load_packed_checkpoint, load_quant_transformer, make_pipeline, read_pipeline_config

MODEL_NAME = "Kandinsky-ImageSR-2.0"
MEMORY_MODES = ("low_vram", "full_gpu")
COMPILE_MODES = ("off", "vae_decoder", "dit_and_vae_decoder")
INDEX = "diffusion_pytorch_model.safetensors.index.json"
WEIGHTS = "diffusion_pytorch_model.safetensors"
COMPONENTS = {
    "transformer": ["kandinsky_image_sr", "KandinskyImageSRBakedTransformer3DModel"],
    "vae": ["diffusers", "AutoencoderKL"],
}


def _has_weights(path):
    return path.is_file() and path.stat().st_size > 0


def bundle_marker(folder):
    return json.loads((folder / "model_index.json").read_text(encoding="utf-8"))


def validate_bundle(folder, *, require_transformer=True):
    """Check metadata and shards before handing the local package to Diffusers."""
    try:
        metadata = bundle_marker(folder)
        if not isinstance(metadata, dict) or metadata.get("_class_name") != "KandinskyImageSRPipeline":
            raise ValueError("model_index.json is not a KandinskyImageSRPipeline index")
        for name, expected in COMPONENTS.items():
            if metadata.get(name) != expected:
                raise ValueError(f"model_index.json does not declare the official {name} class")
            component = folder / name
            if not _has_weights(component / "config.json"):
                raise ValueError(f"missing {name}/config.json")
            if name == "transformer" and not require_transformer:
                continue
            shard_index = component / INDEX
            if shard_index.is_file():
                shard_config = json.loads(shard_index.read_text(encoding="utf-8"))
                weight_map = shard_config.get("weight_map") if isinstance(shard_config, dict) else None
                if not isinstance(weight_map, dict) or not weight_map:
                    raise ValueError(f"invalid weight_map in {name}/{INDEX}")
                if not all(isinstance(shard, str) for shard in weight_map.values()):
                    raise ValueError(f"invalid shard filename in {name}/{INDEX}")
                for shard in set(weight_map.values()):
                    if (
                        Path(shard).name != shard
                        or ":" in shard
                        or "\\" in shard
                        or not shard.endswith(".safetensors")
                        or not _has_weights(component / shard)
                    ):
                        raise ValueError(f"missing or invalid {name} shard: {shard!r}")
            elif not _has_weights(component / WEIGHTS):
                raise ValueError(f"missing {name}/{WEIGHTS}")
    except (OSError, ValueError) as exc:
        raise ValueError(f"Incomplete or incompatible official ImageSR 2.0 bundle at {folder}: {exc}") from exc


def load_official_pipeline(folder, *, transformer_weights=None, execution_device=None):
    try:
        from diffusers import AutoencoderKL
        from ._upstream import KandinskyImageSRPipeline, KandinskyImageSRBakedTransformer3DModel
    except ImportError as exc:
        raise RuntimeError(
            "ImageSR 2.0 dependencies are missing or incompatible. "
            "Install the node's requirements.txt with ComfyUI's Python and restart."
        ) from exc
    if folder.is_file():
        return load_packed_checkpoint(
            folder, KandinskyImageSRPipeline, transformer_weights=transformer_weights,
            execution_device=execution_device,
        )
    validate_bundle(folder, require_transformer=transformer_weights is None)
    config = bundle_marker(folder)
    settings = dict(dtype=torch.bfloat16, local_files_only=True, use_safetensors=True)
    # Load trusted local classes explicitly: model_index.json's global package name is not
    # imported, so installing the official extension alongside ours cannot select its runtime.
    if transformer_weights is None:
        transformer = KandinskyImageSRBakedTransformer3DModel.from_pretrained(str(folder / "transformer"), **settings)
    else:
        transformer_config = json.loads((folder / "transformer" / "config.json").read_text(encoding="utf-8"))
        transformer = load_quant_transformer(transformer_config, transformer_weights, execution_device)
    vae = AutoencoderKL.from_pretrained(str(folder / "vae"), **settings)
    return make_pipeline(config, transformer.requires_grad_(False).eval(), vae.requires_grad_(False).eval(), KandinskyImageSRPipeline)


def model_factors(folder):
    config = read_pipeline_config(folder) if folder.is_file() else bundle_marker(folder)
    return tuple(config.get("upscale_factors", (2, 4)))


def _validate_factor(factor, factors):
    if factor not in factors:
        available = ", ".join(f"x{x}" for x in factors)
        raise ValueError(f"This model only supports {available}. For x1 choose the newer x1/x2/x4 checkpoint.")


def _setup_compile(pipe, mode, memory_mode):
    if mode == "off":
        return
    if mode == "dit_and_vae_decoder" and memory_mode != "full_gpu":
        raise ValueError("DiT compilation needs full_gpu; use vae_decoder or off with group offload.")
    if find_spec("triton") is None:
        raise RuntimeError("Compilation needs a working Triton/Inductor installation; select off to use eager inference.")
    pipe.compile_vae_decoder()
    if mode == "dit_and_vae_decoder":
        pipe.compile_transformer_blocks()


class PipelineRuntime:
    """One cached pipeline, on CPU between requests. Serialize device movement and inference."""

    def __init__(self):
        self._lock = Lock()
        self._key = None
        self._pipe = None

    def upscale(self, folder, image, *, device, factor, creativity, memory_mode, before_image, after_image,
                transformer_weights=None, compile_mode="off"):
        key = (folder, device, memory_mode, transformer_weights, compile_mode)
        with self._lock:
            if self._key != key:
                self._pipe = self._key = None
                _validate_factor(factor, model_factors(folder))
                pipe = load_official_pipeline(folder, transformer_weights=transformer_weights, execution_device=device)
                _setup_compile(pipe, compile_mode, memory_mode)
                if memory_mode == "low_vram":
                    # Keep VAE encode/decode on the execution device for the whole request.
                    # Only offload DiT blocks; the official call order is VAE -> DiT -> VAE.
                    pipe.transformer.enable_group_offload(
                        onload_device=device,
                        offload_type="block_level",
                        num_blocks_per_group=1,
                        use_stream=False,
                    )
                self._pipe, self._key = pipe, key

            pipe = self._pipe
            _validate_factor(factor, pipe.upscale_factors)
            active = pipe.vae if memory_mode == "low_vram" else pipe
            try:
                active.to(device)
                return upscale_batch(pipe, image, factor, creativity, before_image, after_image)
            except BaseException:
                # An interrupted/OOM forward can leave group-offload hooks mid-call.
                self._pipe = self._key = None
                raise
            finally:
                active.to("cpu")


@torch.inference_mode()
def upscale_batch(pipe, image, factor, creativity, before_image, after_image):
    batch, height, width, _ = image.shape
    out_h, out_w = height * factor, width * factor
    output = torch.empty((batch, out_h, out_w, 3), dtype=torch.float32, device="cpu")
    for i in range(batch):
        before_image()
        source = image[i : i + 1].permute(0, 3, 1, 2).to(device="cpu", dtype=torch.float32).contiguous()
        result = pipe(source, upscale_factor=factor, creativity=creativity, tile_batch_size=1, output_type="pt")
        pixels = result.images
        if not isinstance(pixels, torch.Tensor) or pixels.shape != (1, 3, out_h, out_w):
            raise RuntimeError(f"Official pipeline returned an unexpected image shape: {getattr(pixels, 'shape', None)}")
        output[i : i + 1].copy_(pixels.permute(0, 2, 3, 1))
        after_image()
    return output
