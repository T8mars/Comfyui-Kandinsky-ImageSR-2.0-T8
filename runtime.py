"""Lightweight adapter around the unmodified official Diffusers pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from threading import Lock

import torch

from .packed import load_packed_checkpoint

MODEL_NAME = "Kandinsky-ImageSR-2.0"
MEMORY_MODES = ("low_vram", "full_gpu")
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


def validate_bundle(folder):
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


def load_official_pipeline(folder):
    try:
        from kandinsky_image_sr import KandinskyImageSRPipeline
    except ImportError as exc:
        raise RuntimeError(
            "Kandinsky ImageSR 2.0 dependencies are missing or incompatible. "
            "Install this node's requirements.txt with ComfyUI's Python (see README)."
        ) from exc
    if folder.is_file():
        return load_packed_checkpoint(folder, KandinskyImageSRPipeline)
    pipe = KandinskyImageSRPipeline.from_pretrained(
        str(folder), dtype=torch.bfloat16, local_files_only=True, use_safetensors=True
    )
    pipe.transformer.eval()
    pipe.vae.eval()
    return pipe


class PipelineRuntime:
    """One cached pipeline, on CPU between requests. Serialize device movement and inference."""

    def __init__(self):
        self._lock = Lock()
        self._key = None
        self._pipe = None

    def upscale(self, folder, image, *, device, factor, creativity, memory_mode, before_image, after_image):
        key = (folder, device, memory_mode)
        with self._lock:
            if self._key != key:
                self._pipe = self._key = None
                if not folder.is_file():
                    validate_bundle(folder)
                pipe = load_official_pipeline(folder)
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
