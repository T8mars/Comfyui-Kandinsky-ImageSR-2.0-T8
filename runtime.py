"""Device and lifetime adapter around the official ImageSR Diffusers pipeline."""

from __future__ import annotations

from contextlib import ExitStack, nullcontext
from importlib.util import find_spec
import json
from pathlib import Path
from threading import Lock

import torch

from .packed import load_packed_checkpoint, load_quant_transformer, make_pipeline, read_pipeline_config

MODEL_NAME = "Kandinsky-ImageSR-2.0"
MEMORY_MODES = ("low_vram", "full_gpu")
# Keep the original widget choices first for existing graphs.
COMPILE_OPTIONS = {
    "off": (False, False, False, False),
    "vae_decoder": (False, True, False, False),
    "dit_and_vae_decoder": (False, True, False, True),
    "vae_encoder": (True, False, False, False),
    "vae_encoder_and_decoder": (True, True, False, False),
    "vae_autotune": (True, True, True, False),
    "dit_and_vae_encoder_and_decoder": (True, True, False, True),
    "dit_and_vae_autotune": (True, True, True, True),
}
COMPILE_MODES = tuple(COMPILE_OPTIONS)
ATTENTION_MODES = ("native", "auto", "flash")
CPU_MODE = "cpu"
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


def _cuda_device(device):
    count = torch.cuda.device_count()
    if torch.version.hip is not None or device.type != "cuda" or count == 0:
        raise RuntimeError("Select NVIDIA CUDA with native BF16 support, or use the standalone CLI with --device cpu.")
    index = torch.cuda.current_device() if device.index is None else device.index
    if not 0 <= index < count:
        raise ValueError(f"CUDA device {index} is not visible (found {count} CUDA device(s)).")
    device = torch.device("cuda", index)
    if torch.cuda.get_device_capability(device)[0] < 8:
        raise RuntimeError(f"{device} requires native BF16 support (NVIDIA Ampere or newer).")
    return device


def _validate_execution(device, secondary_device, memory_mode, compile_mode, attention, transformer_weights):
    device = torch.device(device)
    if compile_mode not in COMPILE_OPTIONS or attention not in ATTENTION_MODES:
        raise ValueError("Invalid ImageSR compilation or attention mode.")
    if device.type == "cpu":
        if (
            memory_mode != CPU_MODE or secondary_device is not None or
            compile_mode != "off" or attention not in ("native", "auto") or transformer_weights is not None
        ):
            raise ValueError("CPU inference uses an unquantized BF16 checkpoint, eager SDPA and no second device.")
        return device, None
    if memory_mode not in MEMORY_MODES:
        raise ValueError(f"Invalid GPU memory mode: {memory_mode}")
    if COMPILE_OPTIONS[compile_mode][3] and memory_mode != "full_gpu":
        raise ValueError("DiT compilation requires full_gpu; VAE-only compilation can use low_vram.")
    device = _cuda_device(device)
    if secondary_device is not None:
        secondary_device = _cuda_device(torch.device(secondary_device))
        if secondary_device == device:
            raise ValueError("The secondary GPU must differ from the primary GPU.")
        if memory_mode != "full_gpu":
            raise ValueError("Dual-GPU tiled inference requires full_gpu and one full model replica on each GPU.")
    for gpu in (device, secondary_device):
        if gpu is None:
            continue
        capability = torch.cuda.get_device_capability(gpu)
        if transformer_weights is not None and transformer_weights.is_dir() and capability < (8, 9):
            raise RuntimeError(f"TorchAO FP8 requires NVIDIA compute capability 8.9 or newer on {gpu}.")
    return device, secondary_device


def _setup_compile(pipe, mode):
    if mode == "off":
        return
    if find_spec("triton") is None:
        raise RuntimeError("Compilation needs a working Triton/Inductor installation; select off to use eager inference.")
    encoder, decoder, autotune, dit = COMPILE_OPTIONS[mode]
    if decoder:
        pipe.compile_vae_decoder(autotune=autotune)
    if encoder:
        pipe.compile_vae_encoder(autotune=autotune)
    if dit:
        pipe.compile_transformer_blocks()


def _setup_attention(pipe, attention, device):
    from diffusers.models.attention_dispatch import _AttentionBackendRegistry
    from ._upstream.attention import AttentionBackend, configure_attention

    flash2_available = find_spec("flash_attn") is not None
    if attention == "flash" and not flash2_available:
        raise RuntimeError("FlashAttention-2 requires a compatible flash-attn installation; select native for PyTorch SDPA.")
    if attention == "auto" and not flash2_available:
        attention = "native"

    # Diffusers' setter changes both the model processors and a process-global default.
    # Keep the former and restore the latter, so a FlashAttention request cannot switch
    # another installed node or a BF16/SDPA request on another device.
    previous, _ = _AttentionBackendRegistry.get_active_backend()
    try:
        with torch.cuda.device(device) if device.type == "cuda" else nullcontext():
            selected = configure_attention(pipe.transformer, AttentionBackend(attention), device)
    finally:
        _AttentionBackendRegistry.set_active_backend(previous)
    pipe._t8_attention_backend = selected.value


class PipelineRuntime:
    """One cached pipeline, on CPU between requests. Serialize device movement and inference."""

    def __init__(self):
        self._lock = Lock()
        self._key = None
        self._pipe = None
        self._replica = None

    @staticmethod
    def _prepare(folder, device, memory_mode, weights, compile_mode, attention):
        pipe = load_official_pipeline(folder, transformer_weights=weights, execution_device=device)
        _setup_attention(pipe, attention, device)
        _setup_compile(pipe, compile_mode)
        if memory_mode == "low_vram":
            # Keep only VAE on the execution device between DiT blocks.
            pipe.transformer.enable_group_offload(
                onload_device=device, offload_type="block_level", num_blocks_per_group=1, use_stream=False,
            )
        return pipe

    def upscale(self, folder, image, *, device, factor, creativity, memory_mode, before_image, after_image,
                transformer_weights=None, compile_mode="off", attention="native", secondary_device=None,
                one_step_t=None, cpu_compat=False):
        _validate_factor(factor, model_factors(folder))
        device, secondary_device = _validate_execution(
            device, secondary_device, memory_mode, compile_mode, attention, transformer_weights,
        )
        if cpu_compat and device.type != "cpu":
            raise ValueError("CPU compatibility mode is only available for CPU.")
        key = (folder, device, memory_mode, transformer_weights, compile_mode, attention, secondary_device)
        fp8 = transformer_weights is not None and transformer_weights.is_dir()
        # ComfyUI enters inference_mode for the node. TorchAO swaps its parameter
        # subclasses when Diffusers onloads/offloads blocks; that needs version counters.
        weight_context = torch.inference_mode(False) if fp8 else nullcontext()
        with self._lock, weight_context, torch.no_grad():
            if self._key != key:
                self._pipe = self._replica = self._key = None
                pipe = self._prepare(folder, device, memory_mode, transformer_weights, compile_mode, attention)
                if secondary_device is not None:
                    self._replica = self._prepare(
                        folder, secondary_device, memory_mode, transformer_weights, compile_mode, attention,
                    )
                self._pipe, self._key = pipe, key

            pipe = self._pipe
            active = pipe.vae if memory_mode == "low_vram" else pipe
            try:
                with ExitStack() as restore:
                    if device.type != "cpu":
                        restore.callback(active.to, "cpu")
                        active.to(device)
                    if self._replica is not None:
                        restore.callback(self._replica.to, "cpu")
                        self._replica.to(secondary_device)
                    device_context = torch.cuda.device(device) if device.type == "cuda" else nullcontext()
                    # Python dispatch modes are bypassed in inference_mode on some PyTorch builds.
                    with device_context, torch.inference_mode(not fp8 and not cpu_compat):
                        return upscale_batch(
                            pipe, image, factor, creativity, before_image, after_image,
                            secondary_pipeline=self._replica, one_step_t=one_step_t,
                        )
            except BaseException:
                # An interrupted/OOM forward can leave group-offload hooks mid-call.
                self._pipe = self._replica = self._key = None
                raise


@torch.no_grad()
def upscale_batch(pipe, image, factor, creativity, before_image, after_image, *, secondary_pipeline=None, one_step_t=None):
    batch, height, width, _ = image.shape
    out_h, out_w = height * factor, width * factor
    output = torch.empty((batch, out_h, out_w, 3), dtype=torch.float32, device="cpu")
    for i in range(batch):
        before_image()
        source = image[i : i + 1].permute(0, 3, 1, 2).to(device="cpu", dtype=torch.float32).contiguous()
        extra = {}
        if secondary_pipeline is not None:
            extra["secondary_pipeline"] = secondary_pipeline
        if one_step_t is not None:
            extra["one_step_t"] = one_step_t
        result = pipe(source, upscale_factor=factor, creativity=creativity, tile_batch_size=1, output_type="pt", **extra)
        pixels = result.images
        if not isinstance(pixels, torch.Tensor) or pixels.shape != (1, 3, out_h, out_w):
            raise RuntimeError(f"Official pipeline returned an unexpected image shape: {getattr(pixels, 'shape', None)}")
        output[i : i + 1].copy_(pixels.permute(0, 2, 3, 1))
        after_image()
    return output
