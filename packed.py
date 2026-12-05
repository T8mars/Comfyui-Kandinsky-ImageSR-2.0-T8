"""Read self-contained checkpoints without unpacking or allocating unused DiT weights."""

from functools import lru_cache
import json

LEGACY_FORMAT = "kandinsky-image-sr-2.0-single-v1"
PACKED_FORMAT = "kandinsky-image-sr-2.0-single-v2"
PACKED_FORMATS = (LEGACY_FORMAT, PACKED_FORMAT)
LEGACY_PACKED_NAME = "Kandinsky-ImageSR-2.0-single.safetensors"
PACKED_NAME = "Kandinsky-ImageSR-2.0-BF16-x1x2x4-single.safetensors"
PIPELINE_OPTIONS = (
    "upscale_factors", "one_step_t_by_factor", "tile_size", "overlap", "text_sequence_length", "scale_factor",
)


@lru_cache(maxsize=128)
def _has_packed_marker(path, mtime, size):
    from safetensors import SafetensorError, safe_open

    try:
        with safe_open(path, framework="pt", device="cpu") as file:
            return (file.metadata() or {}).get("imagesr_format") in PACKED_FORMATS
    except (OSError, SafetensorError, ValueError):
        return False


def is_packed_checkpoint(path):
    try:
        if path.suffix.lower() != ".safetensors" or not path.is_file():
            return False
        stat = path.stat()
        return _has_packed_marker(path, stat.st_mtime_ns, stat.st_size)
    except OSError:
        return False


def _model_config(metadata, name, expected_class):
    value = json.loads(metadata.get(name, "null"))
    if not isinstance(value, dict) or value.get("_class_name") != expected_class:
        raise ValueError(f"Packed checkpoint has invalid {name}; expected {expected_class}.")
    return value


def _packed_metadata(file, path):
    metadata = file.metadata() or {}
    if metadata.get("imagesr_format") not in PACKED_FORMATS:
        raise ValueError(f"Not an ImageSR 2.0 single-file checkpoint: {path}")
    return metadata


def read_pipeline_config(path):
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as file:
        return _model_config(_packed_metadata(file, path), "pipeline_config", "KandinskyImageSRPipeline")


def make_pipeline(pipeline_config, transformer, vae, pipeline_cls):
    options = {key: pipeline_config[key] for key in PIPELINE_OPTIONS if key in pipeline_config}
    options.setdefault("upscale_factors", (2, 4))
    return pipeline_cls(transformer=transformer, vae=vae, **options)


def load_quant_transformer(config, path, execution_device):
    import torch
    from ._upstream.quantization import _load_convrot_transformer, _load_gguf_transformer

    cpu = torch.device("cpu")
    if path.suffix.lower() == ".gguf":
        return _load_gguf_transformer(config, path, cpu)
    if path.suffix.lower() == ".safetensors":
        return _load_convrot_transformer(config, path, cpu, execution_device=execution_device)
    raise ValueError("Choose an official ImageSR GGUF or ConvRot .safetensors file.")


def _load_component(file, keys, name, cls, config, dtype):
    import torch
    from accelerate import init_empty_weights

    # RoPE's non-persistent buffers must still be initialized on CPU.
    with init_empty_weights(include_buffers=False):
        model = cls.from_config(config)
    fp32_parts = set(model._keep_in_fp32_modules or ())
    state = {}
    for tensor_name in model.state_dict():
        key = f"{name}.{tensor_name}"
        if key not in keys:
            raise ValueError(f"Missing packed tensor: {key}")
        keys.remove(key)
        tensor = file.get_tensor(key)
        if tensor.is_floating_point():
            tensor_dtype = torch.float32 if fp32_parts.intersection(tensor_name.split(".")) else dtype
            tensor = tensor.to(dtype=tensor_dtype)
        state[tensor_name] = tensor
    model.load_state_dict(state, strict=True, assign=True)
    return model.requires_grad_(False).eval()


def load_packed_checkpoint(path, pipeline_cls, *, transformer_weights=None, execution_device=None):
    import torch
    from diffusers import AutoencoderKL
    from safetensors import safe_open
    from ._upstream import KandinskyImageSRBakedTransformer3DModel

    with safe_open(path, framework="pt", device="cpu") as file:
        metadata = _packed_metadata(file, path)
        config = _model_config(metadata, "pipeline_config", "KandinskyImageSRPipeline")
        transformer_config = _model_config(
            metadata, "transformer_config", "KandinskyImageSRBakedTransformer3DModel"
        )
        vae_config = _model_config(metadata, "vae_config", "AutoencoderKL")
        keys = set(file.keys())
        if transformer_weights is None:
            transformer = _load_component(
                file, keys, "transformer", KandinskyImageSRBakedTransformer3DModel, transformer_config, torch.bfloat16
            )
        else:
            # Only the embedded configuration and VAE are needed with a replacement transformer.
            keys = {key for key in keys if not key.startswith("transformer.")}
            transformer = load_quant_transformer(transformer_config, transformer_weights, execution_device)
        vae = _load_component(file, keys, "vae", AutoencoderKL, vae_config, torch.bfloat16)
        if keys:
            raise ValueError(f"Unexpected tensor(s) in {path}: {sorted(keys)[:3]}")

    return make_pipeline(config, transformer, vae, pipeline_cls)
