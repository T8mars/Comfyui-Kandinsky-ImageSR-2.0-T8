"""Load the self-contained DiT + VAE checkpoint into the official pipeline classes."""

from functools import lru_cache
import json

PACKED_FORMAT = "kandinsky-image-sr-2.0-single-v1"
PACKED_NAME = "Kandinsky-ImageSR-2.0-single.safetensors"
PIPELINE_OPTIONS = (
    "upscale_factors", "one_step_t_by_factor", "tile_size", "overlap", "text_sequence_length", "scale_factor",
)


@lru_cache(maxsize=128)
def _has_packed_marker(path, mtime, size):
    from safetensors import SafetensorError, safe_open

    try:
        with safe_open(path, framework="pt", device="cpu") as file:
            return (file.metadata() or {}).get("imagesr_format") == PACKED_FORMAT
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


def load_packed_checkpoint(path, pipeline_cls):
    import torch
    from accelerate import init_empty_weights
    from diffusers import AutoencoderKL
    from kandinsky_image_sr import KandinskyImageSRBakedTransformer3DModel
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as file:
        metadata = file.metadata() or {}
        if metadata.get("imagesr_format") != PACKED_FORMAT:
            raise ValueError(f"Not an ImageSR 2.0 single-file checkpoint: {path}")
        config = _model_config(metadata, "pipeline_config", "KandinskyImageSRPipeline")
        keys = set(file.keys())
        loaded = {}
        for component, cls in (("transformer", KandinskyImageSRBakedTransformer3DModel), ("vae", AutoencoderKL)):
            component_config = _model_config(metadata, f"{component}_config", cls.__name__)
            # Build parameters on meta, but allow model constructors to initialize CPU buffers.
            with init_empty_weights(include_buffers=False):
                model = cls.from_config(component_config)
            fp32_parts = set(model._keep_in_fp32_modules or ())
            state = {}
            for name in model.state_dict():
                key = f"{component}.{name}"
                if key not in keys:
                    raise ValueError(f"Missing {key} in {path}")
                keys.remove(key)
                tensor = file.get_tensor(key)
                if tensor.is_floating_point():
                    dtype = torch.float32 if fp32_parts.intersection(name.split(".")) else torch.bfloat16
                    tensor = tensor.to(dtype=dtype)
                state[name] = tensor
            model.load_state_dict(state, strict=True, assign=True)
            loaded[component] = model.eval()
        if keys:
            raise ValueError(f"Unexpected tensor(s) in {path}: {sorted(keys)[:3]}")

    options = {key: config[key] for key in PIPELINE_OPTIONS if key in config}
    return pipeline_cls(**loaded, **options)
