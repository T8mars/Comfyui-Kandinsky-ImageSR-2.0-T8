"""Prove actual CUDA backend execution and dual-device tiled inference with local weights."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
from diffusers.models.transformers import transformer_kandinsky as kandinsky

from test_adapter import runtime
from imagesr_test_plugin._upstream.image_processor import image_to_tensor, tensor_to_pil


class MeasuredRuntime(runtime.PipelineRuntime):
    def __init__(self):
        super().__init__()
        self.tiles = Counter()
        self.backends = {}

    def _prepare(self, folder, device, memory_mode, weights, compile_mode, attention):
        pipe = super()._prepare(folder, device, memory_mode, weights, compile_mode, attention)
        self.backends[str(device)] = pipe._t8_attention_backend
        infer_tiles = pipe._infer_tiles

        def observe(pixels, timestep, actual_device, timestep_indices):
            result = infer_tiles(pixels, timestep, actual_device, timestep_indices)
            if actual_device != device or result.device != device:
                raise AssertionError(f"Expected real tiles on {device}, got {actual_device} / {result.device}")
            self.tiles[str(device)] += int(pixels.shape[0])
            return result

        pipe._infer_tiles = observe
        return pipe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", choices=("flash", "dual"), required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--upscale-factor", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--secondary-device", default="cuda:1")
    args = parser.parse_args()
    primary = torch.device(args.device)
    dual = args.check == "dual"
    attention = "native" if dual else args.check
    secondary = torch.device(args.secondary_device) if dual else None
    # Fails before loading rather than replacing absent real devices or backends with mocks.
    primary, secondary = runtime._validate_execution(primary, secondary, "full_gpu", "off", attention, None)
    image = image_to_tensor(args.input).permute(0, 2, 3, 1)
    common = dict(
        device=primary, factor=args.upscale_factor, memory_mode="full_gpu", creativity=4,
        before_image=lambda: None, after_image=lambda: None,
    )
    print(f"Running eager SDPA baseline on {primary}", flush=True)
    baseline = runtime.PipelineRuntime().upscale(args.bundle, image, **common)
    print(f"Running {args.check} on {primary}" + (f" and {secondary}" if dual else ""), flush=True)
    app = MeasuredRuntime()
    dispatch, executed_backends = kandinsky.dispatch_attention_fn, Counter()
    def observe_dispatch(query, *other, **kwargs):
        result = dispatch(query, *other, **kwargs)
        backend = getattr(kwargs.get("backend"), "value", kwargs.get("backend"))
        executed_backends[(str(query.device), backend)] += 1
        return result
    start = perf_counter()
    with patch.object(kandinsky, "dispatch_attention_fn", observe_dispatch):
        actual = app.upscale(args.bundle, image, attention=attention, secondary_device=secondary, **common)
    elapsed = perf_counter() - start
    expected = attention
    assert executed_backends[(str(primary), expected)] > 0, executed_backends
    if dual:
        assert executed_backends[(str(secondary), expected)] > 0, executed_backends
    assert actual.shape == baseline.shape and torch.isfinite(actual).all()
    assert app.backends[str(primary)] == attention and app.tiles[str(primary)] > 0
    if dual and app.tiles[str(secondary)] == 0:
        raise AssertionError("The second GPU executed no tiles: select a larger image or factor.")
    error = (actual - baseline).abs()
    mae = error.mean().item()
    assert mae < 0.03, f"Output diverged from the SDPA single-GPU baseline: MAE={mae}"
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for name, tensor in (("baseline", baseline), ("actual", actual)):
        tensor_to_pil(tensor.permute(0, 3, 1, 2)).save(args.output_dir / f"{name}.png")
    report = {
        "test": args.check, "gpu": {dev: torch.cuda.get_device_name(dev) for dev in app.backends},
        "torch": torch.__version__, "input": str(args.input.resolve()),
        "backends": app.backends, "tiles_by_cuda_device": dict(app.tiles),
        "completed_attention_calls": {f"{device}::{backend}": n for (device, backend), n in executed_backends.items()},
        "output_wh": [actual.shape[2], actual.shape[1]], "run_seconds": elapsed,
        "exact_to_sdpa": bool(torch.equal(actual, baseline)), "mae_to_sdpa": mae,
        "max_abs_error": error.max().item(),
    }
    evidence = args.output_dir / "result.json"
    evidence.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(evidence.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
