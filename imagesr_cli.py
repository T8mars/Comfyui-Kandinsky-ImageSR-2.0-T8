#!/usr/bin/env python3
"""Run ImageSR offline without ComfyUI, including BF16 eager CPU inference."""

import argparse
from contextlib import nullcontext
import importlib.util
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter


def _runtime():
    # The Registry package directory may contain hyphens and is not installed as a wheel.
    root = Path(__file__).resolve().parent
    name = "_t8_imagesr_cli_plugin"
    spec = importlib.util.spec_from_file_location(
        name, root / "__init__.py", submodule_search_locations=[str(root)],
    )
    package = importlib.util.module_from_spec(spec)
    sys.modules[name] = package
    spec.loader.exec_module(package)
    from _t8_imagesr_cli_plugin import runtime
    from _t8_imagesr_cli_plugin._upstream.image_processor import image_to_tensor, tensor_to_pil
    from _t8_imagesr_cli_plugin._upstream.png import save_png
    from _t8_imagesr_cli_plugin.cpu_compat import Bf16CpuCompatibility
    return runtime, image_to_tensor, tensor_to_pil, save_png, Bf16CpuCompatibility


def main(argv=None):
    import torch

    runtime, image_to_tensor, tensor_to_pil, save_png, cpu_compatibility = _runtime()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Local ImageSR BF16 single file or Diffusers bundle.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda", help="cuda, cuda:N, or cpu (eager unquantized BF16).")
    parser.add_argument("--cpu-compat", action="store_true",
                        help="Use FP32 accumulation for BF16 CPU dense ops on CPUs without fast BF16 kernels.")
    parser.add_argument("--secondary-device", help="Second CUDA GPU (e.g. cuda:1); one model replica per GPU.")
    parser.add_argument("--upscale-factor", type=int, choices=(1, 2, 4), default=4)
    strength = parser.add_mutually_exclusive_group()
    strength.add_argument("--creativity", type=int, choices=range(9), default=None)
    strength.add_argument("--one-step-t", type=float, help="Raw timestep; must be in the checkpoint's baked table.")
    parser.add_argument("--memory-mode", choices=runtime.MEMORY_MODES, help="CUDA only; default full_gpu.")
    parser.add_argument("--attention", choices=runtime.ATTENTION_MODES, default="native")
    parser.add_argument("--compile-mode", choices=runtime.COMPILE_MODES, default="off")
    parser.add_argument("--transformer-weights", type=Path, help="Local GGUF/ConvRot file or TorchAO FP8 directory.")
    args = parser.parse_args(argv)
    if not args.model.exists() or not args.input.is_file():
        parser.error("--model and --input must exist locally.")
    if args.transformer_weights is not None and not args.transformer_weights.exists():
        parser.error("--transformer-weights must exist locally.")
    if args.output.resolve() in (args.input.resolve(), args.model.resolve()):
        parser.error("--output must not overwrite the input or model.")
    device = torch.device(args.device)
    if args.cpu_compat and device.type != "cpu":
        parser.error("--cpu-compat applies only to CPU.")
    if device.type == "cpu" and args.memory_mode is not None:
        parser.error("--memory-mode applies only to CUDA.")
    memory_mode = runtime.CPU_MODE if device.type == "cpu" else (args.memory_mode or "full_gpu")
    src = image_to_tensor(args.input).permute(0, 2, 3, 1)
    begin = perf_counter()
    policy = cpu_compatibility() if args.cpu_compat else nullcontext()
    with policy:
        result = runtime.PipelineRuntime().upscale(
            args.model.resolve(), src, device=device, factor=args.upscale_factor,
            creativity=args.creativity, one_step_t=args.one_step_t, memory_mode=memory_mode,
            before_image=lambda: None, after_image=lambda: None, transformer_weights=args.transformer_weights,
            attention=args.attention, compile_mode=args.compile_mode, secondary_device=args.secondary_device,
            cpu_compat=args.cpu_compat,
        )
    if args.cpu_compat:
        print(f"CPU compatibility: {policy.converted} dense BF16 operations used FP32 arithmetic.", flush=True)
    print(f"ImageSR {device}, x{args.upscale_factor}: {src.shape[2]}x{src.shape[1]} -> "
          f"{result.shape[2]}x{result.shape[1]} in {perf_counter() - begin:.2f}s", flush=True)
    image = tensor_to_pil(result.permute(0, 3, 1, 2))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, suffix=args.output.suffix, delete=False) as file:
        staged = Path(file.name)
    try:
        if args.output.suffix.lower() == ".png":
            save_png(image, staged)
        else:
            image.save(staged)
        os.replace(staged, args.output)
    finally:
        staged.unlink(missing_ok=True)
    print(f"Saved {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
