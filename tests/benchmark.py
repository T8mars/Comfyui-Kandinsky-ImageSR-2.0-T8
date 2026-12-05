"""Benchmark official ImageSR formats on one saved input, without downloading weights."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
import time

import numpy as np
from PIL import Image, ImageOps
import torch

from test_adapter import runtime


def read_image(path):
    with Image.open(path) as image:
        array = np.array(ImageOps.exif_transpose(image).convert("RGB"), copy=True)
    return torch.from_numpy(array).float().div_(255).unsqueeze(0)


def output_metrics(output, reference):
    if reference is None:
        return {}
    error = (output - reference).float()
    mse = error.square().mean().item()
    return {
        "max_abs_error": error.abs().max().item(),
        "mae": error.abs().mean().item(),
        "psnr_db": -10 * math.log10(mse) if mse else None,
        "bit_identical": mse == 0,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Fresh or empty output directory.")
    parser.add_argument("--quant", type=Path, action="append", default=[])
    parser.add_argument("--factor", choices=(1, 2, 4), type=int, action="append")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--memory-mode", choices=runtime.MEMORY_MODES, default="low_vram")
    parser.add_argument("--compile-mode", choices=runtime.COMPILE_MODES, default="off")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error("--output must be empty")
    image = read_image(args.input)
    dev = torch.device("cuda", torch.cuda.current_device())
    report = {
        "gpu": torch.cuda.get_device_name(dev),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "input_wh": [image.shape[2], image.shape[1]],
        "input_sha256": sha256(args.input.read_bytes()).hexdigest(),
        "creativity": 4,
        "memory_mode": args.memory_mode,
        "compile_mode": args.compile_mode,
        "warm_repeats": args.repeats,
        "runs": {},
    }
    base = {}
    factors = args.factor or [1, 2, 4]
    for weights in (None, *args.quant):
        label = weights.stem if weights else "BF16"
        store = runtime.PipelineRuntime()
        for factor in factors:
            def go():
                return store.upscale(
                    args.bundle.resolve(), image, device=dev, memory_mode=args.memory_mode, factor=factor,
                    creativity=4, transformer_weights=weights.resolve() if weights else None, compile_mode=args.compile_mode,
                    before_image=lambda: None, after_image=lambda: None,
                )

            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            out = go()
            torch.cuda.synchronize(dev)
            first = time.perf_counter() - t0
            secs, peaks = [], []
            for _ in range(args.repeats):
                torch.cuda.reset_peak_memory_stats(dev)
                t0 = time.perf_counter()
                out = go()
                torch.cuda.synchronize(dev)
                secs.append(time.perf_counter() - t0)
                peaks.append(torch.cuda.max_memory_allocated(dev))
            assert out.shape == (1, image.shape[1] * factor, image.shape[2] * factor, 3)
            assert torch.isfinite(out).all().item()
            if not weights:
                base[factor] = out
            metrics = {
                "output_wh": [out.shape[2], out.shape[1]],
                "first_seconds": first,
                "warm_time_seconds": median(secs),
                "peak_allocated_bytes": max(peaks),
                **output_metrics(out, base[factor]),
            }
            key = f"{label}-x{factor}"
            pixels = out[0].mul(255).clamp(0, 255).to(torch.uint8).numpy()
            Image.fromarray(pixels).save(args.output / f"{key}.png")
            report["runs"][key] = metrics
            (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(key, json.dumps(metrics), flush=True)
        del store
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
