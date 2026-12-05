"""Compare the node to a separately checked-out, pinned Kandinsky Lab runtime."""

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import sys

from PIL import Image
import torch

from benchmark import read_image
from test_adapter import runtime


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-src", required=True, type=Path)
    parser.add_argument("--official-bundle", required=True, type=Path)
    parser.add_argument("--single", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.upstream_src.resolve()))
    import kandinsky_image_sr

    assert args.upstream_src.resolve() in Path(kandinsky_image_sr.__file__).resolve().parents
    from kandinsky_image_sr import KandinskyImageSRPipeline
    dev = torch.device("cuda", torch.cuda.current_device())
    reference = KandinskyImageSRPipeline.from_pretrained(
        str(args.official_bundle.resolve()), local_files_only=True, use_safetensors=True, dtype=torch.bfloat16
    )
    reference.transformer.enable_group_offload(
        onload_device=dev, offload_type="block_level", num_blocks_per_group=1, use_stream=False
    )
    reference.vae.to(dev)
    assert reference.default_timestep(1) == 0.05
    assert reference._resolve_timestep(1, None, 4) == 0.05
    node = runtime.PipelineRuntime()
    image = read_image(args.input)
    with Image.open(args.input) as opened:
        panoramic = opened.convert("RGB").resize((1043, 347), Image.Resampling.LANCZOS)
    import numpy as np
    wide = torch.from_numpy(np.array(panoramic, copy=True)).float().div_(255).unsqueeze(0)
    cases = [("x1-default", 1, 4, image), ("x2", 2, 4, image), ("x4-tiled", 4, 4, image),
             ("x1-tiled-low", 1, 0, wide), ("x1-tiled-high", 1, 8, wide)]
    results = []
    for label, factor, creativity, source in cases:
        with torch.inference_mode():
            expected = reference(
                source.permute(0, 3, 1, 2).contiguous(),
                upscale_factor=factor, creativity=creativity, tile_batch_size=1, output_type="pt",
            ).images.permute(0, 2, 3, 1).contiguous()
            actual = node.upscale(
                args.single.resolve(), source, device=dev, factor=factor, creativity=creativity,
                memory_mode="low_vram", before_image=lambda: None, after_image=lambda: None,
            )
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        assert actual.shape == (1, source.shape[1] * factor, source.shape[2] * factor, 3)
        record = dict(case=label, width=actual.shape[2], height=actual.shape[1],
                      sha256=hashlib.sha256(actual.contiguous().numpy().tobytes()).hexdigest(),
                      exact_fp32_tensor=True)
        print("UPSTREAM EXACT", record, flush=True)
        results.append(record)
        args.report.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    reference.vae.to("cpu")


if __name__ == "__main__":
    main()
