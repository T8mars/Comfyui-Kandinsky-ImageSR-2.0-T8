"""Merge the official ImageSR DiT shards into a new, still Diffusers-native bundle."""

from argparse import ArgumentParser
import json
from pathlib import Path
import shutil
import struct
from tempfile import TemporaryDirectory

from safetensors import safe_open

WEIGHTS = "diffusion_pytorch_model.safetensors"
INDEX = WEIGHTS + ".index.json"
CHUNK = 8 * 1024 * 1024


def load_header(path):
    # Let the library validate tensor dtype, shape and data offsets before copying.
    with safe_open(path, framework="pt", device="cpu") as weights:
        keys = set(weights.keys())
    with path.open("rb") as file:
        (size,) = struct.unpack("<Q", file.read(8))
        header = json.loads(file.read(size))
        data_begin = file.tell()
    if set(header) - {"__metadata__"} != keys:
        raise ValueError(f"Inconsistent tensor header: {path}")
    return header, data_begin, path.stat().st_size - data_begin


def merge_transformer(source, destination):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination.exists() or source in destination.parents:
        raise ValueError("Choose a new output folder outside the source bundle.")
    if not destination.parent.is_dir():
        raise ValueError("The output folder's parent must exist.")
    model_index = json.loads((source / "model_index.json").read_text(encoding="utf-8"))
    if model_index.get("_class_name") != "KandinskyImageSRPipeline" or model_index.get("transformer") != [
        "kandinsky_image_sr", "KandinskyImageSRBakedTransformer3DModel"
    ]:
        raise ValueError("Expected an official baked ImageSR 2.0 bundle.")
    in_transformer = source / "transformer"
    weight_map = json.loads((in_transformer / INDEX).read_text(encoding="utf-8"))["weight_map"]
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("Expected a non-empty transformer shard index.")
    grouped = {}
    for tensor, shard in weight_map.items():
        if not isinstance(shard, str) or not shard.endswith(".safetensors") or any(c in shard for c in "/\\:"):
            raise ValueError(f"Invalid transformer shard name: {shard!r}")
        grouped.setdefault(shard, set()).add(tensor)

    total_size = 0
    parts = []
    merged = {"__metadata__": {"format": "pt"}}
    for shard, expected_keys in sorted(grouped.items()):
        path = in_transformer / shard
        header, data_begin, data_size = load_header(path)
        header.pop("__metadata__", None)
        if set(header) != expected_keys:
            raise ValueError(f"Tensor names in {shard} do not match the index.")
        for name, info in header.items():
            begin, end = info["data_offsets"]
            merged[name] = {**info, "data_offsets": [total_size + begin, total_size + end]}
        parts.append((path, data_begin, data_size))
        total_size += data_size
    header_bytes = json.dumps(merged, separators=(",", ":")).encode("utf-8")
    header_bytes += b" " * (-len(header_bytes) % 8)

    with TemporaryDirectory(prefix=".imagesr-merge-", dir=destination.parent) as scratch:
        output = Path(scratch) / "bundle"
        transformer = output / "transformer"
        transformer.mkdir(parents=True)
        for filename in ("model_index.json", "SOURCE.json"):
            if (source / filename).is_file():
                shutil.copyfile(source / filename, output / filename)
        shutil.copyfile(in_transformer / "config.json", transformer / "config.json")
        vae = output / "vae"
        vae.mkdir()
        for filename in ("config.json", WEIGHTS):
            shutil.copyfile(source / "vae" / filename, vae / filename)

        merged_path = transformer / WEIGHTS
        with merged_path.open("wb") as file:
            file.write(struct.pack("<Q", len(header_bytes)))
            file.write(header_bytes)
            for path, offset, count in parts:
                with path.open("rb") as part:
                    part.seek(offset)
                    while count:
                        data = part.read(min(CHUNK, count))
                        if not data:
                            raise ValueError(f"Shard was truncated during merge: {path}")
                        file.write(data)
                        count -= len(data)
        with safe_open(merged_path, framework="pt", device="cpu") as saved:
            if set(saved.keys()) != set(weight_map):
                raise ValueError("Merged weight file failed tensor index verification.")
        if destination.exists():
            raise FileExistsError(destination)
        output.rename(destination)
    return destination / "transformer" / WEIGHTS


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Existing official model bundle directory")
    parser.add_argument("destination", type=Path, help="New bundle directory to create")
    args = parser.parse_args()
    print(merge_transformer(args.source, args.destination))


if __name__ == "__main__":
    main()
