"""Package official ImageSR DiT, VAE and configs in one lossless safetensors file."""

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from safetensors import safe_open

from merge_transformer import CHUNK, INDEX, WEIGHTS, load_header

LEGACY_FORMAT = "kandinsky-image-sr-2.0-single-v1"
FORMAT = "kandinsky-image-sr-2.0-single-v2"


def read_config(path, expected_class):
    raw = path.read_text(encoding="utf-8")
    config = json.loads(raw)
    if not isinstance(config, dict) or config.get("_class_name") != expected_class:
        raise ValueError(f"Expected {expected_class} in {path}")
    return raw


def components(source):
    for name in ("transformer", "vae"):
        folder = source / name
        if not (folder / INDEX).is_file():
            yield name, folder / WEIGHTS, None
            continue
        names_by_shard = {}
        weight_map = json.loads((folder / INDEX).read_text(encoding="utf-8"))["weight_map"]
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Empty or invalid weight index for {name}")
        for tensor, shard in weight_map.items():
            if not isinstance(shard, str) or not shard.endswith(".safetensors") or any(c in shard for c in "/\\:"):
                raise ValueError(f"Invalid shard name: {shard!r}")
            names_by_shard.setdefault(shard, set()).add(tensor)
        for shard, keys in sorted(names_by_shard.items()):
            yield name, folder / shard, keys


def stream_digest(file, size, destination=None):
    digest = hashlib.sha256()
    while size:
        chunk = file.read(min(CHUNK, size))
        if not chunk:
            raise ValueError("A weight file was truncated before the copy completed.")
        digest.update(chunk)
        if destination is not None:
            destination.write(chunk)
        size -= len(chunk)
    return digest.hexdigest()


def pack(source, destination, revision=None):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination.exists() or source in destination.parents:
        raise ValueError("Choose a new output file outside the source bundle.")
    if destination.suffix != ".safetensors" or not destination.parent.is_dir():
        raise ValueError("Specify a new .safetensors file in an existing output directory.")
    pipeline_config = read_config(source / "model_index.json", "KandinskyImageSRPipeline")
    factors = json.loads(pipeline_config).get("upscale_factors", (2, 4))
    meta = {
        "format": "pt",
        "imagesr_format": FORMAT if 1 in factors else LEGACY_FORMAT,
        "pipeline_config": pipeline_config,
        "transformer_config": read_config(source / "transformer" / "config.json", "KandinskyImageSRBakedTransformer3DModel"),
        "vae_config": read_config(source / "vae" / "config.json", "AutoencoderKL"),
    }
    if revision:
        meta["source_revision"] = revision
    if (source / "SOURCE.json").is_file():
        meta["source_info"] = (source / "SOURCE.json").read_text(encoding="utf-8")

    header = {"__metadata__": meta}
    parts = []
    base = 0
    for name, path, expected_keys in components(source):
        data, offset, size = load_header(path)
        data.pop("__metadata__", None)
        if expected_keys is not None and set(data) != expected_keys:
            raise ValueError(f"Tensor names in {path} do not match the official index.")
        for key, entry in data.items():
            begin, end = entry["data_offsets"]
            packed_key = f"{name}.{key}"
            if packed_key in header:
                raise ValueError(f"Duplicate tensor: {packed_key}")
            header[packed_key] = {**entry, "data_offsets": [base + begin, base + end]}
        parts.append((path, offset, size))
        base += size
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    header_bytes += b" " * (-len(header_bytes) % 8)

    with TemporaryDirectory(dir=destination.parent, prefix=".imagesr-pack-") as temp:
        output = Path(temp) / destination.name
        digests = []
        with output.open("wb") as file:
            file.write(struct.pack("<Q", len(header_bytes)))
            file.write(header_bytes)
            for path, offset, size in parts:
                with path.open("rb") as part:
                    part.seek(offset)
                    digests.append(stream_digest(part, size, file))
        with safe_open(output, framework="pt", device="cpu") as file:
            if set(file.keys()) != set(header) - {"__metadata__"} or file.metadata() != meta:
                raise ValueError("Packed file failed safetensors header and index verification.")
        with output.open("rb") as file:
            file.seek(8 + len(header_bytes))
            for (path, _, size), expected in zip(parts, digests, strict=True):
                if stream_digest(file, size) != expected:
                    raise ValueError(f"Packed tensor bytes were changed from {path.name}.")
                print(f"Verified {path.name}: {size} tensor bytes | SHA256 {expected}", flush=True)
        if destination.exists():
            raise FileExistsError(destination)
        output.rename(destination)
    return destination


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Directory of the downloaded official Diffusers model.")
    parser.add_argument("destination", type=Path, help="Path to the new single .safetensors file.")
    parser.add_argument("--revision", help="Optional source revision to embed in the file metadata.")
    args = parser.parse_args()
    result = pack(args.source, args.destination, args.revision)
    print(f"Packed {result.stat().st_size} bytes: {result}", flush=True)


if __name__ == "__main__":
    main()
