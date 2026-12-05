"""Run the packaged workflow against a local ComfyUI server without touching its models.

Use ComfyUI's Python; defaults to a tiny, locally generated official pipeline fixture.
Pass --bundle with the official weights to run the same graph against the full model.
"""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

from PIL import Image, ImageOps

from test_adapter import ROOT, pack_checkpoint, packed_format, runtime, tiny_baked_bundle

MODEL = "Kandinsky-ImageSR-2.0"
PACKED = packed_format.PACKED_NAME
NODE = "KandinskyImageSR2Upscale"
SIZES = ((11, 9), (67, 53))


def request_json(base, route, data=None):
    payload = None if data is None else json.dumps(data).encode()
    with urlopen(Request(base + route, data=payload, headers={"Content-Type": "application/json"}), timeout=5) as res:
        return json.load(res)


def wait_until(fn, process, timeout):
    end = time.monotonic() + timeout
    while time.monotonic() < end and process.poll() is None:
        try:
            result = fn()
            if result:
                return result
        except URLError:
            pass
        time.sleep(0.3)
    raise RuntimeError(f"ComfyUI did not return the expected result (exit={process.poll()})")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--comfy-root", required=True, type=Path)
    parser.add_argument("--bundle", type=Path, help="Use a complete local HF bundle or single checkpoint instead of the test fixture.")
    parser.add_argument("--official-extension", type=Path, help="Also load an extracted Kandinsky Lab Registry package.")
    parser.add_argument("--quant", type=Path, help="Official GGUF/ConvRot file or TorchAO FP8 directory.")
    parser.add_argument("--factor", type=int, choices=(1, 2, 4), action="append", help="Test only these factors (repeatable).")
    parser.add_argument("--memory-mode", choices=runtime.MEMORY_MODES, default="low_vram")
    parser.add_argument("--compile-mode", choices=runtime.COMPILE_MODES, default="off")
    parser.add_argument("--attention", choices=runtime.ATTENTION_MODES, default="native")
    parser.add_argument("--secondary-device", default="none")
    parser.add_argument("--input", type=Path, help="Use a specific RGB test image.")
    parser.add_argument("--outputs", type=Path, help="Copy the exact input and saved ComfyUI PNGs to a new directory.")
    parser.add_argument("--log", type=Path, default=Path("comfy-smoke.log"))
    args = parser.parse_args()

    with TemporaryDirectory(prefix="imagesr-comfy-") as scratch:
        base = Path(scratch)
        plugin = base / "custom_nodes" / "ComfyUI-Kandinsky-ImageSR-2.0"
        plugin.mkdir(parents=True)
        for filename in ("__init__.py", "nodes.py", "runtime.py", "packed.py"):
            shutil.copyfile(ROOT / filename, plugin / filename)
        shutil.copytree(ROOT / "example_workflows", plugin / "example_workflows")
        shutil.copytree(ROOT / "_upstream", plugin / "_upstream", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        if args.official_extension:
            shutil.copytree(args.official_extension, base / "custom_nodes" / "kandinsky-imagesr")
        if args.bundle:
            bundle = args.bundle.resolve()
            config = base / "extra_model_paths.yaml"
            # JSON syntax is YAML-compatible, including absolute Windows paths.
            config.write_text(json.dumps({"imagesr": {"diffusion_models": str(bundle.parent)}}), encoding="utf-8")
        else:
            bundle = base / "models" / "diffusion_models" / PACKED
            bundle.parent.mkdir(parents=True)
            sharded = base / "fixture-sharded"
            tiny_baked_bundle(sharded, shard_transformer=True)
            pack_checkpoint(sharded, bundle)

        if args.quant:
            quant_dir = base / "models" / "diffusion_models" / "Kandinsky-ImageSR-2.0-quantized"
            quant_dir.mkdir(parents=True, exist_ok=True)
            dest = quant_dir / args.quant.name
            if args.quant.is_dir():
                def link_or_copy(src, dst):
                    try:
                        os.link(src, dst)
                    except OSError:
                        return shutil.copy2(src, dst)
                    return dst
                shutil.copytree(args.quant, dest, copy_function=link_or_copy)
            else:
                try:
                    os.link(args.quant.resolve(), dest)
                except OSError:
                    shutil.copyfile(args.quant.resolve(), dest)
        factors = args.factor or runtime.model_factors(bundle)
        (base / "input").mkdir()
        if args.input:
            with Image.open(args.input) as opened:
                image = ImageOps.exif_transpose(opened).convert("RGB")
        else:
            width, height = SIZES[bool(args.bundle)]
            image = Image.new("RGB", (width, height))
            image.putdata([(x * 17 % 256, y * 31 % 256, (x * y) % 256) for y in range(height) for x in range(width)])
        width, height = image.size
        source = base / "input" / "input.png"
        image.save(source)
        if args.outputs:
            args.outputs.mkdir()
            shutil.copyfile(source, args.outputs / "input.png")

        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        endpoint = f"http://127.0.0.1:{port}"
        comfy = args.comfy_root.resolve()
        cmd = [
            sys.executable, str(comfy / "main.py"), "--base-directory", str(base),
            "--listen", "127.0.0.1", "--port", str(port), "--disable-auto-launch", "--offline",
        ]
        if args.bundle:
            cmd += ["--extra-model-paths-config", str(config)]

        with args.log.open("w", encoding="utf-8") as log:
            server = subprocess.Popen(cmd, cwd=comfy, stdout=log, stderr=subprocess.STDOUT, env={
                **os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONUTF8": "1"
            })
            try:
                schema = wait_until(lambda: request_json(endpoint, f"/object_info/{NODE}"), server, 90)[NODE]
                assert bundle.name in schema["input"]["required"]["model"][0]
                assert schema["output"] == ["IMAGE"]
                if args.official_extension:
                    native = request_json(endpoint, "/object_info/KandinskyImageSRUpscale")
                    assert "KandinskyImageSRUpscale" in native
                    print("Official and T8star nodes registered together", flush=True)
                print(f"Registered {NODE}; discovered {bundle.name}", flush=True)

                if bundle.is_file() and 1 in factors:
                    graph_name, graph_model, graph_scale = f"{MODEL}-restore-x1.json", PACKED, "x1"
                elif bundle.is_file():
                    graph_name, graph_model, graph_scale = f"{MODEL}-single.json", packed_format.LEGACY_PACKED_NAME, "x4"
                else:
                    graph_name, graph_model, graph_scale = f"{MODEL}.json", MODEL, "x4"
                workflow = json.loads((plugin / "example_workflows" / graph_name).read_text(encoding="utf-8"))
                load, sr, save = workflow["nodes"]
                assert [load["type"], sr["type"], save["type"]] == ["LoadImage", NODE, "SaveImage"]
                assert workflow["links"] == [[1, 1, 0, 2, 0, "IMAGE"], [2, 2, 0, 3, 0, "IMAGE"]]
                assert sr["widgets_values"][:4] == [graph_model, graph_scale, 4, "low_vram"]

                for factor in factors:
                    prompt = {
                        "1": {"class_type": load["type"], "inputs": {"image": "input.png"}},
                        "2": {"class_type": sr["type"], "inputs": {
                            "image": ["1", 0], "model": bundle.name,
                            "upscale_factor": f"x{factor}", "creativity": 4, "memory_mode": args.memory_mode,
                            "transformer_weights": args.quant.name if args.quant else "none", "compile_mode": args.compile_mode,
                            "attention": args.attention, "secondary_device": args.secondary_device,
                        }},
                        "3": {"class_type": save["type"], "inputs": {"images": ["2", 0], "filename_prefix": f"imagesr_x{factor}"}},
                    }
                    job = request_json(endpoint, "/prompt", {"prompt": prompt})["prompt_id"]
                    result = wait_until(lambda: request_json(endpoint, f"/history/{job}").get(job), server, 420)
                    if result["status"]["status_str"] != "success":
                        raise RuntimeError(result["status"])
                    saved = result["outputs"]["3"]["images"][0]
                    output_path = base / "output" / saved["subfolder"] / saved["filename"]
                    with Image.open(output_path) as out:
                        assert out.size == (width * factor, height * factor), out.size
                        assert out.mode == "RGB"
                        out.load()
                    if args.outputs:
                        shutil.copyfile(output_path, args.outputs / f"x{factor}.png")
                    print(f"x{factor}: {width}x{height} -> {width * factor}x{height * factor}, RGB PNG saved by ComfyUI", flush=True)
            finally:
                if server.poll() is None:
                    server.terminate()
                    server.wait(timeout=10)


if __name__ == "__main__":
    main()
