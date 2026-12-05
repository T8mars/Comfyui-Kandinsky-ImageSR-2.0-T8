import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from contextlib import nullcontext
import unittest
from unittest.mock import Mock, patch

import torch
from PIL import Image

from test_adapter import ROOT, nodes, packed_format, pack_checkpoint, runtime, tiny_baked_bundle


def fp8_marker():
    return {
        "_class_name": "KandinskyImageSRBakedTransformer3DModel",
        "quantization_config": {
            "quant_method": "torchao",
            "quant_type": {"default": {"_type": "Float8DynamicActivationFloat8WeightConfig"}},
        },
    }


class AdvancedControls(unittest.TestCase):
    def test_autotune_compiles_both_vae_stages_and_dit_is_explicit(self):
        with patch.object(runtime, "find_spec", return_value=object()):
            for mode, encoder, decoder, autotune, dit in (
                ("off", False, False, False, False),
                ("vae_decoder", False, True, False, False),
                ("vae_encoder", True, False, False, False),
                ("vae_encoder_and_decoder", True, True, False, False),
                ("vae_autotune", True, True, True, False),
                ("dit_and_vae_decoder", False, True, False, True),
                ("dit_and_vae_autotune", True, True, True, True),
            ):
                with self.subTest(mode=mode):
                    pipe = Mock()
                    runtime._setup_compile(pipe, mode)
                    self.assertEqual(pipe.compile_vae_encoder.call_count, int(encoder))
                    self.assertEqual(pipe.compile_vae_decoder.call_count, int(decoder))
                    self.assertEqual(pipe.compile_transformer_blocks.call_count, int(dit))
                    for component, enabled in ((pipe.compile_vae_encoder, encoder), (pipe.compile_vae_decoder, decoder)):
                        if enabled:
                            component.assert_called_once_with(autotune=autotune)

    def test_cpu_execution_rejects_cuda_features(self):
        for compile_mode, attention, secondary, quant in (
            ("vae_autotune", "native", None, None),
            ("off", "flash", None, None),
            ("off", "native", "cuda:1", None),
            ("off", "native", None, Path("q8.gguf")),
        ):
            with self.assertRaisesRegex(ValueError, "CPU inference"):
                runtime._validate_execution("cpu", secondary, "cpu", compile_mode, attention, quant)
        self.assertEqual(
            runtime._validate_execution("cpu", None, "cpu", "off", "native", None),
            (torch.device("cpu"), None),
        )

    def test_gpu_guards_and_replica_selection(self):
        def cap(d):
            return (8, 9) if d.index == 0 else (9, 0)

        with (
            patch.object(torch.cuda, "device_count", return_value=2),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(torch.cuda, "get_device_capability", side_effect=cap),
        ):
            check = runtime._validate_execution
            self.assertEqual(
                check("cuda", "cuda:1", "full_gpu", "off", "native", None),
                (torch.device("cuda:0"), torch.device("cuda:1")),
            )
            with self.assertRaisesRegex(ValueError, "differ"):
                check("cuda", "cuda:0", "full_gpu", "off", "native", None)
            with self.assertRaisesRegex(ValueError, "not visible"):
                check("cuda", "cuda:2", "full_gpu", "off", "native", None)
            with self.assertRaisesRegex(ValueError, "full_gpu"):
                check("cuda", "cuda:1", "low_vram", "off", "native", None)
            with self.assertRaisesRegex(ValueError, "DiT compilation"):
                check("cuda", None, "low_vram", "dit_and_vae_autotune", "native", None)
            self.assertEqual(nodes.secondary_devices(), ["none", "cuda:0", "cuda:1"])

    def test_dual_runtime_assigns_distinct_replicas_and_offloads_after_failure(self):
        first, second = torch.device("cuda:0"), torch.device("cuda:1")
        engine = runtime.PipelineRuntime()
        primary_pipe, replica_pipe = Mock(), Mock()
        image = torch.zeros(1, 3, 5, 3)
        callbacks = {"before_image": lambda: None, "after_image": lambda: None}
        with (
            patch.object(runtime, "model_factors", return_value=(1, 2, 4)),
            patch.object(runtime, "_validate_execution", return_value=(first, second)),
            patch.object(torch.cuda, "device", side_effect=lambda _device: nullcontext()),
            patch.object(engine, "_prepare", side_effect=(primary_pipe, replica_pipe)) as prepare,
            patch.object(runtime, "upscale_batch", side_effect=RuntimeError("tile test interrupted")) as tile,
        ):
            with self.assertRaisesRegex(RuntimeError, "tile test interrupted"):
                engine.upscale(
                    Path("model.safetensors"), image, device=first, secondary_device=second,
                    factor=1, creativity=4, memory_mode="full_gpu", **callbacks,
                )
            self.assertEqual([call.args[1] for call in prepare.call_args_list], [first, second])
            self.assertIs(tile.call_args.args[0], primary_pipe)
            self.assertIs(tile.call_args.kwargs["secondary_pipeline"], replica_pipe)
            self.assertEqual([call.args[0] for call in primary_pipe.to.call_args_list], [first, "cpu"])
            self.assertEqual([call.args[0] for call in replica_pipe.to.call_args_list], [second, "cpu"])
            self.assertIsNone(engine._key)
            self.assertIsNone(engine._pipe)
            self.assertIsNone(engine._replica)

    def test_fp8_directory_marker_and_path_validation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            quant = root / nodes.QUANT_DIR
            fp8 = quant / "official-export"
            fp8.mkdir(parents=True)
            (quant / "arbitrary").mkdir()
            (quant / "q8.gguf").write_bytes(b"test")
            marker = fp8 / "config.json"
            marker.write_text(json.dumps(fp8_marker()), encoding="utf-8")
            with patch.object(nodes, "model_roots", return_value=[root]):
                self.assertEqual(set(nodes.quant_model_paths()), {"official-export", "q8.gguf"})
            base = {"baked_latent_size": 128, "baked_timesteps": [0.05]}
            marker.write_text(json.dumps({**fp8_marker(), **base}), encoding="utf-8")
            bad = {"weight_map": {"layer": "../bad.safetensors"}}
            (fp8 / "diffusion_pytorch_model.safetensors.index.json").write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "shard index"):
                packed_format._load_fp8_transformer(base, fp8, None)


@unittest.skipUnless(os.environ.get("IMAGESR_CPU_TEST") == "1", "opt-in: official dependencies for CPU")
class CpuStandalone(unittest.TestCase):
    def test_packed_cpu_cli_runs_without_visible_cuda(self):
        from imagesr_test_plugin.cpu_compat import Bf16CpuCompatibility
        with TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / "official"
            tiny_baked_bundle(bundle, shard_transformer=True)
            packed = pack_checkpoint(bundle, root / packed_format.PACKED_NAME)
            reference = runtime.load_official_pipeline(bundle).to("cpu")
            source = root / "input.png"
            Image.new("RGB", (11, 9), (32, 81, 114)).save(source)
            for model, factor, extra in ((packed, 1, []), (bundle, 2, []), (packed, 4, ["--cpu-compat"])):
                out = root / f"output-x{factor}.png"
                process = subprocess.run(
                    [sys.executable, str(ROOT / "imagesr_cli.py"), "--model", str(model), "--input", str(source),
                     "--output", str(out), "--device", "cpu", "--upscale-factor", str(factor), *extra],
                    cwd=root, env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "2"},
                    text=True, capture_output=True, timeout=180,
                )
                self.assertEqual(process.returncode, 0, process.stderr)
                if extra:
                    self.assertRegex(process.stdout, r"CPU compatibility: [1-9][0-9]* dense")
                with torch.inference_mode(not extra), (Bf16CpuCompatibility() if extra else nullcontext()):
                    expected = reference(str(source), upscale_factor=factor).images[0]
                with Image.open(out) as image:
                    self.assertEqual(image.size, (11 * factor, 9 * factor))
                    self.assertEqual(image.mode, "RGB")
                    self.assertEqual(image.tobytes(), expected.tobytes())


if __name__ == "__main__":
    unittest.main()
