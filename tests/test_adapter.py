import importlib.util
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "imagesr_test_plugin", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)]
)
plugin = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = plugin
SPEC.loader.exec_module(plugin)
from imagesr_test_plugin import nodes, packed as packed_format, runtime

MERGER_SPEC = importlib.util.spec_from_file_location("imagesr_merge_tool", ROOT / "tools" / "merge_transformer.py")
merger = importlib.util.module_from_spec(MERGER_SPEC)


def merge_bundle(source, destination):
    MERGER_SPEC.loader.exec_module(merger)
    return merger.merge_transformer(source, destination)


def pack_checkpoint(source, destination):
    tool = ROOT / "tools" / "pack_checkpoint.py"
    subprocess.run([sys.executable, str(tool), str(source), str(destination)], check=True, capture_output=True, text=True)
    return destination


def fake_bundle(folder):
    folder.mkdir()
    (folder / "model_index.json").write_text(json.dumps({
        "_class_name": "KandinskyImageSRPipeline", **runtime.COMPONENTS
    }), encoding="utf-8")
    for name in runtime.COMPONENTS:
        component = folder / name
        component.mkdir()
        (component / "config.json").write_text("{}", encoding="utf-8")
        (component / runtime.WEIGHTS).write_bytes(b"test")


def tiny_baked_bundle(folder, *, shard_transformer=False, legacy=False):
    """Use the upstream pipeline and classes with small, randomly initialized weights."""
    from diffusers import AutoencoderKL
    from imagesr_test_plugin._upstream import KandinskyImageSRBakedTransformer3DModel, KandinskyImageSRPipeline
    from imagesr_test_plugin._upstream.pipeline import CREATIVITY_TIMESTEPS

    torch.manual_seed(1)
    factors = (2, 4) if legacy else (1, 2, 4)
    transformer = KandinskyImageSRBakedTransformer3DModel(
        in_visual_dim=2, out_visual_dim=2, time_dim=8, patch_size=(1, 1, 1), model_dim=12,
        ff_dim=24, num_visual_blocks=2, axes_dims=(2, 2, 2), baked_latent_size=2,
        baked_timesteps=sorted({t for f in factors for t in CREATIVITY_TIMESTEPS[f]}),
        baked_visual_modulation=not legacy,
    )
    transformer.time_embed_table.normal_(std=0.01)
    for block in transformer.visual_transformer_blocks:
        block.xattn_bias_table.normal_(std=0.01)
        if block.visual_modulation_table is not None:
            block.visual_modulation_table.normal_(std=0.01)
    vae = AutoencoderKL(
        in_channels=3, out_channels=3, down_block_types=("DownEncoderBlock2D",) * 4,
        up_block_types=("UpDecoderBlock2D",) * 4, block_out_channels=(8,) * 4,
        layers_per_block=1, latent_channels=2, norm_num_groups=4, sample_size=16, scaling_factor=1.0,
    )
    KandinskyImageSRPipeline(transformer, vae, tile_size=16, upscale_factors=factors).save_pretrained(folder, safe_serialization=True)
    config = folder / "model_index.json"
    info = json.loads(config.read_text(encoding="utf-8"))
    info.update(runtime.COMPONENTS)  # Match the canonical names in the public bundle, not the test module namespace.
    config.write_text(json.dumps(info), encoding="utf-8")
    if shard_transformer:
        component = folder / "transformer"
        transformer.save_pretrained(component, safe_serialization=True, max_shard_size="2KB")
        if (component / runtime.WEIGHTS).is_file():
            (component / runtime.WEIGHTS).unlink()


class AdapterTests(unittest.TestCase):
    def test_registration_and_default_parameters(self):
        with patch.object(nodes, "model_roots", return_value=[]):
            cls = plugin.NODE_CLASS_MAPPINGS["KandinskyImageSR2Upscale"]
            schema = cls.INPUT_TYPES()["required"]
        self.assertEqual(cls.RETURN_TYPES, ("IMAGE",))
        self.assertEqual(schema["model"][0], [runtime.MODEL_NAME])
        self.assertEqual(schema["upscale_factor"][0], ["x4", "x2", "x1"])
        self.assertEqual(schema["creativity"][1]["default"], 4)
        self.assertNotIn("seed", schema)

    def test_local_discovery_and_shard_validation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / "User copy"
            fake_bundle(bundle)
            (root / "Other model").mkdir()
            with patch.object(nodes, "model_roots", return_value=[root]):
                self.assertEqual(nodes.model_names(), [runtime.MODEL_NAME, "User copy"])
                self.assertEqual(nodes.resolve_bundle("User copy"), bundle.resolve())
                with self.assertRaises(ValueError):
                    nodes.resolve_bundle("../User copy")
                with self.assertRaises(FileNotFoundError):
                    nodes.resolve_bundle(runtime.MODEL_NAME)

            runtime.validate_bundle(bundle)
            transformer = bundle / "transformer"
            (transformer / runtime.INDEX).write_text(json.dumps({"weight_map": {"a": "shard.safetensors"}}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "shard.safetensors"):
                runtime.validate_bundle(bundle)
            (transformer / "shard.safetensors").write_bytes(b"test")
            runtime.validate_bundle(bundle)

    def test_batched_float_images_are_passed_unquantized_in_order(self):
        source = torch.stack([torch.full((3, 5, 3), n) for n in (0.12, 0.78)])
        calls = []
        progress = []

        def pipe(image, **kwargs):
            calls.append((image, kwargs))
            return SimpleNamespace(images=image.repeat_interleave(4, dim=2).repeat_interleave(4, dim=3))

        actual = runtime.upscale_batch(pipe, source, 4, 0, lambda: progress.append("before"), lambda: progress.append("after"))
        torch.testing.assert_close(actual, source.repeat_interleave(4, dim=1).repeat_interleave(4, dim=2))
        self.assertEqual(progress, ["before", "after", "before", "after"])
        for i, (tensor, kwargs) in enumerate(calls):
            self.assertEqual(tensor.shape, (1, 3, 3, 5))
            torch.testing.assert_close(tensor, source[i : i + 1].permute(0, 3, 1, 2))
            self.assertEqual(kwargs, dict(upscale_factor=4, creativity=0, tile_batch_size=1, output_type="pt"))

    def test_unexpected_pipeline_output_fails(self):
        pipe = lambda *_args, **_kwargs: SimpleNamespace(images=torch.zeros(1, 3, 6, 1))
        with self.assertRaisesRegex(RuntimeError, "unexpected image shape"):
            runtime.upscale_batch(pipe, torch.zeros(1, 3, 5, 3), 2, 4, lambda: None, lambda: None)


@unittest.skipUnless(os.environ.get("IMAGESR_CUDA_TEST") == "1", "opt-in: official dependency and BF16 CUDA required")
class OfficialPipelineTests(unittest.TestCase):
    def test_tiny_official_pipeline_matches_both_memory_modes(self):
        with TemporaryDirectory() as directory:
            sharded, bundle = Path(directory) / "sharded", Path(directory) / "merged"
            tiny_baked_bundle(sharded, shard_transformer=True)
            runtime.validate_bundle(sharded)
            before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in sharded.rglob("*") if p.is_file()}
            merged = merge_bundle(sharded, bundle)
            self.assertTrue(merged.is_file())
            self.assertFalse((merged.parent / runtime.INDEX).exists())
            self.assertEqual(before, {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in sharded.rglob("*") if p.is_file()})
            from safetensors import safe_open
            with safe_open(merged, framework="pt", device="cpu") as out_file:
                for shard in (sharded / "transformer").glob("*.safetensors"):
                    with safe_open(shard, framework="pt", device="cpu") as in_file:
                        for key in in_file.keys():
                            original, copied = in_file.get_tensor(key), out_file.get_tensor(key)
                            self.assertEqual(original.dtype, copied.dtype)
                            self.assertTrue(torch.equal(original.reshape(-1).view(torch.uint8), copied.reshape(-1).view(torch.uint8)))
            runtime.validate_bundle(bundle)
            device = torch.device("cuda", torch.cuda.current_device())
            packed = pack_checkpoint(sharded, bundle.parent / packed_format.PACKED_NAME)
            with patch.object(nodes, "model_roots", return_value=[packed.parent]):
                self.assertIn(packed.name, nodes.model_names())
                self.assertEqual(nodes.resolve_bundle(packed.name), packed.resolve())
            direct = runtime.load_official_pipeline(sharded).to(device)
            try:
                source = torch.rand(2, 9, 11, 3)  # odd-sized; multiple overlapping tiles at both scales
                store = runtime.PipelineRuntime()
                for factor, creativity in ((1, 4), (1, 0), (1, 8), (2, 0), (4, 4), (2, 8)):
                    expected = torch.cat([
                        direct(im.permute(2, 0, 1), upscale_factor=factor, creativity=creativity, output_type="pt").images
                        for im in source
                    ]).permute(0, 2, 3, 1)
                    for memory_mode in runtime.MEMORY_MODES:
                        for model_path in (bundle, packed):
                            with self.subTest(model=model_path.name, memory_mode=memory_mode, factor=factor, creativity=creativity):
                                actual = store.upscale(
                                    model_path, source, device=device, factor=factor, creativity=creativity,
                                    memory_mode=memory_mode, before_image=lambda: None, after_image=lambda: None,
                                )
                                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                                self.assertTrue(torch.isfinite(actual).all().item())
                                for model in (store._pipe.transformer, store._pipe.vae):
                                    self.assertTrue(all(p.device.type == "cpu" for p in model.parameters()))
            finally:
                direct.to("cpu")


    def test_old_model_stays_x2_x4_and_rejects_x1_before_loading(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "legacy"
            tiny_baked_bundle(source, legacy=True)
            packed = pack_checkpoint(source, Path(directory) / packed_format.LEGACY_PACKED_NAME)
            self.assertEqual(runtime.model_factors(packed), (2, 4))
            self.assertEqual(runtime.load_official_pipeline(packed).upscale_factors, (2, 4))
            with patch.object(runtime, "load_official_pipeline", side_effect=AssertionError("loaded an unsupported model")):
                with self.assertRaisesRegex(ValueError, "only supports x2, x4"):
                    runtime.PipelineRuntime().upscale(
                        packed, torch.zeros(1, 7, 5, 3), device=torch.device("cuda"), factor=1,
                        creativity=4, memory_mode="low_vram", before_image=lambda: None, after_image=lambda: None,
                    )


if __name__ == "__main__":
    unittest.main()
