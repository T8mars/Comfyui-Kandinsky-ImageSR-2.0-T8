# Kandinsky ImageSR 2.0 — usage

[← README](../README.md) · [简体中文](../README.zh-CN.md)

## Windows Portable

From the Portable root, use ComfyUI's embedded Python to install dependencies after cloning the node into `ComfyUI/custom_nodes/`:

```powershell
.\python_embeded\python.exe -m pip install -r .\ComfyUI\custom_nodes\Comfyui-Kandinsky-ImageSR-2.0-T8\requirements.txt
```

The pinned official package requires Diffusers ≥ 0.41 and recent Transformers and Hugging Face Hub. Use an isolated ComfyUI environment if other nodes pin older dependencies; keep the CUDA PyTorch build that matches your driver.

## Model formats

- **Single file (recommended):** copy the `.safetensors` from the [Hugging Face model repository](https://huggingface.co/t8star/Kandinsky-ImageSR-2.0-Comfy) to `ComfyUI/models/diffusion_models/` and load the [single-file workflow](../example_workflows/Kandinsky-ImageSR-2.0-single.json).
- **Official Diffusers folder:** place the intact folder, containing `model_index.json`, `transformer/`, and `vae/`, in that same model directory. Use the [original-format workflow](../example_workflows/Kandinsky-ImageSR-2.0.json).

Both formats are detected in `diffusion_models` paths set through `extra_model_paths.yaml`. The node does not download weights at runtime. After replacing a model on disk, restart to clear the cache.

## Controls

| Control | Behavior |
| --- | --- |
| `upscale_factor` | ×2 or ×4. Exact output dimensions follow the input dimensions. |
| `creativity` | Official calibrated levels 0–8; default 4. Try a lower value for higher fidelity to the input. |
| `memory_mode` | `low_vram` offloads DiT blocks to RAM; `full_gpu` places both models on the GPU during inference. Both return weights to RAM at the end. |

Supports RGB `IMAGE` batches. No alpha masks, prompts, or seed. The official 1024-pixel output tiles, overlap, and blend are retained; the stitching canvas grows with the output size and can still require substantial VRAM on large images.

## Repack from the source model

From a Git checkout, run with ComfyUI's Python. Keep about 10.42 GB of additional free space for the output. Both tools leave the original bundle untouched.

```bash
python tools/pack_checkpoint.py /path/to/official-bundle /path/to/Kandinsky-ImageSR-2.0-single.safetensors --revision 7d5b5ed7def0b45b98f398c0b295a6b1658863db
```

Use `tools/merge_transformer.py` instead if you want a Diffusers directory with one DiT file and a separate VAE.

## Verification

From a Git checkout:

```bash
python -m unittest discover -s tests -v
python tests/comfy_smoke.py --comfy-root /path/to/ComfyUI --bundle /path/to/Kandinsky-ImageSR-2.0-single.safetensors --input /path/to/input.png --outputs /path/to/new-output-dir
```

Set `IMAGESR_CUDA_TEST=1` for the additional small-model parity tests. The smoke test starts an isolated local ComfyUI API and checks both output sizes. See [full-weight verification](verification.md) for the exact results from the published weights.
