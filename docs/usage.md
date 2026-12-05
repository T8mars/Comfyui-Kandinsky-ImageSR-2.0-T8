# Kandinsky ImageSR 2.0 — usage

[← README](../README.md) · [简体中文](../README.zh-CN.md)

## Windows Portable

From the Portable root, use ComfyUI's embedded Python to install dependencies after cloning the node into `ComfyUI/custom_nodes/`:

```powershell
.\python_embeded\python.exe -m pip install -r .\ComfyUI\custom_nodes\Comfyui-Kandinsky-ImageSR-2.0-T8\requirements.txt
```

The bundled official runtime requires Diffusers ≥ 0.41 and recent Transformers and Hugging Face Hub. Use an isolated ComfyUI environment if other nodes pin older dependencies; keep the CUDA PyTorch build that matches your driver.

## Models and workflows

| Model | Capability | Workflow |
| --- | --- | --- |
| New BF16 single file | ×1 / ×2 / ×4, embedded VAE | [Restore at ×1](../example_workflows/Kandinsky-ImageSR-2.0-restore-x1.json) |
| Original 10.42 GB single file | ×2 / ×4 only, embedded VAE | [Original single-file example](../example_workflows/Kandinsky-ImageSR-2.0-single.json) |
| Official Diffusers directory | Scales recorded in its config; the first release has ×2 / ×4 only | [Official-directory example](../example_workflows/Kandinsky-ImageSR-2.0.json) |

Place files or the complete bundle under `ComfyUI/models/diffusion_models/` (or a `diffusion_models` path in `extra_model_paths.yaml`). The node runs offline and never auto-downloads. Restart when replacing file contents under the same name. A model without ×1 cannot be made to restore at ×1 by changing the workflow alone.

### Optional quantized transformer

Put the official [GGUF Q8_0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-GGUF), [INT8 ConvRot](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-INT8-ConvRot), or [W4A8 ConvRot](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-W4A8-ConvRot) file in `ComfyUI/models/diffusion_models/Kandinsky-ImageSR-2.0-quantized/`. Select it in `transformer_weights` and select a matching **new** BF16 model in `model`. The [Q8 example](../example_workflows/Kandinsky-ImageSR-2.0-Q8-x4.json) is prewired for the official GGUF file. The override reads only that base's configuration and VAE, not its BF16 DiT weights. A mismatch is rejected before inference.

To avoid downloading 8 GB for the base, make a config-and-VAE-only folder from the matching official snapshot. The directory is usable with a quantized override, not for BF16 inference:

~~~bash
hf download kandinskylab/Kandinsky-ImageSR-2.0 --revision 44f95143faaac940723baba66e82ad01e8f0cba7 --include model_index.json --include transformer/config.json --include 'vae/*' --local-dir ComfyUI/models/diffusion_models/Kandinsky-ImageSR-2.0-quant-base
~~~

GGUF and Comfy Kitchen are standard dependencies. The speed and VRAM trade-off depend on GPU and CUDA kernels; low disk size does not mean faster execution. On Windows, W4A8 and optional compilation may need a compatible Triton toolchain; the tested combination is linked in [verification](verification.md#optional-compilation). TorchAO FP8, CPU/MPS, multi-GPU and FlashAttention are not included in this node release.

## Controls

| Control | Behavior |
| --- | --- |
| `upscale_factor` | ×1 keeps the original size; ×2 and ×4 multiply both dimensions. |
| `creativity` | Official calibrated levels 0–8; default 4. Try a lower value for higher fidelity to the input. |
| `memory_mode` | `low_vram` offloads DiT blocks to RAM; `full_gpu` places both models on the GPU during inference. Both return weights to RAM at the end. |
| `compile_mode` | Optional: `vae_decoder` or `dit_and_vae_decoder`. The latter requires `full_gpu`. Use `off` (default) without a compatible Inductor/Triton setup, including unsupported Windows builds. The first call compiles kernels. |

Supports RGB `IMAGE` batches. No alpha masks, prompts, or seed. The official 1024-pixel output tiles, overlap, and blend are retained; the stitching canvas grows with the output size and can still require substantial VRAM on large images.

## Repack from the source model

From a Git checkout, run with ComfyUI's Python. Keep about 8.10 GB of additional free space for the new output (10.42 GB for legacy). Both tools leave the original bundle untouched.

```bash
python tools/pack_checkpoint.py /path/to/official-bundle /path/to/Kandinsky-ImageSR-2.0-BF16-x1x2x4-single.safetensors --revision 44f95143faaac940723baba66e82ad01e8f0cba7
```

Use `tools/merge_transformer.py` instead if you want a Diffusers directory with one DiT file and a separate VAE.

## Verification

From a Git checkout:

```bash
python -m unittest discover -s tests -v
python tests/comfy_smoke.py --comfy-root /path/to/ComfyUI --bundle /path/to/Kandinsky-ImageSR-2.0-BF16-x1x2x4-single.safetensors --input /path/to/input.png --outputs /path/to/new-output-dir
```

Set `IMAGESR_CUDA_TEST=1` for the additional small-model parity tests. The smoke test starts an isolated local ComfyUI API and checks every supported scale. See [full-weight verification](verification.md) for the exact results from the published weights.
