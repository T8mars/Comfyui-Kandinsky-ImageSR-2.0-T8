# Kandinsky ImageSR 2.0 · ComfyUI（T8star）

[English](README.md) · **简体中文**

基于 [Kandinsky Lab 官方推理管道](https://github.com/kandinskylab/kandinsky-image-sr) 的 **×2 / ×4 图像超分节点**。单体模型包含原版 DiT、FLUX VAE 和推理配置，没有量化，不需要单独的 VAE 或文本编码器。

## 安装与使用

1. 在 **ComfyUI Manager** 搜索 `kandinsky-imagesr-2-t8`（发布者 `t8star`），安装并重启。也可克隆到 `ComfyUI/custom_nodes/`，用启动 ComfyUI 的 Python 执行 `python -m pip install -r requirements.txt`（在节点目录运行）。依赖通过 Git 固定到官方管道的已验证提交。
2. 下载 [Kandinsky-ImageSR-2.0-single.safetensors（10.42 GB）](https://huggingface.co/t8star/Kandinsky-ImageSR-2.0-Comfy/resolve/main/Kandinsky-ImageSR-2.0-single.safetensors)，放入 `ComfyUI/models/diffusion_models/`。
3. 导入[示例工作流](example_workflows/Kandinsky-ImageSR-2.0-single.json)，在 `Load Image` 选择图片，运行 **Kandinsky ImageSR 2.0 Upscale**。不使用通用 `Load Checkpoint`。

需要 Python ≥ 3.10、支持 CUDA 的 PyTorch ≥ 2.6，以及支持原生 BF16 的 NVIDIA 显卡。默认 `low_vram` 按块卸载 DiT；`creativity` 为 0–8，默认 4。原始官方分片目录也支持，见[完整使用与复测说明](docs/usage.md)。

## 验证与许可

在 RTX 4060 Ti 16 GB 上用完整权重测试，**×2 与 ×4 的输出均与官方分片版逐像素一致**。[验证记录](docs/verification.md) · [Hugging Face 模型卡](https://huggingface.co/t8star/Kandinsky-ImageSR-2.0-Comfy)。节点代码为 [MIT](LICENSE)；DiT 为 MIT，随模型打包的 FLUX VAE 为 Apache-2.0。此项目为社区适配，非官方发布。

## T8star 链接

[B站](https://space.bilibili.com/385085361) · [YouTube](https://www.youtube.com/@T8star-Aix/) · [API（推广）](https://www.zzai.app/sign-up?aff=5f4w) · [免费画廊](https://www.openzhenzhen.com) · [在线 AI 应用（邀请）](https://www.runninghub.ai/zh-cn/user-center/1907375370302308353/userPost?inviteCode=rh-v1121) · [ComfyUI 整合包](https://pan.quark.cn/s/264edb7e36bd) · [Hugging Face](https://huggingface.co/t8star)
