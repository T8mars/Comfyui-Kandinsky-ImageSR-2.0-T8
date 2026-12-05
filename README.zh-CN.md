# Kandinsky ImageSR 2.0 · ComfyUI（T8star）

[English](README.md) · **简体中文**

基于 [Kandinsky Lab 官方管道](https://github.com/kandinskylab/kandinsky-image-sr)，支持 **×1 原尺寸修复**及 **×2 / ×4 超分**。新版 BF16 单体无损打包 DiT、FLUX VAE 和配置。原 ×2/×4 单体及旧工作流仍可使用。

## v1.2.0 更新

- 新增可选的 TorchAO FP8、FlashAttention 2、VAE 编码器编译和 VAE 自动调优。
- 新增离线 CPU 命令行推理，可用原有 BF16 单体；这不是 ComfyUI 的 CPU 节点。
- 双 GPU 切片是实验功能，尚未在实体双卡环境验证。不包含 FlashAttention 3。

## 安装与使用

1. 在 Manager 搜索 [kandinsky-imagesr-2-t8](https://registry.comfy.org/nodes/kandinsky-imagesr-2-t8)（发布者 `t8star`），版本激活后可安装。也可克隆到 `ComfyUI/custom_nodes/`，用启动 ComfyUI 的 Python 安装 `requirements.txt`。发布包自带固定版本的上游运行时代码，依赖清单不含 Git URL。
2. 下载新版 [BF16 ×1/×2/×4 单体](https://huggingface.co/t8star/Kandinsky-ImageSR-2.0-Comfy/resolve/main/Kandinsky-ImageSR-2.0-BF16-x1x2x4-single.safetensors)，放入 `ComfyUI/models/diffusion_models/`。
3. 重启后导入 [×1 原尺寸修复工作流](example_workflows/Kandinsky-ImageSR-2.0-restore-x1.json)，选图运行 **Kandinsky ImageSR 2.0 Upscale**。不用通用 `Load Checkpoint`。

新版 ×1 在创意等级 4 时默认强度 `t=0.05`。需 Python ≥ 3.10、CUDA PyTorch ≥ 2.6 和支持原生 BF16 的 NVIDIA 显卡。[用法、模型目录、加速和 CPU 命令](docs/usage.md) · [验证记录](docs/verification.md)。

## 许可

独立社区适配，节点为 [MIT](LICENSE)。[随包运行时来源](_upstream/SOURCE.json) · [模型卡与模型组件许可](https://huggingface.co/t8star/Kandinsky-ImageSR-2.0-Comfy)。

## T8star 链接

[B站](https://space.bilibili.com/385085361) · [YouTube](https://www.youtube.com/@T8star-Aix/) · [API（推广）](https://www.zzai.app/sign-up?aff=5f4w) · [免费画廊](https://www.openzhenzhen.com) · [在线 AI 应用（邀请）](https://www.runninghub.ai/zh-cn/user-center/1907375370302308353/userPost?inviteCode=rh-v1121) · [ComfyUI 整合包](https://pan.quark.cn/s/264edb7e36bd) · [Hugging Face](https://huggingface.co/t8star)
