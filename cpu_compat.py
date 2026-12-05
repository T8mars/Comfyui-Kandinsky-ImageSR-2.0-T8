"""Optional CPU fallback when BF16 dense kernels are emulated in software."""

import torch
from torch.utils._python_dispatch import TorchDispatchMode


class Bf16CpuCompatibility(TorchDispatchMode):
    """Use float32 arithmetic locally for BF16 dense CPU ops, returning BF16.

    This preserves the upstream BF16 pipeline and its baked tables, but not a
    bit-exact result across different accumulation kernels. It is opt-in and
    never applies to CUDA, attention dispatch selection or the state file.
    """

    _eligible = {
        torch.ops.aten.mm.default: (0, 1),
        torch.ops.aten.bmm.default: (0, 1),
        torch.ops.aten.addmm.default: (1, 2),
        torch.ops.aten.convolution.default: (0, 1),
    }

    def __init__(self):
        super().__init__()
        self.converted = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        operands = self._eligible.get(func)
        if operands is not None and all(
            i < len(args) and isinstance(args[i], torch.Tensor)
            and args[i].device.type == "cpu" and args[i].dtype == torch.bfloat16
            for i in operands
        ):
            def convert(value):
                if isinstance(value, torch.Tensor) and value.device.type == "cpu" and value.dtype == torch.bfloat16:
                    return value.to(dtype=torch.float32)
                return value
            with torch.autocast(device_type="cpu", enabled=False):
                result = func(*map(convert, args), **{k: convert(v) for k, v in kwargs.items()})
                self.converted += 1
                return result.to(dtype=torch.bfloat16)
        return func(*args, **kwargs)
