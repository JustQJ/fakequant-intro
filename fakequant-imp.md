# 伪量化函数常见实现

每节的 Python 代码块可以单独复制运行。输入 `x` 为非空、只含有限值的 BF16 或 FP32 张量，输出保留输入的形状、dtype 和设备。分组函数沿最后一维切块，最后一组补零，反量化后裁回原长度。

| 格式 | 调用 | scale 规则 |
| --- | --- | --- |
| Per-Group FP8 | `fake_quant_fp8(x, 32)` | E4M3FN 元素，每组动态 BF16 scale。 |
| MXFP8 | `fake_quant_mxfp8(x)` | 每 32 个元素共用 E8M0 scale。 |
| HiF8 | `fake_quant_hif8(x, scale=8.0)` | 固定 per-tensor scale。 |
| Per-Group FP4 | `fake_quant_fp4(x, 32)` | 默认每组动态 BF16 scale，按 C7 求 scale。 |
| MXFP4 | `fake_quant_mxfp4(x)` | E2M1 元素，每 32 个元素共用 E8M0 scale。 |
| HiF4 | `fake_quant_hif4(x)` | 每 64 个元素共享 E6M2 基础 scale 和两级局部缩放。 |
| NVFP4 | `fake_quant_nvfp4(x)` | FP32 全局 scale，每 16 个元素共用 E4M3FN scale。 |

## Per-Group FP8

元素固定使用 E4M3FN，最大有限值为 448。每组用 `amax / 448` 求 scale，再转换到指定的存储 dtype。归一化和反量化都使用舍入后的 scale。归一化后先裁到 `[-448, 448]`，再转换为 `torch.float8_e4m3fn` 完成元素舍入。

```python
import torch
import torch.nn.functional as F


def fake_quant_fp8(x, group_size=32, *, scale_dtype=torch.bfloat16):
    if group_size <= 0:
        raise ValueError("group_size must be positive")

    pad = (-x.shape[-1]) % group_size
    blocks = F.pad(x.float(), (0, pad)).unflatten(-1, (-1, group_size))
    bound = torch.finfo(torch.float8_e4m3fn).max
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    scale_info = torch.finfo(scale_dtype)
    scale_min = 2.0**-9 if scale_dtype == torch.float8_e4m3fn else scale_info.tiny
    scale = (amax / bound).clamp(scale_min, scale_info.max).to(scale_dtype).float()

    quantized = (blocks / scale).clamp(-bound, bound).to(torch.float8_e4m3fn).float()
    restored = quantized * scale
    return restored.flatten(-2)[..., :x.shape[-1]].to(x.dtype)
```

## MXFP8

每 32 个元素共享一个 E8M0 scale。按 OCP MX v1.0 §6.3，scale 取组内最大幅值所处的 2 的幂，除以元素格式支持的最大 2 的幂。例如 E4M3FN 的最大有限值为 448，公式里用 256。scale 指数裁到 `[-127, 127]`，全零组取 scale 1。[OCP MX v1.0 §5.4、§6.3](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf/)

```python
import math

import torch
import torch.nn.functional as F


def fake_quant_mxfp8(x, *, fp8_dtype=torch.float8_e4m3fn):
    if fp8_dtype not in (torch.float8_e4m3fn, torch.float8_e5m2):
        raise ValueError("fp8_dtype must be E4M3FN or E5M2")

    pad = (-x.shape[-1]) % 32
    blocks = F.pad(x.float(), (0, pad)).unflatten(-1, (-1, 32))
    bound = torch.finfo(fp8_dtype).max
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    _, exponent = torch.frexp(amax)
    element_exp = math.frexp(bound)[1] - 1
    scale_exp = (exponent - 1 - element_exp).clamp(-127, 127)
    scale = torch.where(amax > 0, torch.exp2(scale_exp.float()), 1.0)

    quantized = (blocks / scale).clamp(-bound, bound).to(fp8_dtype).float()
    restored = quantized * scale
    return restored.flatten(-2)[..., :x.shape[-1]].to(x.dtype)
```

## HiF8

HiF8 的步长由指数决定。`|e| ≤ 3`、`4 ≤ |e| ≤ 7`、`8 ≤ |e| ≤ 15` 分别保留 3、2、1 位尾数。指数 −22 到 −16 的 DML 区间只保留 2 的幂。这里用固定 per-tensor scale，中点远离零舍入，并将归一化幅值饱和到 32768。例如归一化后的 `2**-23` 恰好位于 0 和最小非零幅值 `2**-22` 的中间，输出取后者。[HiFloat8 白皮书](https://arxiv.org/html/2409.16626v1)

```python
import math

import torch


def fake_quant_hif8(x, scale=8.0):
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be finite and positive")
    normalized = x.float() / scale
    magnitude = normalized.abs()
    safe = torch.where(magnitude == 0, 1.0, magnitude)
    exponent = torch.floor(torch.log2(safe)).clamp(-22, 15)
    abs_exp = exponent.abs()
    bits = torch.where(abs_exp <= 3, 3.0,
                       torch.where(abs_exp <= 7, 2.0,
                                   torch.where(abs_exp <= 15, 1.0, 0.0)))
    step = torch.exp2(exponent - bits)
    rounded = (torch.floor(magnitude / step + 0.5) * step).clamp(max=32768.0)
    return (normalized.sign() * rounded * scale).to(x.dtype)
```

## Per-Group FP4

E2M1 的有限幅值为 `0, 0.5, 1, 1.5, 2, 3, 4, 6`。默认 C7 先在输入 dtype 上算 `amax / 7`，再将 scale 存为 BF16。归一化后的元素取最近的 E2M1 值，中点远离零，最大幅值为 6。例如输入 `[[7.0, 3.1, -0.8]]` 时 scale 为 1，输出为 `[[6.0, 3.0, -1.0]]`。用 E4M3FN 存 scale 时，转换前裁到 `[2**-9, 448]`。

```python
import math

import torch
import torch.nn.functional as F


def fake_quant_fp4(x, group_size=32, *, scale_dtype=torch.bfloat16, scale_max=7.0):
    if group_size <= 0:
        raise ValueError("group_size must be positive")
    if not math.isfinite(scale_max) or scale_max <= 0:
        raise ValueError("scale_max must be finite and positive")

    pad = (-x.shape[-1]) % group_size
    blocks = F.pad(x, (0, pad)).unflatten(-1, (-1, group_size))
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    scale_info = torch.finfo(scale_dtype)
    scale_min = (2.0**-9 if scale_dtype == torch.float8_e4m3fn
                 else max(scale_info.tiny, 1e-12))
    scale = (amax / scale_max).float().clamp(scale_min, scale_info.max)
    scale = scale.to(scale_dtype).float()

    normalized = blocks.float() / scale
    magnitude = normalized.abs().clamp(max=6.0)
    _, exponent = torch.frexp(magnitude)
    step = torch.exp2((exponent - 1).clamp(min=0).float() - 1)
    rounded = torch.floor(magnitude / step + 0.5) * step
    restored = normalized.sign() * rounded.clamp(max=6.0) * scale
    return restored.flatten(-2)[..., :x.shape[-1]].to(x.dtype)
```

## MXFP4

每 32 个元素共享一个 E8M0 scale。E2M1 支持的最大 2 的幂为 4，scale 指数取组内最大幅值的指数减 2，再裁到 `[-127, 127]`。全零组取 scale 1。E2M1 元素在中点按 ties-to-even 舍入。例如归一化后的 0.25 舍入到 0。[OCP MX v1.0 §5.3、§5.4、§6.3](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf/)

```python
import torch
import torch.nn.functional as F


def fake_quant_mxfp4(x):
    pad = (-x.shape[-1]) % 32
    blocks = F.pad(x.float(), (0, pad)).unflatten(-1, (-1, 32))
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    _, exponent = torch.frexp(amax)
    scale_exp = (exponent - 1 - 2).clamp(-127, 127)
    scale = torch.where(amax > 0, torch.exp2(scale_exp.float()), 1.0)

    normalized = blocks / scale
    magnitude = normalized.abs().clamp(max=6.0)
    _, exponent = torch.frexp(magnitude)
    step = torch.exp2((exponent - 1).clamp(min=0).float() - 1)
    rounded = torch.round(magnitude / step) * step
    restored = normalized.sign() * rounded.clamp(max=6.0) * scale
    return restored.flatten(-2)[..., :x.shape[-1]].to(x.dtype)
```

## HiF4

把每 64 个特征拆成 `[8, 2, 4]`。先用这 64 个值的 `amax/7` 求基础 scale，再把它舍入到 unsigned E6M2。每 8 个值合用一档局部倍率，每 4 个值再合用一档，倍率各是 1 或 2。S1P2 元素按 0.25 步长舍入，幅值最多 1.75，因此最大局部幅值是 `2 × 2 × 1.75 = 7`。

两级局部倍率的阈值分别为 4 和 2。示例模拟 BF16 的乘法结果、E6M2 舍入和 BF16 倒数。E6M2 基础 scale 裁到 `[2**-48, 1.5 * 2**15]`，全零组也有正 scale。[HiFloat4 白皮书](https://hifloat.gccorg.com/docs/en/hifloat4/white_paper/hifloat4_format_for_language_model_inference.html)

```python
import torch
import torch.nn.functional as F


def fake_quant_hif4(x):
    pad = (-x.shape[-1]) % 64
    blocks = F.pad(x.float(), (0, pad)).unflatten(-1, (-1, 64))
    blocks = blocks.unflatten(-1, (8, 2, 4))
    peak4 = blocks.abs().amax(dim=-1, keepdim=True)
    peak8 = peak4.amax(dim=-2, keepdim=True)
    peak64 = peak8.amax(dim=-3, keepdim=True)

    # 模拟 BF16 下使用 1/7 倒数乘法。
    div7 = torch.full_like(peak64, 1.0 / 7, dtype=torch.bfloat16).float()
    base = (peak64 * div7).to(torch.bfloat16).float()
    base = base.clamp(2.0**-48, 1.5 * 2.0**15)
    _, exponent = torch.frexp(base)
    step = torch.exp2(exponent.float() - 3)
    base = (torch.round(base / step) * step).clamp(max=1.5 * 2.0**15)
    reciprocal = base.reciprocal().to(torch.bfloat16).float()

    scale8 = torch.where(peak8 * reciprocal >= 4.0, 2.0, 1.0)
    scale4 = torch.where(peak4 * reciprocal / scale8 >= 2.0, 2.0, 1.0)
    units = blocks.abs() * reciprocal / scale8 / scale4 * 4.0
    mantissa = torch.floor(units + 0.5).clamp(max=7.0) * 0.25
    restored = blocks.sign() * mantissa * base * scale8 * scale4
    return restored.flatten(-4)[..., :x.shape[-1]].to(x.dtype)
```

## NVFP4

先用整张量的 `amax / (6 × 448)` 求 FP32 全局 scale，再用全局归一化后的数据求每 16 个元素的 E4M3FN scale。将元素舍入到 E2M1，最后依次乘回组 scale 和全局 scale。[NVIDIA NVFP4 格式与缩放](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)

```python
import torch
import torch.nn.functional as F


def fake_quant_nvfp4(x):
    xf = x.float()
    global_scale = (xf.abs().amax() / (6.0 * 448.0)).clamp(
        min=torch.finfo(torch.float32).tiny
    )
    pad = (-x.shape[-1]) % 16
    blocks = F.pad(xf / global_scale, (0, pad)).unflatten(-1, (-1, 16))
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    scale = (amax / 6.0).clamp(2.0**-9, 448.0).to(torch.float8_e4m3fn).float()

    normalized = blocks / scale
    magnitude = normalized.abs().clamp(max=6.0)
    _, exponent = torch.frexp(magnitude)
    step = torch.exp2((exponent - 1).clamp(min=0).float() - 1)
    rounded = torch.round(magnitude / step) * step
    restored = normalized.sign() * rounded.clamp(max=6.0) * scale * global_scale
    return restored.flatten(-2)[..., :x.shape[-1]].to(x.dtype)
```
