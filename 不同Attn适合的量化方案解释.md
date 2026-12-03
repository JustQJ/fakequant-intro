# 不同 Attn 适合的量化方案解释

**C** 指 KV cache 的存储位宽，**A** 指两次 Attention 矩阵乘的输入位宽。全量化看的是 Q、K、P、V，softmax 和累加仍可保留高精度。[Attention 基本公式](伪量化介绍.md#5-attn-结构常见的量化要求)

## 方案对照

DSA 以 DeepSeek-V4 的 SharedKV 为例，MLA 以 DeepSeek-V2/V3 的稠密 decode 为例。**不适用**指现有布局和算子无法直接接入，**可设计**指需要适配读写或计算算子。

| 方案 | GQA | DSA（V4 SharedKV） | MLA（稠密 decode） |
| --- | --- | --- | --- |
| **C4A4 · MXFP4 全量化** | 有原生算子 | 现有算子无法直用，[可按特征组把 scale 并到 P] | 现有算子无法直用，有 AscMLA 混精参考 |
| **C4A4 · HiF4 全量化** | 有混精算子，[P 用 MXFP8](/Users/tangpeng/Desktop/ops-transformer/attention/quant_flash_attn/op_kernel/arch92/quant_flash_attn_block_cube_hifp4.h) | 不适用，稀疏 PV 要重建多级 scale | 不适用，latent 的 PV 要重建多级 scale |
| **C8A8 · MXFP8 全量化** | 有原生算子 | 原 KV 分组无法直用于 PV | 原 latent 分组无法直用于 PV |
| **C8A8 · HiF8 全量化** | 有原生算子 | **有原生算子** | 有 decode 算子，RoPE 保留 BF16 |
| **C4A8 · FP4 + HiF8** | 可设计 | **已有伪量化示例** | 可设计，先量化内容 latent |
| **C4A16 · FP4** | 可设计 | 可设计 | 可设计 |
| **C4A16 · MXFP4** | 有原生算子 | 可设计 | 可设计 |
| **C4A16 · HiF4** | 有原生算子 | 可设计 | 可设计 |

## DSA 和 MLA 为什么按普通方案不支持 全量化MXFP4/HIF4/MXFP8 方案，但是支持HIF8

主要原因就是DSA和MLA的 `QK^T` 和 `PV` 中的K和V使用同一个数据，但是在两个地方的规范方向不同。对`QK^T`来说，K的mxfp4量化需要在dim维度分组求scale，而对 `PV` 来说，V的mxfp4量化则需要在token维度分组求scale。 但是HIF8因为不用分组求scale，所以没有这个问题。

![SharedKV 分组示意。QK 横取第 41 条记录并复用同一个 scale，PV 竖取第 5、41、137 条记录的 d0，各自带原组 scale。](images/dsa-sharedkv-quant-groups.png)

图中是 **MX 的 32 元素组**示例。PV 跨行取到的值各自带着原组 scale。如果把 scale 留在 V 侧，就得按序列维重新分组。把 scale 并到 P 后，可以复用图中的原 V 编码。[OCP MX 格式规范](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf/)

- **GQA** 的 K、V 分开存，可以在写缓存时就把 K 按特征维打包、V 按序列维打包。[GQA MXFP4 数据布局](https://github.com/JustQJ/gqa-c4a4-kernel/blob/187b06a1ec80fb28fe7601a5abc81b44d4344b05/attention/quant_flash_attn/docs/c4a4-api-softmax-fp32.md)
- **V4 DSA** 的 K 和 V 是同一份向量。MXFP4、MXFP8 有图中的分组问题，HiF4 还要重建 64 元素组内的多级 scale。**HiF8 按元素编码**，两路 KV 各用自己的 per-tensor scale，读出后同一向量就能同时供 HiF8 QK 和 PV 使用。[HiF4 格式](https://hifloat.gccorg.com/docs/en/hifloat4/white_paper/hifloat4_format_for_language_model_inference.html) · [DSA 原生 HiF8 算子](https://gitcode.com/cann/ops-transformer/tree/master/experimental/attention/quant_sparse_flash_mla)
- **MLA** 的 QK 和 PV 也复用同一份内容 latent，因此块格式仍有两个归约方向的问题。用 HiF8 时可以让内容 latent 走低精度，RoPE 则沿用单独的 BF16 路径。[MLA 结构](https://arxiv.org/html/2405.04434) · [FIA V5 的 MLA decode 支持](/Users/tangpeng/Desktop/ops-transformer/attention/fused_infer_attention_score/docs/aclnnFusedInferAttentionScoreV5.md)

## DSA/MLA 支持 全量化 MXFP4 的方案

SharedKV 仍按特征维存 **MXFP4，每 32 个元素一个 E8M0 scale**。第 $t$ 条选中记录、第 $g$ 个特征组的 scale 为 $s_{t,g}$，FP4 编码对应的值为 $Z_{t,g}$。把 scale 乘到 P 上，就得到这一组的 PV 累加式。

$$
\sum_t P_t\,(s_{t,g}Z_{t,g}) = \sum_t \underbrace{(P_t s_{t,g})}_{P_t^{(g)}}\,Z_{t,g}
$$

![DSA MXFP4 数据流。QK 使用缓存里的原 scale。Vector 将 KV scale 乘到 P 上再量化。Cube 做 PV 时直接使用原 FP4 编码，V 侧 scale 填 1，P 使用自己的新 scale。](images/dsa-mxfp4-scale-to-p.png)

1. **QK** 按原来的 MXFP4 分组读取 Q 和 K，用缓存中的 scale 打分。
2. **Vector** 对每个特征组计算 $P_t^{(g)}=P_t s_{t,g}$，再沿序列维每 32 个位置把它量化成 MXFP4。softmax 分母沿用乘 scale 前的指数权重。
3. **Cube** 用本组的 MXFP4 P 乘缓存里的原 FP4 编码。PV 使用 P 自己的 E8M0 scale，V 侧的 scale 填 **1**。

512 维全部使用 MXFP4 时，通常要生成 16 份 P，每份计算 32 列输出。PV 的乘加总量相同，额外开销来自 P 量化、打包和更窄的 PV tile。上面的等式在 P 重新量化前成立，FP4 P 的误差与实际性能待验证。

**问题就是vector会增加P的计算。**

- **SnapMLA** 的 FP8 latent 每个 token 只有一个 V scale。它把这个 scale 乘到 P 上，再对 P 做块级动态 FP8 量化，所以一份 P 就能覆盖全部输出特征。DSA 保留逐特征组 scale 时，要把这一步扩展到各个特征组。[SnapMLA §3.2](https://arxiv.org/html/2602.10718#S3.SS2)
- **AscMLA** 在写入时先用每 token 一个 V scale 生成共享 FP4 编码，再固定编码，为 K 每 16 个特征拟合一个 E4M3 scale。这样所有特征共用一份吸收了 V scale 的 P。论文的 PV 使用 **MXFP8 P × MXFP4 V**。[AscMLA §III-B、§III-C](https://arxiv.org/html/2611.26106v1#S3)

## C4A8 和 C4A16 怎么接

- **C4A8**。KV 按特征维存 FP4，读出后转为 HiF8。Q、P 和读出的 KV 用 HiF8 做矩阵乘。本项目的 DSA 示例用 packed MXFP8 cache 和 BF16 矩阵乘模拟这条路径的舍入误差。[DSA C4A8 示例](伪量化介绍.md#6-deepseekv4-的-dsa-的-c4a8-量化穿刺示例)
- **C4A16**。KV 按 FP4、MXFP4 或 HiF4 的规则存，也按原分组读出并解码，供 16 bit 或相容的混精算子使用。Q、P 保持 16 bit 计算口径。[MXFP4 / HiF4 原生模式](/Users/tangpeng/Desktop/ops-transformer/attention/mixed_quant_flash_attn/op_host/mqfa_fa_tiling_info.h)
