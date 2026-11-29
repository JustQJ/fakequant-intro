# 伪量化穿刺入门

伪量化通过在推理过程中模拟低精度舍入，测量量化误差对模型精度的影响。本仓库以 DeepSeek-V4-Flash 的 DSA C4A8 方案为例，介绍如何选择量化位置和数据格式、在 vLLM-Ascend 中插入伪量化函数，以及用 AISBench 对比原始配置和伪量化配置的 GPQA 精度。

## 仓库资料

- [伪量化入门指南](伪量化介绍.md) 讲解量化粒度、scale、Attention 量化位置，以及 DSA C4A8 的接入和评测流程。
- [伪量化函数实现](fakequant-imp.md) 汇总 Per-Group FP4/FP8、MXFP4/MXFP8、HiF4/HiF8 和 NVFP4 的数值规则与实现示例。
- [伪量化介绍演示文稿](伪量化介绍.pptx) 可下载用于分享，涵盖量化格式、伪量化流程和 DSA C4A8 示例。
