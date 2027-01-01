# TrpR 褪黑素传感设计案例

[English](README.md) · [10 页演示](../../README.zh-CN.md#完整演示) · [公式](method.md) · [验证记录](verification.md) · [研究结果](../../case-studies/trpr/study.zh-CN.md)

本例对应 37 条最终设计。所有阶段都使用天然结构模板，外部配对和非配对 MSA 为空。无配体使用 3WRP，加入 L-色氨酸或褪黑素时使用 1WRP。目标运动来自相同设置下的野生型预测。

只想核对图表时，在仓库根目录运行以下命令即可。它只需要 Python 标准库。

```bash
python case-studies/trpr/check_figures.py
```

## 计算流程

1. **野生型校准与亲本设计。** [校准参考](data/provenance.json)已随仓库提供。在具备授权 AF3 参数的 [Hallucination Lab 环境](../../docs/getting-started/install.md)运行 `python examples/trpr/run.py --check`。确认 `ready` 为真后运行 `python examples/trpr/run.py --output runs/trpr/designed`。这一步导出野生型和全部 13 个亲本的 42 份输入。原计算使用 32 GB RTX 5090，24 GB RTX 4090 在野生型评分时显存不足。
2. **前置复折叠。** AF3 读取 `designed/af3_inputs`，输出到 `precursor_af3`。3 个状态各取 3 个种子，每个种子生成 5 个样本，共 630 个模型。各状态的蛋白模板和空 MSA 均写入输入文件。
3. **双态逆折叠。** 在包含 Biopython 和 RDKit 的 [LASErMPNN 指定版本](https://github.com/polizzilab/LASErMPNN/tree/e70f2c6d765416f7e29d51bfd6d4e08496438878)环境中，将 `LASERMPNN_ROOT` 指向名为 `LASErMPNN` 的源码目录，使用该项目提供的权重。运行 `python examples/trpr/inverse/run.py runs/trpr --lasermpnn "$LASERMPNN_ROOT"`。原计算在 CPU 上完成 76 次解码，得到 37 条不同产物。已有解码结果可追加 `--verify-only` 进行只读核验。
4. **最终复折叠与排名。** AF3 读取 `inverse/af3_inputs`，输出到 `final_af3`。运行 `python examples/trpr/refold.py evaluate runs/trpr/inverse --predictions runs/trpr/final_af3`。原计算含野生型共 1,710 个模型。三维误差排名写入 `runs/trpr/inverse/af3_evaluation/ranking.csv`。

两次 AF3 运行的完整参数见[英文操作说明](README.md#reproduce-the-study-stages)。原研究复用了野生型的三组模型。说明中的独立运行方案会在两个阶段各生成一次野生型对照。仓库不含模型权重或原始预测结构。

[DNA 共折叠评分](dna_scores.py)单独分析前六名和野生型，使用 12 个种子。图表核对直接读取已归档的链对分数，不需要启动 AF3。

AF3 衍生输出适用[输出使用条款](TERMS_OF_USE.md)和[声明](Legally%20Binding%20Terms%20of%20Use.txt)。模型论文见 [Abramson 等，2024](https://doi.org/10.1038/s41586-024-07487-w)。
