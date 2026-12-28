# TrpR 褪黑素口袋设计案例

此案例整合了研究中实际使用的 **v2 可微损失函数**、双态序列反传、候选生成与离散评分，以及 AF3 输入生成和三维验收。

[English](README.md) · [损失函数与 SBP 继承关系](method.md) · [研究结果与全部幻灯片](../../README.zh-CN.md)

## 运行

按照仓库的[安装说明](../../docs/getting-started/install.zh-CN.md)准备 Python 3.12、AF3 和获授权的模型权重。在集群分配的一张至少 32GB 显存的 NVIDIA GPU 上激活环境，从仓库根目录执行。

```bash
python examples/trpr/run.py --check
python examples/trpr/run.py
```

预检查会返回 `ready` 和具体原因。环境就绪后，运行命令会实际进行反传和候选评分。后端固定为原研究使用的 native JAX，10 次 recycle，`num_msa=1024`，使用随包提供的 MSA。发布测试中，24GB 的 RTX 4090 在这套设置下显存不足。请使用至少 32GB 显存的单卡，沿用调度器分配的 GPU 可见性。

默认目录为 `runs/demo-trpr/`，重复运行自动增加数字后缀。`--output` 可以指定新目录，已有目录不会覆盖。`--gradient-only` 仅运行两次 WT 反传检查。配置见 [example.toml](example.toml)。

入口通过公开的 `hl.Task('engine')`、`Task.run` 和 `Task.score` 接口接入原引擎，loss 采用 Python callback。

## 流程和产物

先在固定 WT 下分别计算完整损失与去除序列先验后的梯度，确认所有 10 个位置均有结构梯度，并检验两次梯度差是否符合解析先验梯度。随后每个位置提出一个非 WT 替换，完整评分 10 条单突变，再组合最好的三个单突变，产生三条双突变。WT 单列为对照，13 条候选按完整 loss 排序，默认导出前 4 条。

10 个口袋位置在二聚体 A/B 两条链及 apo/holo 两态之间共享变量。holo 包含两份 CCD `ML1` 褪黑素，评分前按原子名核验配体顺序。原始内部版本为 v2.1，对外沿用演示中的 v2 名称，loss 数学实现保持一致。

| 文件 | 内容 |
| --- | --- |
| `report.md`、`summary.json` | 状态、配置、软件版本和设备 |
| `gradient_check.json`、`gradient.npz` | 两次反传和解析梯度核对 |
| `scores.json`、`ranking.csv` | WT、13 条候选、突变及分项分数 |
| `selected.json`、`sequences.fasta` | 入选序列 |
| `af3_inputs/`、`af3_manifest.json` | 三态 AF3 输入与种子、样本要求 |
| `input_provenance.json` | 原始输入校验值 |

该入口复现最初的 13 条小批量筛选流程。幻灯片中的 84 条来自后续扩展及更大规模 AF3 复核，新运行有独立记录。

## AF3 验收

按[英文说明中的完整命令](README.md#af3-refolding-and-ranking)运行本地 AF3。已准备好 MSA，可设置 `--run_data_pipeline=false`。默认 WT 加 4 条候选，在无配体、色氨酸和褪黑素三种条件下，各用 3 个种子、每种子 5 个模型，共 225 个模型。

```bash
python examples/trpr/refold.py evaluate runs/demo-trpr \
  --predictions runs/demo-trpr/af3_predictions
```

验收会核对序列、链及全部样本，对齐二聚体核心，处理两条链的对称性，再计算转角、投影 q 和原研究的三维误差。生成总体与逐种子指标，按三维误差升序排名。晶体结构用于确定对齐框架，目标运动来自同批 WT 的 AF3 apo/Trp 预测。DNA 亲和力和报告系统功能需要另行验证。

[验证记录](verification.md)明确区分软件测试、历史 GPU 证据与本次运行情况。AF3 衍生输出适用[使用条款](TERMS_OF_USE.md)及[声明](Legally%20Binding%20Terms%20of%20Use.txt)。
