# 一条命令运行 TrpR 褪黑素传感器案例

[English](README.md) · [完整演示](../../README.zh-CN.md#完整演示) · [损失与几何公式](method.md) · [验证记录](verification.md) · [历史数据](../../case-studies/trpr/study.zh-CN.md)

在仓库根目录运行 [pipeline.py](pipeline.py)，即可从亲本设计一直跑到 DNA 共折叠和汇总。首次使用先完成下方的环境配置。

```bash
python3.12 examples/trpr/pipeline.py
```

程序使用天然 TrpR 模板和空的外部 MSA。仓库提供 [WT 校准数据](data/provenance.json)、模板和 [1TRO 操纵序列](data/operator.json)。新的排名来自本次运行的预测，演示中的 37 条产物和 TRP-L20 均为历史结果。

## 首次配置

在 Linux x86-64 上准备 Python 3.12、uv 和一张已分配的 NVIDIA GPU。若使用集群，请在计算节点上执行，仅让进程看到分配的那张卡。程序继承调度器的设备设置，不负责申请资源。原研究的设计阶段在 32 GB RTX 5090 上完成，24 GB RTX 4090 在 WT 评分时曾显存不足。

1. 按 [Hallucination Lab 安装指南](../../docs/getting-started/install.zh-CN.md)准备支持 GPU 的 Python 3.12 环境。另备可独立运行的 [AlphaFold 3 v3.0.3](https://github.com/google-deepmind/alphafold3/blob/v3.0.3/run_alphafold.py) 和已获授权的 `af3.bin`。两者使用同一份参数。该案例跳过 MSA 数据库检索。
2. 在单独的 Python 环境中安装 [LASErMPNN e70f2c6](https://github.com/polizzilab/LASErMPNN/tree/e70f2c6d765416f7e29d51bfd6d4e08496438878) 的依赖，以及 Biopython 和 RDKit。目录名须为 `LASErMPNN`，目录中应有 `model_weights/laser_weights_0p1A_nothing_heldout.pt`。逆折叠和几何分析在 CPU 运行。
3. 将示例路径改为本机路径。已有本仓库的读者可从第三行开始。仓库不附带模型权重。

```bash
git clone https://github.com/MinatoooKira/Hallucination-Lab.git
cd Hallucination-Lab
HL_AF3_ENV=/path/to/af3_venv HL_WEIGHTS_PATH=/path/to/models/af3.bin bash install.sh
cp examples/trpr/runtime.example.toml examples/trpr/runtime.local.toml
```

编辑 `examples/trpr/runtime.local.toml` 中的六项。[配置样例](runtime.example.toml)中的相对路径以配置文件所在目录为准。本地配置已加入 Git 忽略列表。

| 配置项 | 指向 |
| --- | --- |
| `hl_python` | Hallucination Lab 的 Python，按上述方式安装可保留默认值 |
| `af3_python` | 能运行 AF3 的 Python |
| `af3_runner` | AF3 的 `run_alphafold.py` 文件 |
| `af3_model_dir` | 存放 `af3.bin` 的目录 |
| `laser_python` | 安装了 LASErMPNN 依赖的 Python |
| `laser_root` | 上述 `LASErMPNN` 源码目录 |

```bash
python3.12 examples/trpr/pipeline.py --check
```

预检会核对文件与部分校验和、各环境的导入、AF3 输入版本与命令参数、Hallucination Lab 就绪状态和 GPU 可见性。正常启动会自动预检。通过预检后，运行页首命令，无需手动切换环境。预检不执行模型推理，也不测试峰值显存。

## 运行过程

| 阶段 | 工作 |
| --- | --- |
| 1. 设计 | 使用[双态损失](loss.py)和 WT 对照生成 13 个亲本 |
| 2. 亲本复折叠 | AF3 预测 WT 与各亲本的无配体、L-色氨酸和褪黑素三态 |
| 3. 逆折叠 | 对所有亲本执行[双态 LASErMPNN](inverse/run.py)，记录抽样并去重 |
| 4. 产物复折叠 | 对 WT 和全部不同的最终产物重新预测三态 |
| 5. 几何排名 | 以本次 WT 从无配体到结合 L-色氨酸的预测运动为参照，按三维误差升序排列 |
| 6. DNA 共折叠 | 取前六名，不足六条则全取。WT 比较有无 L-色氨酸，产物比较有无褪黑素。两态都含 DNA，各用 12 个种子，每种子 5 个模型 |
| 7. 汇总 | [计算](dna_scores.py)四组蛋白与 DNA 链对的双向 ipTM 均值。每种子分别取两态中位数，按 12 个配对差值的均值从高到低排列 |

## 进度和恢复

```bash
python3.12 examples/trpr/pipeline.py --status
python3.12 examples/trpr/pipeline.py --resume
```

默认输出到 `runs/trpr/`。另开一轮请使用新的 `--output` 目录。采用自定义目录时，查询和恢复也要传入相同的 `--output`。可用 `--config` 指定另一份配置文件。

`--status` 读取最近一次状态记录。AF3 运行中的 `ranking_files` 仅统计已写出的排名文件。恢复时先检查已完成阶段的文件和运行标识，再对中断阶段的 AF3 任务逐项校验，保留完整任务并重算缺失或损坏的任务。其他中断阶段从该阶段开头重跑。未完成的旧文件移入 `interrupted/`。已完成阶段的数据若被修改，程序会拒绝混用。

## 去哪里看结果

| `runs/trpr/` 下的文件 | 内容 |
| --- | --- |
| `results/summary.json` | 产物数、几何第一名、DNA 平均增幅第一名和 WT 对照 |
| `results/geometry.csv`、`inverse/products.json` | 全部产物的几何排名及对应序列 |
| `results/comparison.csv`、`results/wt.csv` | DNA 配对增幅排名和 WT 基线 |
| `results/paired.csv`、`results/leading-pairs.csv` | 全部逐种子差值，以及 WT 和增幅第一名的配对数据 |
| `results/models.csv`、`dna_af3/` | 逐模型链对分数及 AF3 原始结果 |

ipTM 表示界面预测置信度。两态的模板与配体同时变化，增幅无法单独归因于配体，也不能据此换算 DNA 亲和力。

只想检查历史图表时，可在克隆目录运行 `python3.12 examples/trpr/pipeline.py --verify-archive`，仅需 Python 标准库。新版入口已用历史模型回放验证，尚未从全新克隆重新完成 GPU 推理。详细范围见[验证记录](verification.md)。

AlphaFold 3 输出适用[使用条款](TERMS_OF_USE.md)与[声明](Legally%20Binding%20Terms%20of%20Use.txt)。模型论文见 [Abramson 等，2024](https://doi.org/10.1038/s41586-024-07487-w)。
