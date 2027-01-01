<h1 align="center">改造转录因子，探索通用小分子传感</h1>

<p align="center"><a href="#完整演示">全部 10 页</a> · <a href="case-studies/trpr/study.zh-CN.md">研究与数据</a> · <a href="examples/trpr/README.zh-CN.md">方法与代码</a> · <a href="README.md">English</a> · <a href="#设计任务">Hallucination Lab 使用指南</a></p>

褪黑素能否让色氨酸阻遏蛋白 **TrpR** 做出与天然配体 L-色氨酸相似的动作？我们沿用 [Hallucination Lab](https://github.com/Terry-Wang-Lynx/Hallucination-Lab) 的双态设计思路，使用天然结构模板，不引入外部 MSA。13 个亲本全部经过 LASErMPNN 双态逆折叠，得到 **37 条不同的最终设计**。

**TRP-L10** 的三维误差最低。**TRP-L20** 的三维误差排名第二，在前六名的 DNA 共折叠对比中，蛋白与 DNA 界面 ipTM 平均增幅最大。加入褪黑素时，TRP-L20 的预测转角为 **13.92°**，野生型加入 L-色氨酸时为 **14.17°**。DNA 亲和力是否提高仍需实验验证。

[运行案例](examples/trpr/README.zh-CN.md) · [损失函数与几何公式](examples/trpr/method.md) · [37 条设计的指标](case-studies/trpr/data/slide-09.csv) · [前六名的 DNA 对比](case-studies/trpr/data/dna-top-six.csv)

## 运行 TrpR 案例

按[首次配置指南](examples/trpr/README.zh-CN.md#首次配置)设置 Hallucination Lab、AlphaFold 3 和 LASErMPNN。下面一条命令会完成设计、双态逆折叠、AF3 复折叠和几何排名，并对本轮前六名与 WT 进行 DNA 共折叠。

```bash
python3.12 examples/trpr/pipeline.py
```

完成后先看 `runs/trpr/results/summary.json`。追加 `--status` 查询进度，追加 `--resume` 恢复中断的运行。仅核对[历史图表](examples/trpr/verification.md)可用 `--verify-archive`，无需权重。

## 完整演示

[研究背景](#研究背景) · [设计方法](#设计方法) · [预测结果](#预测结果) · [逐种子配对数据](case-studies/trpr/data/slide-10.csv)

> **AlphaFold 3 输出说明** · 对齐、平均和渲染后的预测结构及其衍生分数适用[输出使用条款](case-studies/trpr/TERMS_OF_USE.md)与[使用声明](case-studies/trpr/Legally%20Binding%20Terms%20of%20Use.txt)。模型论文见 [Abramson 等，Nature，2024](https://doi.org/10.1038/s41586-024-07487-w)。

### 研究背景

![01 / 10 · 改造转录因子，探索通用小分子传感](case-studies/trpr/slides/01.png)

![02 / 10 · 酵母中的膜受体信号通路与拟议的可溶性 TrpR 报告系统](case-studies/trpr/slides/02.png)

![03 / 10 · 筛选高产菌株、调节代谢通路和监测药物中间体](case-studies/trpr/slides/03.png)

![04 / 10 · 野生型 TrpR 加入色氨酸后的预测转角为 14.17°](case-studies/trpr/slides/04.png)

### 设计方法

![05 / 10 · v2 损失函数的六个分项及权重](case-studies/trpr/slides/05.png)

![06 / 10 · 两版损失函数对天然转变和静止对照的评分](case-studies/trpr/slides/06.png)

![07 / 10 · 37 个逆折叠产物、三种状态，每种状态 15 个 AF3 模型](case-studies/trpr/slides/07.png)

### 预测结果

![08 / 10 · TRP-L20 加褪黑素与野生型加色氨酸的预测转角相差 0.25°](case-studies/trpr/slides/08.png)

![09 / 10 · 按三维误差排名的前六名与四个对照，以及运动投影 q](case-studies/trpr/slides/09.png)

![10 / 10 · 野生型和 TRP-L20 的蛋白与 DNA 界面 ipTM 均在 12 个配对种子中上升](case-studies/trpr/slides/10.png)

[图表来源](case-studies/trpr/sources.md) · [返回演示](#完整演示)

---

<h1 align="center">Hallucination Lab</h1>

<p align="center">基于 AlphaFold&nbsp;3 Hallucination 的蛋白质设计工具</p>

<p align="center"><a href="#设计任务">设计任务</a> · <a href="#安装">安装</a> · <a href="#使用方法">使用方法</a> · <a href="#python-api">Python API</a> · <a href="https://terry-wang-lynx.github.io/Hallucination-Lab/zh-CN/">使用文档</a> · <a href="README.md">English</a></p>

<p align="center"><img src="docs/assets/overview.svg" width="100%" alt="从序列到距离分布，再用损失函数的梯度更新序列。"></p>

<p align="center"><img src="docs/assets/capabilities.png" width="100%" alt="七项可用的设计任务。右下角的灰色图标代表规划中的小分子生成。"></p>

Hallucination Lab 通过对 AlphaFold 3 预测的距离分布进行反向传播来优化蛋白质序列。例如，你可以从头设计[小分子结合蛋白](examples/ligand_binder/README.zh-CN.md)，也可以设计[结合配体后改变构象的蛋白质](examples/sbp/README.zh-CN.md)。

## 设计任务

| 任务 | 用途 |
| --- | --- |
| [De novo Design](examples/denovo/README.zh-CN.md) | 从头设计单链蛋白，或重设计已有序列。 |
| [Protein Binder Design](examples/binder/README.zh-CN.md) | 为指定的蛋白靶点从头设计结合蛋白，或改造已有的结合蛋白。 |
| [VHH Design](examples/vhh/README.zh-CN.md) | 保留纳米抗体框架，重设计选定的 CDR 位点。 |
| [Ligand Binder Design](examples/ligand_binder/README.zh-CN.md) | 为指定的小分子从头设计结合蛋白。 |
| [Pocket Design](examples/pocket/README.zh-CN.md) | 在已有蛋白上新建或改造小分子结合口袋。 |
| [Multi-chain Design](examples/multichain/README.zh-CN.md) | 指定哪些链相互接触，联合设计多条蛋白链。 |
| [Multi-state Design](examples/sbp/README.zh-CN.md) | 联合设计溶质结合蛋白的开放态和配体结合后的闭合态。 |

## 安装

所有任务和 Python API 共用一个环境。运行设计需要 Linux、Python 3.12、`uv`、NVIDIA GPU、官方 AlphaFold 3 环境和已获授权的模型权重。未配齐 GPU 或模型权重时，仍可用 `hl check` 做静态预检（不执行计算），也可查看模拟的[输出示例](docs/user-guide/report.zh-CN.md)。

将下方命令中的示意路径替换为本机路径后运行，或把折叠的 **AI 提示词**发给能操作终端的助手。

```bash
git clone https://github.com/MinatoooKira/Hallucination-Lab.git
cd Hallucination-Lab
HL_AF3_ENV=/path/to/af3_venv \
  HL_WEIGHTS_PATH=/path/to/af3.bin \
  bash install.sh
source .venv/bin/activate
hl doctor
```

<details>
<summary>AI 提示词 · 安装并自检</summary>

```text
安装 Hallucination Lab 并检查环境，不要启动设计任务。
检查 Linux、uv、Python 3.12、NVIDIA 驱动和 GPU。优先复用本地仓库，否则克隆
https://github.com/MinatoooKira/Hallucination-Lab.git

已有 .venv 时先激活并运行 `hl doctor --json`，若 `status` 为 Ready 直接复用。
仅静态检查配置时跳过资源路径。完整安装时核对 GPU、HL_AF3_ENV 和 HL_WEIGHTS_PATH，
只问缺少的路径，资源不足则停止说明。

需要安装时在仓库根目录运行 `bash install.sh`，激活 .venv 后复跑 `hl doctor --json`，
汇报 `status`、安装目录、`native`/`cuda` 和 `message`。
```

</details>

当前环境已激活 AlphaFold 3 时可省略 `HL_AF3_ENV`。只检查配置时，在仓库根目录直接执行 `bash install.sh`，省略两个路径。`hl doctor` 显示 **Ready** 即可运行下方示例；其他状态或手动安装见[安装指南](docs/getting-started/install.zh-CN.md)。

## 使用方法

<p align="center"><img src="docs/assets/workflow.png" width="100%" alt="确定设计目标和损失函数，运行 Hallucination，再进行逆折叠和筛选。"></p>

### 运行示例

先用自带的 [De novo Design](examples/denovo/README.zh-CN.md) 示例试跑一次。

```bash
hl run examples/denovo/example.toml
```

<details>
<summary>AI 提示词 · 运行示例并查看结果</summary>

```text
进入 Hallucination Lab 仓库根目录，激活 .venv。
运行 `hl run examples/denovo/example.toml` 并等待完成。
按终端打印的输出目录（首次为 runs/demo-denovo/，同名重复运行会顺延编号）
检查 report.md 和 sequences.fasta 是否存在，返回最终状态、实际后端和两个文件路径。
如果失败或提前停止，报告状态和错误原因，不要覆盖已有文件。
```

</details>

运行结束后，查看终端打印目录里的这两个文件（首次为 `runs/demo-denovo/`，同名重复运行顺延 `-1`、`-2` 等）：

- [`report.md`](docs/user-guide/report.zh-CN.md) — 运行汇总、**Final**/**Best** 对照表和 `history.svg` 分数图（无评估记录时无图。链接为模拟示例）。
- `sequences.fasta` — 最后一步的序列（**Final**）和评分最低的序列（**Best**，同分取最早一步）。

### 使用自己的数据

运行 `hl init --name my-run --custom`，按提示选择[设计任务](#设计任务)并输入自己的数据。未指定 `-o` 时，`hl init` 按 `--name` 保存为 `my-run.toml`（省略 `--name` 时会交互询问运行名）。

```bash
hl init --name my-run --custom
hl check my-run.toml
```

运行前确认任务已就绪（脚本或助手可用 `hl check my-run.toml --json`，检查 `ready` 为 `true`，未就绪时查看 `message`）。

```bash
hl run my-run.toml
```

<details>
<summary>AI 提示词 · 用我的输入运行</summary>

```text
请用我的输入运行 Hallucination Lab 设计任务。
阅读 examples/README.zh-CN.md 选择任务，只问缺少的目标、文件或设置。激活 .venv，
新建配置文件（如 my-run.toml）且不覆盖已有文件。

先运行 `hl check <文件> --json`，不要把检查当成已完成运行。仅当 `ready` 为 true 时再运行
`hl run <文件>`。
若校验报错，报告 `error.message` 并停止。若 `ready` 为 false，报告 `message` 并停止。等待完成，
按终端打印目录核对 report.md 和 sequences.fasta，汇报最终状态、实际后端、两个路径及
Final/Best。若停止或失败，说明原因。
```

</details>

输入格式和文件路径写法见[任务配置](docs/user-guide/inputs.zh-CN.md)。

## Python API

在 Python 中读取同一份配置，可检查任务、在内存中运行，或[自定义损失函数](docs/developer-guide/README.zh-CN.md)。

```python
import hallucination_lab as hl

task = hl.load("examples/denovo/example.toml")
result = task.run(save=False)
print(result.status)
```

<details>
<summary>AI 提示词 · 在 Python 中运行</summary>

```text
请在 Hallucination Lab 仓库的 .venv 中使用 Python API 运行单链示例。
用 `task = hl.load("examples/denovo/example.toml")` 加载任务。
先调用 `plan = task.check(save=False)` 检查就绪状态；若 `plan["ready"]` 为 False，
停止并报告 `plan["message"]`，不要运行。就绪后再执行 `result = task.run(save=False)`，
返回 `result.status`、`result.actual_backend` 以及 `result.final` 和 `result.best`
对应的步号，并将 `result` 保留在当前会话中供后续分析。
```

</details>

## 使用文档

- **[使用指南](docs/README.zh-CN.md)** — 选择任务、准备输入并查看结果（[在线文档站](https://terry-wang-lynx.github.io/Hallucination-Lab/zh-CN/)）。
- **[开发指南](docs/developer-guide/README.zh-CN.md)** — 自定义损失函数、了解架构和运行软件测试。
- **[命令行参考](docs/reference/cli.zh-CN.md)** — 查找命令、选项和退出码。
- **[Python API](docs/reference/api.zh-CN.md)** — 在 Python 中加载任务、调用引擎和读取结果。

## 引用与许可

研究中使用 Hallucination Lab 时，请注明软件版本并引用 [Abramson et al., Nature (2024)](https://doi.org/10.1038/s41586-024-07487-w)。

[Apache 2.0](LICENSE) · [NOTICE](NOTICE) · [CITATION.cff](CITATION.cff)
