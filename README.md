<h1 align="center">Redesigning Transcription Factors for General-Purpose Small-Molecule Sensing</h1>

<p align="center"><a href="#presentation">All 10 slides</a> · <a href="case-studies/trpr/README.md">Study and data</a> · <a href="examples/trpr/README.md">Method and code</a> · <a href="README.zh-CN.md">简体中文</a> · <a href="#design-tasks">Hallucination Lab guide</a></p>

Can melatonin trigger the motion that L-tryptophan normally induces in **TrpR**? We adapted the two-state [Hallucination Lab](https://github.com/Terry-Wang-Lynx/Hallucination-Lab) example, using native templates without external MSAs. Paired LASErMPNN inverse folding yielded **37 distinct designs** from 13 parents.

**TRP-L10** had the lowest 3D error. **TRP-L20** ranked second and showed the largest mean gain in protein–DNA ipTM among the six designs tested with DNA. Its predicted arm rotation was **13.92°** with melatonin, compared with **14.17°** for wild-type TrpR with L-tryptophan. DNA affinity remains an experimental question.

[Run the example](examples/trpr/README.md) · [Loss and geometry equations](examples/trpr/method.md) · [All 37 designs](case-studies/trpr/data/slide-09.csv) · [Six-design DNA comparison](case-studies/trpr/data/dna-top-six.csv)

## Run the TrpR study

Follow the [one-time setup](examples/trpr/README.md#one-time-setup) to configure Hallucination Lab, AlphaFold 3 and LASErMPNN. One command runs design, paired inverse folding, AF3 refolding, geometry ranking and DNA cofolding with WT and the top six products from your run.

```bash
python3.12 examples/trpr/pipeline.py
```

Read `runs/trpr/results/summary.json` first. Use `--status` to inspect progress or `--resume` to continue an interrupted run. To check the [published data](examples/trpr/verification.md) without weights, use `--verify-archive`.

## Presentation

[Motivation](#motivation) · [Design](#design) · [Results](#results) · [Paired scores by seed](case-studies/trpr/data/slide-10.csv)

> **AlphaFold 3 output** · The aligned, averaged and rendered predictions and their derived scores are subject to the [Output Terms of Use](case-studies/trpr/TERMS_OF_USE.md) and [binding notice](case-studies/trpr/Legally%20Binding%20Terms%20of%20Use.txt). See [Abramson et al., Nature (2024)](https://doi.org/10.1038/s41586-024-07487-w).

### Motivation

![01 / 10 · Redesigning transcription factors for general-purpose small-molecule sensing](case-studies/trpr/slides/01.png)

![02 / 10 · Membrane GPCR signaling and a proposed soluble TrpR reporter in yeast](case-studies/trpr/slides/02.png)

![03 / 10 · Potential uses in strain screening, metabolic control and drug intermediate monitoring](case-studies/trpr/slides/03.png)

![04 / 10 · AF3 predicts 14.17° of motion in wild-type TrpR on adding L-tryptophan](case-studies/trpr/slides/04.png)

### Design

![05 / 10 · The six components of the v2 loss and their weights](case-studies/trpr/slides/05.png)

![06 / 10 · The native transition and a static control under two loss functions](case-studies/trpr/slides/06.png)

![07 / 10 · 37 LASErMPNN designs, three conditions and 15 AF3 models per condition](case-studies/trpr/slides/07.png)

### Results

![08 / 10 · TRP-L20 with melatonin and WT with L-tryptophan differ by 0.25° in predicted arm rotation](case-studies/trpr/slides/08.png)

![09 / 10 · Six leading designs and four contrasts ranked by 3D error, with motion projection q](case-studies/trpr/slides/09.png)

![10 / 10 · Protein–DNA ipTM rises in all 12 paired seeds for both WT and TRP-L20](case-studies/trpr/slides/10.png)

[Figure sources](case-studies/trpr/sources.md) · [Back to presentation](#presentation)

---

<h1 align="center">Hallucination Lab</h1>

<p align="center">Hallucination-based protein design with AlphaFold&nbsp;3</p>

<p align="center"><a href="#design-tasks">Design tasks</a> · <a href="#installation">Installation</a> · <a href="#usage">Usage</a> · <a href="#python-api">Python API</a> · <a href="https://terry-wang-lynx.github.io/Hallucination-Lab/">Documentation</a> · <a href="README.zh-CN.md">简体中文</a></p>

<p align="center"><img src="docs/assets/overview.svg" width="100%" alt="Sequence optimization through the AlphaFold 3 distogram and a differentiable loss."></p>

<p align="center"><img src="docs/assets/capabilities.png" width="100%" alt="Seven design tasks. The grey tile marks small molecule generation as planned."></p>

Hallucination Lab optimizes protein sequences by backpropagating through the distance distributions predicted by AlphaFold 3. Its applications range from *de novo* design of [small-molecule binders](examples/ligand_binder/README.md) to the design of proteins that undergo [ligand-induced conformational changes](examples/sbp/README.md).

## Design tasks

| Task | Description |
| --- | --- |
| [De novo Design](examples/denovo/README.md) | Design a single chain from scratch or redesign an existing sequence. |
| [Protein Binder Design](examples/binder/README.md) | Design a new binder for a protein target or redesign an existing binder. |
| [VHH Design](examples/vhh/README.md) | Redesign selected CDRs while keeping the nanobody framework fixed. |
| [Ligand Binder Design](examples/ligand_binder/README.md) | Design a new protein that binds a small molecule. |
| [Pocket Design](examples/pocket/README.md) | Create or reshape a pocket in an existing protein. |
| [Multi-chain Design](examples/multichain/README.md) | Design a protein complex by specifying which chains interact. |
| [Multi-state Design](examples/sbp/README.md) | Design a solute-binding protein for both its open and ligand-bound closed states. |

## Installation

All seven tasks and the Python API share one environment. Running designs requires Linux, Python 3.12, `uv`, an NVIDIA GPU, an AlphaFold 3 installation, and authorized model weights. Without a GPU or model weights, you can still run static `hl check` pre-checks (no design runs) or preview the simulated [example output](docs/user-guide/report.md).

Replace the example paths and run the commands below, or copy the **AI prompt** into an assistant with terminal access.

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
<summary>AI prompt · Install and verify</summary>

```text
Install Hallucination Lab and check readiness without running a design task.
Check Linux, uv, Python 3.12, the NVIDIA driver, and GPU availability. Reuse a
local checkout or clone https://github.com/MinatoooKira/Hallucination-Lab.git

If .venv exists, activate it and run `hl doctor --json`. If `status` is Ready,
reuse it. For static checks only, skip both resource paths. Otherwise verify
the GPU, HL_AF3_ENV, and HL_WEIGHTS_PATH, ask only for missing paths, and stop
if required resources are unavailable.

When installation is needed, run `bash install.sh` from the repository root,
activate .venv, and re-run `hl doctor --json`. Report `status`, install
directory, `native`/`cuda`, and `message`.
```

</details>

If an AlphaFold 3 environment is already active, you can omit `HL_AF3_ENV`. For static config checks only, run `bash install.sh` from the repository root without either path. Once `hl doctor` reports **Ready**, run the example below; for other statuses or manual setup, see the [installation guide](docs/getting-started/install.md).

## Usage

<p align="center"><img src="docs/assets/workflow.png" width="100%" alt="Define the design task and loss, run hallucination, then perform inverse folding and filter the designs."></p>

### Run an example

Try [De novo Design](examples/denovo/README.md) with the included example.

```bash
hl run examples/denovo/example.toml
```

<details>
<summary>AI prompt · Run the example and check results</summary>

```text
In the Hallucination Lab repository root, activate .venv.
Run `hl run examples/denovo/example.toml` and wait for completion.
Use the printed output directory (first run: runs/demo-denovo/; later runs
number sequentially), check that report.md and sequences.fasta exist, and
return the status, actual backend, and both paths. If the run fails or stops
early, report the status and error without modifying existing files.
```

</details>

Look at these two files in the printed output directory (`runs/demo-denovo/` on the first run; later runs add `-1`, `-2`, ...):

- [`report.md`](docs/user-guide/report.md) — run summary, **Final**/**Best** table, and `history.svg` score plot when evaluations completed (link shows a simulated example).
- `sequences.fasta` — the last completed sequence (**Final**) and the lowest-scoring sequence (**Best**, earliest on a tie).

### Use your own inputs

Run `hl init --name my-run --custom` to choose a [design task](#design-tasks) and enter your own inputs. Without `-o`, `hl init` saves `my-run.toml` from `--name` (omit `--name` to enter one interactively).

```bash
hl init --name my-run --custom
hl check my-run.toml
```

Confirm the task is ready before running (for scripts or agents, run `hl check my-run.toml --json` and check `ready` is `true`, or read `message`).

```bash
hl run my-run.toml
```

<details>
<summary>AI prompt · Run with my inputs</summary>

```text
Run a Hallucination Lab task with my inputs.
Use examples/README.md to choose a task, ask only for missing goal, files, or
choices, activate .venv, and create a new config (e.g. my-run.toml) without
overwriting existing files.

Run `hl check <file> --json` first. Never treat `hl check` as a completed run.
Run `hl run <file>` only if `ready` is true.
If validation fails, report `error.message` and stop. If `ready` is false, report `message` and stop. Wait for completion, verify report.md and
sequences.fasta in the printed output directory, and report status, actual
backend, both paths, and Final/Best. If stopped or failed, report the reason.
```

</details>

See [task configuration](docs/user-guide/inputs.md) for input formats and file paths.

## Python API

Load the same task file in Python to check a task, run in memory, or [supply your own loss function](docs/developer-guide/README.md).

```python
import hallucination_lab as hl

task = hl.load("examples/denovo/example.toml")
result = task.run(save=False)
print(result.status)
```

<details>
<summary>AI prompt · Run in Python</summary>

```text
Use the Hallucination Lab Python API in the repository's .venv.
Load the task with `task = hl.load("examples/denovo/example.toml")`.
Check readiness with `plan = task.check(save=False)` first; if `plan["ready"]`
is false, stop and report `plan["message"]` without running. Otherwise run
`result = task.run(save=False)` and report `result.status`, `result.actual_backend`,
and the `result.final` and `result.best` steps. Keep `result` in the current
session for inspection.
```

</details>

## Documentation

- **[User guide](docs/README.md)** — Choose a task, prepare inputs, and read results ([documentation site](https://terry-wang-lynx.github.io/Hallucination-Lab/)).
- **[Developer guide](docs/developer-guide/README.md)** — Extend losses, read the architecture, and run software tests.
- **[CLI reference](docs/reference/cli.md)** — Look up commands, options, and exit codes.
- **[Python API](docs/reference/api.md)** — Load tasks, call the engine, and inspect results in Python.

## Citation and license

If you use Hallucination Lab in your research, report the version and cite [Abramson et al., Nature (2024)](https://doi.org/10.1038/s41586-024-07487-w).

[Apache 2.0](LICENSE) · [NOTICE](NOTICE) · [CITATION.cff](CITATION.cff)
