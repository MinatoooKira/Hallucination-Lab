"""Launch each existing TrpR component with its own interpreter, without shell activation."""

import hashlib
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

from .af3_jobs import digest, load
from .cofold import operator
from .templates import DATA, template

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
KEYS = ("hl_python", "af3_python", "af3_runner", "af3_model_dir", "laser_python", "laser_root")
MODEL_SHA = "8235f72ec938a6be14e333f78c289f13f90f3022a59be06fd365ba3f8d3c1001"
CHECKPOINT_SHA = "304fe02a4807c310bdd9d68c988ae87619da3cf2025d5c223fb31030aa411173"


def config(path):
    path = Path(path).resolve()
    if not path.is_file():
        raise ValueError(
            f"Missing {path}. Copy runtime.example.toml to runtime.local.toml and set the six paths."
        )
    cfg = tomllib.loads(path.read_text())
    if set(cfg) != set(KEYS) or not all(isinstance(x, str) and x.strip() for x in cfg.values()):
        raise ValueError(f"Expected six path strings: {', '.join(KEYS)}")
    # Resolving a venv interpreter symlink here would lose its site-packages.
    return {k: Path(os.path.abspath(path.parent / Path(v).expanduser())) for k, v in cfg.items()}


def signature(paths):
    h = hashlib.sha256()
    for p in sorted(
        [*HERE.glob("*.py"), *HERE.glob("inverse/*.py"), HERE / "example.toml", *DATA.iterdir()]
    ):
        if p.is_file():
            h.update(str(p.relative_to(HERE)).encode() + digest(p).encode())
    for k, v in sorted(paths.items()):
        h.update((k + str(v)).encode())
    for f in (
        paths["hl_python"],
        paths["af3_python"],
        paths["laser_python"],
        paths["af3_runner"],
        paths["af3_model_dir"] / "af3.bin",
    ):
        stat = f.stat()
        h.update(f"{stat.st_size}/{stat.st_mtime_ns}".encode())
    return h.hexdigest()


def environment(cfg, kind):
    env = os.environ.copy()
    # Keep the scheduler's GPU mask. Avoid leaking another virtualenv into this stage.
    for key in (
        "PYTHONPATH",
        "PYTHONHOME",
        "PYTHONOPTIMIZE",
        "VIRTUAL_ENV",
        "CONDA_PREFIX",
        "PYTHONSAFEPATH",
    ):
        env.pop(key, None)
    env.update(
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        PATH=str(cfg[kind + "_python"].parent) + os.pathsep + env.get("PATH", ""),
        HL_WEIGHTS_PATH=str(cfg["af3_model_dir"] / "af3.bin"),
    )
    if kind == "laser":
        env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
    return env


def run_child(cfg, kind, args, *, capture=False):
    result = subprocess.run(
        [str(cfg[kind + "_python"]), "-B", *map(str, args)],
        env=environment(cfg, kind),
        cwd=REPO,
        text=True,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
    )
    if result.returncode:
        detail = (result.stderr or result.stdout or "See stage output").strip()[-1400:]
        raise RuntimeError(f"{kind} command failed (exit {result.returncode}). {detail}")
    return (result.stdout or "").strip()


def preflight(cfg):
    errors = []
    for key, p in cfg.items():
        if key.endswith("_python") and not (p.is_file() and os.access(p, os.X_OK)):
            errors.append(f"{key} needs an executable interpreter at {p}")
    if not sys.platform.startswith("linux"):
        errors.append("Model inference requires Linux on an NVIDIA GPU")
    if not cfg["af3_runner"].is_file():
        errors.append("af3_runner must point to the AF3 3.0.3 run_alphafold.py")
    params = cfg["af3_model_dir"] / "af3.bin"
    if not params.is_file() or params.stat().st_size == 0:
        errors.append(f"Missing authorized AF3 parameters at {params}")
    laser = cfg["laser_root"]
    if laser.name != "LASErMPNN":
        errors.append("laser_root must name the LASErMPNN checkout")
    for f, expected in [
        (laser / "utils/model.py", MODEL_SHA),
        (
            laser / "utils/constants.py",
            "73a42cf857c6b2f44d44d36ca14b2930ac942d7d735853ed7dc8e1959de83b2d",
        ),
        (
            laser / "run_inference_tied.py",
            "78a91389820802a6ae39d1d9f74f316ecbacbb606ca08677759a96f175be8713",
        ),
        (laser / "model_weights/laser_weights_0p1A_nothing_heldout.pt", CHECKPOINT_SHA),
    ]:
        if not f.is_file() or digest(f) != expected:
            errors.append(f"Missing or mismatched study dependency {f}")
    for f, expected in load(DATA / "provenance.json")["files"].items():
        if not (HERE / f).is_file() or digest(HERE / f) != expected:
            errors.append(f"Missing or changed example data {f}")
    if errors:
        raise RuntimeError("\n".join(errors))
    operator()
    for state in ("apo", "ml1", "trp"):
        template(state)
    plan = json.loads(run_child(cfg, "hl", [HERE / "run.py", "--check"], capture=True))
    if not plan.get("ready"):
        raise RuntimeError(plan.get("message", "Hallucination Lab preflight failed"))
    gpu = """import jax
if jax.default_backend()!='gpu' or len(jax.devices())!=1:
    raise RuntimeError('Expose exactly one allocated NVIDIA GPU to both JAX environments')
print(jax.devices()[0].device_kind)
"""
    hardware = run_child(cfg, "hl", ["-c", gpu], capture=True)
    run_child(
        cfg,
        "af3",
        [
            "-c",
            gpu
            + """
import runpy,sys
from absl import flags
from alphafold3.common import folding_input
runpy.run_path(sys.argv[1],run_name='trpr_af3_import_check')
if not {3,4}.issubset(getattr(folding_input, 'JSON_VERSIONS', ())):
    raise RuntimeError("Use AF3 3.0.3 with v3 and v4 JSON input support")
missing = [key for key in sys.argv[2:] if key not in flags.FLAGS]
if missing:
    raise RuntimeError(f"Missing AF3 runner flags: {missing}")
""",
            cfg["af3_runner"],
            *(arg[2:].split("=", 1)[0] for arg in af3_args(cfg, HERE, HERE, 384)[1:]),
        ],
        capture=True,
    )
    run_child(
        cfg,
        "laser",
        [
            "-c",
            """
from pathlib import Path
import sys, Bio.PDB, rdkit, torch
checkout=Path(sys.argv[1])
sys.path.insert(0,str(checkout.parent))
from examples.trpr.inverse import query_dual
if Path(query_dual.upstream.__file__).resolve()!=(checkout/'utils/model.py').resolve():
    raise ImportError('Another LASErMPNN package shadows the configured checkout')
""",
            laser,
        ],
        capture=True,
    )
    return {
        "ready": True,
        "device": hardware,
        "backend": plan.get("backend"),
        "af3_runner_sha256": digest(cfg["af3_runner"]),
        "laser_checkpoint_sha256": CHECKPOINT_SHA,
    }


def af3_args(cfg, source, out, bucket):
    return [
        cfg["af3_runner"],
        f"--input_dir={source}",
        f"--output_dir={out}",
        f"--model_dir={cfg['af3_model_dir']}",
        "--run_data_pipeline=false",
        "--run_inference=true",
        "--num_diffusion_samples=5",
        "--num_recycles=10",
        "--flash_attention_implementation=triton",
        "--gpu_device=0",
        f"--buckets={bucket}",
        "--compress_large_output_files=false",
        f"--jax_compilation_cache_dir={out.parent / 'jax_cache'}",
    ]


def predict(cfg, source, out, bucket):
    run_child(cfg, "af3", af3_args(cfg, source, out, bucket))
