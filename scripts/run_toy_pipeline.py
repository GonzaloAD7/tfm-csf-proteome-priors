"""Entry point: run the pipeline on the random toy dataset.

The ADNI data cannot be shared, so reviewers run the pipeline on the toy data
of ``scripts/make_toy_data.py`` instead (``docs/toy_data.md``). This runner
writes the toy data if needed, then runs the pipeline scripts listed in
``configs/toy_data.yaml`` (``pipeline.steps``), in order, each in its own
process with every input and output redirected under ``toy.root``
(``data/toy`` by default):

* Hydra overrides ``paths.data=<root>``, ``paths.reports=<root>/reports``,
  ``paths.adni_data_dir=<root>/raw/adni`` and
  ``hydra.run.dir=<root>/hydra/steps/<step>``, plus the step's own overrides
  (``{root}`` in them is replaced by the toy folder; smaller budgets, one
  repetition of the nested CV) and ``splits.repeated.sha256=null``, since
  the pinned hashes of the real split files cannot match toy splits;
* environment ``ADNI_DATA_DIR=<root>/raw/adni`` and
  ``TFM_LOG_DIR=<root>/reports/logs`` (the timestamped logs of every process,
  workers included), ``PYTHONIOENCODING=utf-8``. The runner's own
  timestamped logs go to ``data/toy/logs``.

Nothing is read from, or written to, the real ``data/``, ``reports/`` or
``outputs/`` folders. The output of each step goes to
``<root>/reports/logs/toy_<nn>_<step>.out``, and a summary with the wall time
of every step to ``<root>/reports/toy_pipeline_summary.csv`` and ``.txt``.
Results on toy data mean nothing: the run only shows that the code runs.

Usage::

    python scripts/run_toy_pipeline.py                     # every step
    python scripts/run_toy_pipeline.py pipeline.quick=true # the fast subset
    python scripts/run_toy_pipeline.py "pipeline.only=[cohort,covariates]"

Before a run of every step (``pipeline.only`` unset, ``pipeline.clean``
true) the previous toy outputs are deleted (``interim/``, ``processed/``,
``reports/``, ``outputs/`` and the step run folders), but only in a folder
that carries the generator's marker file; the toy inputs are kept.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
# The timestamped logs of this process go to data/toy/logs (unless TFM_LOG_DIR
# is already set): outside the folders that a full run cleans, since an open
# log file cannot be deleted on Windows. The steps log under the toy folder.
os.environ.setdefault("TFM_LOG_DIR", str(_ROOT / "data" / "toy" / "logs"))

import hydra  # noqa: E402
from omegaconf import DictConfig, OmegaConf  # noqa: E402

from tfm.utils.io import ensure_dir  # noqa: E402
from tfm.utils.logging import get_logger  # noqa: E402
from tfm.utils.seeds import set_all_seeds  # noqa: E402

logger = get_logger(__name__)

_SCRIPTS = _ROOT / "scripts"
#: Marker file written by the generator (``scripts/make_toy_data.py``).
MARKER_FILE: str = "TOY_DATA"
#: Toy outputs deleted before a full run (the toy inputs are kept).
CLEAN_DIRS: tuple[str, ...] = ("interim", "processed", "reports", "outputs")
#: Raw files every step needs (``toy.files`` keys).
_RAW_KEYS: tuple[str, ...] = ("adnimerge", "somascan_matrix", "somascan_manifest")
#: Lines of a failed step's output repeated in the runner's log.
_TAIL_LINES: int = 25
#: Config key of the pinned sha256 of the split files.
_PIN_KEY: str = "splits.repeated.sha256"
#: Placeholder, in a step's overrides, for the sha256 of the toy cv_splits.pkl.
_SPLITS_PLACEHOLDER: str = "{cv_splits_sha256}"
#: Config keys a step may not override (the runner sends them to the toy folder).
_FIXED_PREFIXES: tuple[str, ...] = ("paths.", "hydra.", "data.")


@dataclass(frozen=True)
class Step:
    """One pipeline script of the toy run.

    Attributes:
        name: Step name (``pipeline.steps[*].name``).
        script: Script file name under ``scripts/``.
        quick: Whether the step belongs to the quick subset.
        overrides: Hydra overrides of the step, ``{root}`` already replaced.
    """

    name: str
    script: str
    quick: bool
    overrides: tuple[str, ...]


@dataclass(frozen=True)
class StepResult:
    """Outcome of one step (aggregates only).

    Attributes:
        index: Position of the step in the run (1-based).
        name: Step name.
        script: Script file name.
        status: ``ok``, ``failed`` or ``not run``.
        seconds: Wall time of the step's process.
        output: File with the step's stdout and stderr.
    """

    index: int
    name: str
    script: str
    status: str
    seconds: float
    output: Path | None


def _quoted(path: Path) -> str:
    """A path as a quoted Hydra override value (forward slashes)."""
    text = path.as_posix()
    if "'" in text:
        raise ValueError(f"The toy folder path cannot contain a quote: {text}")
    return f"'{text}'"


def read_steps(pipeline: DictConfig, root: Path) -> list[Step]:
    """The configured steps, with ``{root}`` replaced and checked.

    Args:
        pipeline: The ``pipeline`` config block.
        root: The toy folder.

    Returns:
        Every configured step, in order.

    Raises:
        ValueError: If a step name repeats, its script does not exist or it
            overrides a path (``paths.*``, ``hydra.*``, ``data.*``).
    """
    steps: list[Step] = []
    for item in pipeline.steps:
        script = str(item.script)
        if not (_SCRIPTS / script).is_file():
            raise ValueError(f"Step {item.name!r}: no script scripts/{script}.")
        overrides = tuple(
            str(o).replace("{root}", root.as_posix()) for o in item.overrides
        )
        for override in overrides:
            if _override_key(override).startswith(_FIXED_PREFIXES):
                raise ValueError(
                    f"Step {item.name!r} cannot override {override!r}: the runner "
                    "sets every path."
                )
        steps.append(Step(str(item.name), script, bool(item.quick), overrides))
    names = [s.name for s in steps]
    if len(set(names)) != len(names):
        raise ValueError(f"Step names repeat: {names}.")
    return steps


def select_steps(
    steps: list[Step], *, quick: bool, only: list[str] | None
) -> list[Step]:
    """The steps of this run: ``only`` if given, else all (or the quick ones).

    Raises:
        ValueError: If ``only`` names an unknown step.
    """
    if only is not None:
        known = {s.name for s in steps}
        unknown = [name for name in only if name not in known]
        if unknown:
            raise ValueError(f"Unknown steps {unknown}; known: {sorted(known)}.")
        return [s for s in steps if s.name in set(only)]
    return [s for s in steps if s.quick] if quick else list(steps)


def _override_key(override: str) -> str:
    """The config key of a Hydra override (``key=value``, ``+key=…``)."""
    return override.split("=", 1)[0].lstrip("+~")


def common_overrides(root: Path, step: Step, n_jobs: int) -> list[str]:
    """Overrides that send every path of a step under the toy folder.

    The sha256 pins of the real split files (``splits.repeated.sha256``)
    cannot match toy splits, so every step gets ``null`` pins (the split
    loader then checks the files' structure only, with a warning). A step may
    set that key, and ``nested_cv.n_jobs``, itself; the path overrides cannot
    be replaced (:func:`read_steps` refuses them).
    """
    overrides = [
        f"paths.data={_quoted(root)}",
        f"paths.reports={_quoted(root / 'reports')}",
        f"paths.adni_data_dir={_quoted(root / 'raw' / 'adni')}",
        f"hydra.run.dir={_quoted(root / 'hydra' / 'steps' / step.name)}",
    ]
    own = {_override_key(o) for o in step.overrides}
    defaults = {"nested_cv.n_jobs": str(n_jobs), _PIN_KEY: "null"}
    overrides += [f"{k}={v}" for k, v in defaults.items() if k not in own]
    return overrides


def resolve_step_overrides(step: Step, root: Path) -> tuple[str, ...]:
    """The step's overrides with ``{cv_splits_sha256}`` filled in.

    The placeholder stands for the sha256 of the toy ``cv_splits.pkl``,
    written by an earlier step; it is read when the step starts.

    Raises:
        FileNotFoundError: If the placeholder is used before the file exists.
    """
    if not any(_SPLITS_PLACEHOLDER in o for o in step.overrides):
        return step.overrides
    path = root / "processed" / "cv_splits.pkl"
    if not path.is_file():
        raise FileNotFoundError(
            f"Step {step.name!r} needs {path}; run the `splits` step first."
        )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return tuple(o.replace(_SPLITS_PLACEHOLDER, digest) for o in step.overrides)


def step_environment(root: Path) -> dict[str, str]:
    """Environment of a step's process."""
    env = dict(os.environ)
    env["ADNI_DATA_DIR"] = str(root / "raw" / "adni")
    env["TFM_LOG_DIR"] = str(root / "reports" / "logs")
    env["PYTHONIOENCODING"] = "utf-8"
    env["TFM_DEVICE"] = "cpu"
    return env


def clean_outputs(root: Path) -> list[Path]:
    """Delete the toy outputs of a previous run (never the toy inputs).

    Args:
        root: The toy folder; it must carry the generator's marker file.

    Returns:
        The folders deleted.

    Raises:
        RuntimeError: If the marker file is absent.
    """
    if not (root / MARKER_FILE).is_file():
        raise RuntimeError(
            f"{root} has no {MARKER_FILE} marker: not a toy folder, nothing deleted."
        )
    removed: list[Path] = []
    for name in (*CLEAN_DIRS, "hydra/steps"):
        folder = root / name
        if folder.is_dir():
            shutil.rmtree(folder)
            removed.append(folder)
    return removed


def toy_data_present(root: Path, files: DictConfig) -> bool:
    """Whether the toy folder already holds the generator's raw files."""
    raw = root / "raw" / "adni"
    return (root / MARKER_FILE).is_file() and all(
        (raw / str(files[key])).is_file() for key in _RAW_KEYS
    )


def generator_module() -> ModuleType:
    """The generator script ``scripts/make_toy_data.py``, imported once."""
    if "make_toy_data" in sys.modules:
        return sys.modules["make_toy_data"]
    spec = importlib.util.spec_from_file_location(
        "make_toy_data", _SCRIPTS / "make_toy_data.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["make_toy_data"] = module
    spec.loader.exec_module(module)
    return module


def check_toy_root(root: Path) -> None:
    """Refuse a toy folder that is, or holds, one of the project's folders.

    Same rule as the generator (``make_toy_data.check_toy_root``).

    Raises:
        ValueError: If ``root`` is a protected folder.
    """
    generator_module().check_toy_root(root)


def generate(toy: DictConfig, root: Path) -> None:
    """Write the toy data with the generator (in this process)."""
    summary = generator_module().write_toy_dataset(toy, root)
    logger.info(
        "Toy data written: %d participants, %d samples x %d analytes, cohort %d "
        "(%d converters), %d pathways.",
        summary.n_participants,
        summary.n_samples,
        summary.n_analytes,
        summary.n_cohort,
        summary.n_events,
        summary.n_pathways,
    )


def run_step(
    index: int, step: Step, root: Path, n_jobs: int, log_dir: Path
) -> StepResult:
    """Run one step in its own process and time it.

    Args:
        index: Position of the step in the run (1-based).
        step: The step.
        root: The toy folder.
        n_jobs: Worker processes of the nested-CV runner.
        log_dir: Folder of the step's output file.

    Returns:
        The step's outcome.
    """
    output = log_dir / f"toy_{index:02d}_{step.name}.out"
    logger.info("[%02d] %s: %s", index, step.name, step.script)
    start = time.perf_counter()
    try:
        own = resolve_step_overrides(step, root)
    except FileNotFoundError as error:
        output.write_text(f"{error}\n", encoding="utf-8")
        logger.error("Step %s not started: %s", step.name, error)
        return StepResult(index, step.name, step.script, "failed", 0.0, output)
    command = [
        sys.executable,
        str(_SCRIPTS / step.script),
        *common_overrides(root, step, n_jobs),
        *own,
    ]
    with output.open("w", encoding="utf-8") as handle:
        handle.write("$ " + " ".join(command[1:]) + "\n\n")
        handle.flush()
        completed = subprocess.run(
            command,
            cwd=_ROOT,
            env=step_environment(root),
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    seconds = time.perf_counter() - start
    status = "ok" if completed.returncode == 0 else "failed"
    logger.info("[%02d] %s: %s in %.1f s", index, step.name, status, seconds)
    if status == "failed":
        lines = output.read_text(encoding="utf-8", errors="replace").splitlines()
        logger.error(
            "Step %s failed (exit %d); last lines of %s:\n%s",
            step.name,
            completed.returncode,
            output,
            "\n".join(lines[-_TAIL_LINES:]),
        )
    return StepResult(index, step.name, step.script, status, seconds, output)


def write_summary(results: list[StepResult], root: Path, mode: str) -> Path:
    """Write the run summary (CSV and text) and return the text file."""
    reports = ensure_dir(root / "reports")
    csv_path = reports / "toy_pipeline_summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="\n") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["index", "step", "script", "status", "seconds"])
        for r in results:
            writer.writerow([r.index, r.name, r.script, r.status, f"{r.seconds:.1f}"])
    total = sum(r.seconds for r in results)
    lines = [
        "Toy pipeline run (random data: the results mean nothing)",
        "=" * 56,
        f"Toy folder : {root}",
        f"Mode       : {mode}",
        "",
        f"{'#':>3}  {'step':<20} {'script':<32} {'status':<8} {'seconds':>8}",
    ]
    for r in results:
        lines.append(
            f"{r.index:>3}  {r.name:<20} {r.script:<32} {r.status:<8} "
            f"{r.seconds:>8.1f}"
        )
    lines += ["", f"Total wall time: {total:.1f} s"]
    text_path = reports / "toy_pipeline_summary.txt"
    with text_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines) + "\n")
    return text_path


def run_toy_pipeline(cfg: DictConfig) -> list[StepResult]:
    """Generate the toy data if needed and run the selected steps.

    Args:
        cfg: The composed ``configs/toy_data.yaml``.

    Returns:
        One result per selected step (``not run`` after a failure unless
        ``pipeline.keep_going``).

    Raises:
        RuntimeError: If a step failed.
    """
    pipeline = cfg.pipeline
    root = Path(str(cfg.toy.root)).resolve()
    check_toy_root(root)
    only_cfg = OmegaConf.select(cfg, "pipeline.only")
    only = None if only_cfg is None else [str(s) for s in only_cfg]
    quick = bool(pipeline.quick)
    steps = select_steps(read_steps(pipeline, root), quick=quick, only=only)

    present = toy_data_present(root, cfg.toy.files)
    if bool(pipeline.generate) and (bool(pipeline.regenerate) or not present):
        generate(cfg.toy, root)
    elif not present:
        raise RuntimeError(f"No toy data in {root}; run scripts/make_toy_data.py.")
    if only is None and bool(pipeline.clean):
        for folder in clean_outputs(root):
            logger.info("Deleted the previous toy outputs in %s", folder)

    log_dir = ensure_dir(root / "reports" / "logs")
    n_jobs = int(pipeline.n_jobs)
    results: list[StepResult] = []
    failed = False
    for index, step in enumerate(steps, start=1):
        if failed and not bool(pipeline.keep_going):
            results.append(
                StepResult(index, step.name, step.script, "not run", 0.0, None)
            )
            continue
        result = run_step(index, step, root, n_jobs, log_dir)
        failed = failed or result.status == "failed"
        results.append(result)
    mode = "selected steps" if only is not None else ("quick" if quick else "full")
    summary = write_summary(results, root, mode)
    logger.info("Summary:\n%s", summary.read_text(encoding="utf-8"))
    if failed:
        raise RuntimeError(f"Some toy steps failed; see {summary}.")
    return results


@hydra.main(version_base=None, config_path="../configs", config_name="toy_data")
def main(cfg: DictConfig) -> Any:
    """Run the toy pipeline."""
    set_all_seeds(int(cfg.seed))
    run_toy_pipeline(cfg)


if __name__ == "__main__":
    main()
