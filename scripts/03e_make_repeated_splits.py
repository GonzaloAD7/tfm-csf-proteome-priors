"""Entry point: repeated nested CV splits (ADR-0024).

Reads the composition config ``configs/make_repeated_splits.yaml`` (base, whose
``splits.repeated`` block holds the seeds 42–46 and the pinned sha256, + ADNI
data), rebuilds the stratification frame of ``03b_make_splits.py`` with
:func:`tfm.data.repeated_splits.build_strat_frame` and calls
:func:`tfm.data.splits.make_nested_cv_splits` once per seed. Then:

* repetition 1 (seed 42) must reproduce ``data/processed/cv_splits.pkl`` byte
  for byte (sha256 pinned by ADR-0024). That file belongs to
  ``scripts/03b_make_splits.py`` and is never rewritten here;
* repetitions 2 to 5 go to ``data/processed/cv_splits_rep{r}.pkl``, written
  with the serializer of ``03b_make_splits.py`` (``save_pickle``);
* every repetition is validated (each subject in exactly one outer test fold,
  inner folds partitioning their outer train fold, repetitions distinct), and
  the files are read back through the loader of every later task;
* ``reports/logs/repeated_splits.txt`` records the sha256 of every file and the
  stratum composition of every outer fold (aggregate counts, no RIDs).

Nothing is written unless every check passes. A file whose sha256 is pinned in
``configs/base.yaml`` must be regenerated exactly; a null pin is filled in by
hand from the log after the first run. Only RID lists and stratification labels
are handled: no proteomic values, no outcome times, no model.
"""

from __future__ import annotations

import hashlib
import pickle
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import hydra
import pandas as pd
from omegaconf import DictConfig

from tfm.data.repeated_splits import (
    Fold,
    RepeatedSplits,
    RepeatedSplitSpec,
    build_strat_frame,
    fold_composition,
    make_repeated_splits,
    read_repeated_splits,
    repeated_split_spec,
    repetition_agreement,
    serialize_splits,
    validate_repeated_splits,
)
from tfm.utils.io import ensure_dir, save_pickle
from tfm.utils.logging import get_logger
from tfm.utils.seeds import set_all_seeds

logger = get_logger(__name__)

# Tolerance bar for per-fold stratum shares (reported, not enforced here:
# `tests/test_splits.py` and `tests/test_repeated_splits.py` enforce it).
_TOLERANCE_PP = 5.0


@dataclass(frozen=True)
class FilePlan:
    """What happens to one split file, decided before anything is written."""

    rep: int
    seed: int
    path: Path
    sha256: str
    pinned: bool
    action: str  # "verified", "unchanged", "write" or "replace"


# -----------------------------------------------------------------------------
# Helpers.
# -----------------------------------------------------------------------------


def _resolve_git_sha() -> str:
    """Return the current git commit SHA, or ``"unknown"`` on failure."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _sha256(data: bytes) -> str:
    """sha256 hex digest of some bytes."""
    return hashlib.sha256(data).hexdigest()


def _plan_file(
    rep: int, seed: int, splits: list[Fold], path: Path, pin: str | None
) -> FilePlan:
    """Check one regenerated repetition against its pin and its file on disk."""
    regenerated = serialize_splits(splits)
    sha = _sha256(regenerated)
    if pin is not None and sha != pin:
        raise RuntimeError(
            f"Repetition {rep} (seed {seed}): regenerated sha256 {sha} differs "
            f"from the pinned {pin}. The cohort, the seeds or scikit-learn "
            "changed; investigate before touching any split file (ADR-0024)."
        )

    if rep == 1:
        if pin is None:
            raise RuntimeError(
                "Repetition 1 has no pinned sha256; ADR-0024 pins it "
                "(configs/base.yaml splits.repeated.sha256[0])."
            )
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Repetition 1 is the canonical split file: run "
                "scripts/03b_make_splits.py first."
            )
        on_disk = path.read_bytes()
        if _sha256(on_disk) != sha:
            same_content = pickle.loads(on_disk) == splits
            raise RuntimeError(
                f"{path.name} does not match seed {seed}: "
                + (
                    "same folds, different bytes (pickle protocol or Python "
                    "version)."
                    if same_content
                    else "different folds (stale or edited file)."
                )
                + " It is not rewritten here; investigate first."
            )
        return FilePlan(rep, seed, path, sha, True, "verified")

    if not path.exists():
        return FilePlan(rep, seed, path, sha, pin is not None, "write")
    if _sha256(path.read_bytes()) == sha:
        return FilePlan(rep, seed, path, sha, pin is not None, "unchanged")
    if pin is None:
        raise RuntimeError(
            f"{path.name} exists with other content and its sha256 is not "
            "pinned. Delete it by hand only if the change is intended."
        )
    # The regenerated content equals the pin: the file on disk is stale.
    return FilePlan(rep, seed, path, sha, True, "replace")


def _fmt_table(df: pd.DataFrame, float_format: str = "{:.4f}") -> list[str]:
    """Render a small DataFrame as indented fixed-width text."""
    text = df.to_string(index=False, float_format=float_format.format)
    return ["  " + line for line in text.splitlines()]


_ACTION_TEXT = {
    "verified": "verified: seed 42 regenerates it byte for byte (not rewritten)",
    "unchanged": "unchanged: identical file kept",
    "write": "written",
    "replace": "rewritten: the file on disk was stale",
}


def _write_log(
    *,
    path: Path,
    cfg: DictConfig,
    spec: RepeatedSplitSpec,
    inputs: dict[str, Path],
    frame: pd.DataFrame,
    splits_by_rep: RepeatedSplits,
    plans: list[FilePlan],
) -> None:
    """Render ``reports/logs/repeated_splits.txt`` (aggregates only)."""
    n = len(frame)
    n_events = int(frame["event"].sum())
    n_carriers = int(frame["APOE4_carrier"].sum())
    composition = fold_composition(splits_by_rep, frame)
    agreement = repetition_agreement(splits_by_rep)
    max_delta = float(composition["max_abs_delta_pp"].max())

    lines: list[str] = [
        "Repeated nested CV splits (ADR-0024, 5 × 5)",
        "=" * 56,
        "",
        f"Run date (UTC)    : {datetime.now(tz=UTC).isoformat()}",
        f"Git SHA (HEAD)    : {_resolve_git_sha()}",
        f"Global seed       : {int(cfg.seed)}",
        f"Seeds (rep 1..{len(spec.seeds)})  : " + ", ".join(str(s) for s in spec.seeds),
        f"Scheme            : {spec.n_outer} outer × {spec.n_inner} inner folds, "
        f"strat = {spec.strat} (ADR-0006)",
        "Inner seed rule   : seed + outer_fold + 1 (make_nested_cv_splits, "
        "unchanged)",
        "Patient data      : stratification labels only (event, APOE4 carrier); "
        "no RIDs in this log",
        "",
        "Inputs (sha256):",
    ]
    for name, p in inputs.items():
        lines.append(f"  {name:11s} {_sha256(p.read_bytes())}  {p.name}")
    lines += [
        "",
        f"Cohort: N = {n}, events {n_events} ({n_events / n:.4f}), APOE4 "
        f"carriers {n_carriers} ({n_carriers / n:.4f})",
    ]
    for e in (0, 1):
        for a in (0, 1):
            count = int(((frame["event"] == e) & (frame["APOE4_carrier"] == a)).sum())
            lines.append(
                f"  stratum (event={e}, carrier={a}): n = {count:3d} "
                f"({count / n:.4f})"
            )

    lines += ["", "1. Split files", "-" * 14]
    for plan in plans:
        pin_txt = "pinned" if plan.pinned else "NOT PINNED"
        lines.append(
            f"  rep {plan.rep}  seed {plan.seed}  {plan.path.name:20s} "
            f"{plan.sha256}  [{pin_txt}] {_ACTION_TEXT[plan.action]}"
        )
    unpinned = [p for p in plans if not p.pinned]
    if unpinned:
        lines += [
            "",
            "  Pin these values in configs/base.yaml (splits.repeated.sha256) "
            "and rerun:",
            *[f"    rep {p.rep}: {p.sha256}" for p in unpinned],
        ]

    rep1 = next(p for p in plans if p.rep == 1)
    checks = [
        (
            f"rep 1 sha256 = ADR-0024 pin ({rep1.sha256[:8]}…{rep1.sha256[-6:]})",
            "MATCH",
        ),
        ("each subject in exactly one outer test fold, every repetition", "OK"),
        ("train and test disjoint, train ∪ test = cohort, every fold", "OK"),
        ("inner folds partition their outer train fold", "OK"),
        ("val_rids empty, RIDs sorted Python ints without repeats", "OK"),
        (f"same {n} subjects in every repetition", "OK"),
        ("repetitions pairwise different (outer test partitions)", "OK"),
        ("files read back with read_repeated_splits (sha256 + validation)", "OK"),
        (
            "stratification: max |Δ| vs cohort over all folds and sides",
            f"{max_delta:.2f} pp (bar ±{_TOLERANCE_PP:.0f} pp)",
        ),
    ]
    width = max(len(item) for item, _ in checks)
    lines += [
        "",
        "2. Checks (any failure stops the script before writing)",
        "-" * 55,
        *[f"  {item:<{width}}  {result}" for item, result in checks],
        "",
        "3. Agreement between repetitions",
        "-" * 32,
        "  Adjusted Rand index of the outer test-fold labels (0 = unrelated "
        "partitions,",
        "  1 = identical). Each pair should be near 0.",
    ]
    lines += _fmt_table(agreement)
    lines += [
        "",
        "4. Stratum composition of every outer fold",
        "-" * 42,
        "  e{event}_a{carrier} = number of subjects of each ADR-0006 stratum; "
        "max_abs_delta_pp =",
        "  largest gap between the fold's event rate, carrier rate or stratum "
        "shares and the",
        "  cohort's. StratifiedKFold gives each fold the same number of subjects "
        "of each",
        "  stratum whatever the seed (the seed only decides which subjects), so "
        "these counts",
        "  repeat in every repetition; who is in each fold changes (section 3).",
    ]
    for rep in sorted(splits_by_rep):
        lines += ["", f"  Repetition {rep} (seed {spec.seeds[rep - 1]})"]
        sub = composition.loc[composition["rep"] == rep].drop(columns="rep")
        lines += _fmt_table(sub)

    lines += [
        "",
        "5. Inner folds (sizes over the outer folds, min–max)",
        "-" * 52,
    ]
    for rep in sorted(splits_by_rep):
        train_sizes = [
            len(inner["train_rids"])
            for fold in splits_by_rep[rep]
            for inner in fold["inner_folds"]
        ]
        val_sizes = [
            len(inner["val_rids"])
            for fold in splits_by_rep[rep]
            for inner in fold["inner_folds"]
        ]
        lines.append(
            f"  rep {rep}: inner train {min(train_sizes)}–{max(train_sizes)}, "
            f"inner val {min(val_sizes)}–{max(val_sizes)} "
            f"({len(train_sizes)} inner folds)"
        )

    ensure_dir(path.parent)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Wrote log to %s", path)


# -----------------------------------------------------------------------------
# Entry point.
# -----------------------------------------------------------------------------


@hydra.main(
    version_base=None, config_path="../configs", config_name="make_repeated_splits"
)
def main(cfg: DictConfig) -> None:
    """Build, check and save the splits of repetitions 2 to 5; write the log."""
    seed = int(cfg.seed)
    set_all_seeds(seed)
    spec = repeated_split_spec(cfg)
    logger.info(
        "Repeated nested CV: %d repetitions (seeds %s), %d outer × "
        "%d inner, strat=%s.",
        len(spec.seeds),
        list(spec.seeds),
        spec.n_outer,
        spec.n_inner,
        spec.strat,
    )

    inputs = {
        "cohort": Path(str(cfg.data.outputs.cohort_parquet)),
        "covariates": Path(str(cfg.data.outputs.covariates_parquet)),
    }
    for name, p in inputs.items():
        if not p.exists():
            raise FileNotFoundError(
                f"Input {name!r} not found at {p}. Run the cohort and covariate "
                "scripts first."
            )
    frame = build_strat_frame(inputs["cohort"], inputs["covariates"])

    splits_by_rep = make_repeated_splits(
        frame,
        spec.seeds,
        n_outer=spec.n_outer,
        n_inner=spec.n_inner,
        strat=spec.strat,
    )
    validate_repeated_splits(splits_by_rep, n_outer=spec.n_outer, n_inner=spec.n_inner)
    cohort_rids = {int(r) for r in frame.index}
    for rep, folds in splits_by_rep.items():
        if {r for fold in folds for r in fold["test_rids"]} != cohort_rids:
            raise RuntimeError(f"Repetition {rep} does not split the cohort frame.")

    # Decide every file before writing any.
    plans = [
        _plan_file(
            rep,
            spec.seeds[rep - 1],
            splits_by_rep[rep],
            spec.paths[rep],
            spec.pinned_sha256[rep],
        )
        for rep in sorted(splits_by_rep)
    ]

    for plan in plans:
        if plan.action not in ("write", "replace"):
            continue
        if plan.action == "replace":
            logger.warning("Repetition %d: replacing a stale %s.", plan.rep, plan.path)
        save_pickle(splits_by_rep[plan.rep], plan.path)
        if _sha256(plan.path.read_bytes()) != plan.sha256:
            raise RuntimeError(
                f"{plan.path.name}: written bytes differ from serialize_splits; "
                "save_pickle and the hash would disagree."
            )
        logger.info("Wrote repetition %d to %s.", plan.rep, plan.path)

    # Read everything back exactly as later tasks will.
    reread = read_repeated_splits(
        spec.paths,
        n_outer=spec.n_outer,
        n_inner=spec.n_inner,
        expected_sha256={plan.rep: plan.sha256 for plan in plans},
    )
    if reread != splits_by_rep:
        raise RuntimeError("Split files read back differ from the splits built.")

    _write_log(
        path=Path(str(cfg.data.outputs.repeated_splits_log)),
        cfg=cfg,
        spec=spec,
        inputs=inputs,
        frame=frame,
        splits_by_rep=splits_by_rep,
        plans=plans,
    )

    unpinned = [plan for plan in plans if not plan.pinned]
    for plan in unpinned:
        logger.warning(
            "Repetition %d sha256 not pinned yet: %s (configs/base.yaml "
            "splits.repeated.sha256).",
            plan.rep,
            plan.sha256,
        )
    logger.info(
        "Repeated splits done: %s.",
        ", ".join(f"rep {p.rep} {p.action}" for p in plans),
    )


if __name__ == "__main__":
    main()
