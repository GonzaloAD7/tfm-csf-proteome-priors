"""Autoencoder and VAE arms over the repeated nested CV.

Runs one arm per call through the nested-CV runner
(:mod:`tfm.training.nested_cv`) and writes its store:

* ``pae_cox``: the pathway autoencoder (:mod:`tfm.models.pathway_ae`) on the
  expert mask, its 30 permuted controls and the 10 co-expression versions
  built on each fit's own train fold (:mod:`tfm.data.coexpression`), with the
  shared Cox ridge head (exact Newton solver);
* ``vae_cox``: the VAE (:mod:`tfm.models.vae`) with the same head on μ.

Tuning, final fits and artifacts are those of
:mod:`tfm.models.representation_arms`. The log holds aggregates only: the
expert mask's (or the VAE's) choice per fold, the search and fit summaries
(failed trials, divergence, early stopping, collapsed latents, dead units),
the check that the permuted family's tuning masks do not outperform the
other permuted masks on the test folds, the model checks (weights outside
the mask, and the autoencoder's validation error against the VAE's when both
stores exist) and the runner's summary. Heavy: it runs for hours, on the
device chosen from the timing run of ``05c_representation_timing.py``.

With ``representation.variant=nopc1`` (Δ_bio⊥, ADR-0025), ``pae_cox`` runs on
the proteome with the train-fold PC1 removed, repetition 1 only, the expert
mask and its 30 permutations, into the store ``pae_cox__nopc1`` with its own
log and its Optuna studies in a folder of their own; the variant is declared
in ``configs/train_representations.yaml`` (:mod:`tfm.training.variants`).

Usage::

    python scripts/06_train_representations.py representation.arm=pae_cox
    python scripts/06_train_representations.py representation.arm=vae_cox
    python scripts/06_train_representations.py representation.arm=pae_cox \
        representation.variant=nopc1
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from tfm.data.repeated_splits import load_repeated_splits
from tfm.evaluation.fold_summary import pooled_vs_within, summarize_fold_table
from tfm.models.representation_arms import (
    PaeMaskSettings,
    PathwayAeCoxArm,
    RepresentationArmSettings,
    VaeCoxArm,
)
from tfm.training.nested_cv import (
    SEED_AVERAGE,
    PredictionStore,
    RunSummary,
    format_run_summary,
    load_cohort_data,
    read_fold_table,
    read_predictions,
    run_nested_cv,
    runner_options_from_config,
    store_from_config,
)
from tfm.training.variants import (
    apply_variant,
    read_variant,
    store_name,
    variant_lines,
)
from tfm.utils.io import ensure_dir
from tfm.utils.logging import get_logger
from tfm.utils.seeds import set_all_seeds

logger = get_logger(__name__)

#: The two arms of the script.
ARMS: tuple[str, ...] = ("pae_cox", "vae_cox")


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_bytes(text.encode("utf-8"))


def _plain(node: Any) -> Any:
    return (
        OmegaConf.to_container(node, resolve=True)
        if OmegaConf.is_config(node)
        else node
    )


def representation_settings(
    block: DictConfig, n_trials: int, base_seed: int
) -> RepresentationArmSettings:
    """The arms' settings from ``representation``, the model's ``n_trials`` and
    the global seed (the early-stopping splits)."""
    optuna_dir = block.get("optuna_dir")
    return RepresentationArmSettings(
        alphas=tuple(float(a) for a in block.alphas),
        n_trials=int(n_trials),
        n_startup_trials=int(block.n_startup_trials),
        tuning_seed=int(block.tuning_seed),
        base_seed=int(base_seed),
        device=str(block.device),
        near_zero_variance=float(block.near_zero_variance),
        optuna_dir=None if optuna_dir is None else str(optuna_dir),
    )


def pae_mask_ids(masks: DictConfig, reps: Sequence[int]) -> dict[int, list[str]]:
    """The expert mask, ``perm_s0001``… and ``coexp_v01``… in every repetition."""
    ids = [str(masks.expert)]
    ids += [f"perm_s{k:04d}" for k in range(1, int(masks.n_permutations) + 1)]
    ids += [f"coexp_v{v:02d}" for v in range(1, int(masks.coexp_versions) + 1)]
    return {int(rep): list(ids) for rep in reps}


def make_arm(cfg: DictConfig) -> PathwayAeCoxArm | VaeCoxArm:
    """The arm of ``representation.arm`` with its settings."""
    block = cfg.representation
    name = str(block.arm)
    if name == "pae_cox":
        masks = block.masks
        coexp = int(masks.coexp_versions) > 0
        return PathwayAeCoxArm(
            _plain(cfg.model),
            PaeMaskSettings(
                masks_dir=str(masks.masks_dir),
                expert=str(masks.expert),
                permuted_tuning=tuple(str(m) for m in masks.permuted_tuning),
                coexp_dir=str(masks.coexp_dir) if coexp else None,
                coexp_tuning_version=int(masks.coexp_tuning_version),
                coexp_on_miss=str(masks.coexp_on_miss),
            ),
            representation_settings(block, int(cfg.model.n_trials), int(cfg.seed)),
        )
    if name == "vae_cox":
        return VaeCoxArm(
            _plain(cfg.vae_model),
            representation_settings(block, int(cfg.vae_model.n_trials), int(cfg.seed)),
        )
    raise ValueError(f"representation.arm must be one of {ARMS}; got {name!r}.")


def _params(table: pd.DataFrame) -> list[dict[str, Any]]:
    return [json.loads(p) for p in table["params"]]


def family_lines(table: pd.DataFrame, family_of: Mapping[str, str]) -> list[str]:
    """Search summaries per tuning family (one tuning per family and fold)."""
    lines = ["Hyperparameter search (Optuna TPE; one study per family and outer fold):"]
    frame = table.assign(family=table["mask_id"].map(family_of))
    for family, rows in frame.groupby("family", sort=False):
        first = rows.drop_duplicates(["rep", "outer_fold"])
        params = _params(first)
        n_trials = [len(p["trial_values"]) for p in params]
        failed = sum(int(p["n_failed_trials"]) for p in params)
        fallback = sum(bool(p["fallback"]) for p in params)
        best = [p["best_trial"] for p in params]
        alphas = pd.Series([p["alpha"] for p in params]).value_counts().sort_index()
        lines += [
            f"  {family}: {len(params)} studies of {min(n_trials)}-{max(n_trials)} "
            f"trials; tuning fits per trial {params[0]['n_tuning_fits']} (masks "
            f"{', '.join(params[0].get('tuning_masks', ['none']))}); failed trials "
            f"{failed}; studies on the config's fallback {fallback}; best trial "
            f"median {float(np.median(best)):g} (0-based)",
            "    alpha chosen: "
            + ", ".join(f"{a:g}: {int(n)}" for a, n in alphas.items()),
        ]
        hp = pd.DataFrame([p["hp"] for p in params])
        for column in hp.columns:
            values = hp[column]
            if values.nunique() <= 4:
                counts = values.value_counts().sort_index()
                text = ", ".join(f"{v}: {int(n)}" for v, n in counts.items())
            else:
                text = (
                    f"median {values.median():.3g} "
                    f"({values.min():.3g}-{values.max():.3g})"
                )
            lines.append(f"    {column}: {text}")
    return lines


def fit_lines(fits: pd.DataFrame, family_of: Mapping[str, str]) -> list[str]:
    """Final fits: early stopping, divergence, collapsed latents, mask, timing."""
    frame = fits.assign(family=fits["mask_id"].map(family_of))
    lines = ["Final fits (one per mask and model seed, on the outer train folds):"]
    for family, rows in frame.groupby("family", sort=False):
        lines.append(
            f"  {family}: {len(rows)} fits; diverged {int(rows['diverged'].sum())}; "
            f"stopped early {int(rows['stopped_early'].sum())}; epochs median "
            f"{rows['n_epochs'].median():g} ({int(rows['n_epochs'].min())}-"
            f"{int(rows['n_epochs'].max())}); latents with variance below the "
            f"threshold: share median {rows['near_zero_share'].median():.3f}, max "
            f"{rows['near_zero_share'].max():.3f}; seconds per fit median "
            f"{rows['seconds'].median():.1f}"
        )
        if "max_abs_outside_mask" in rows:
            lines.append(
                "    Mask check: largest |weight| outside the mask over these fits "
                f"{float(rows['max_abs_outside_mask'].max()):g} (must be 0)"
            )
        if "n_dropped" in rows and int(rows["n_dropped"].max()) > 0:
            lines.append(
                "    proteins left out by the mask (co-expression coverage): "
                f"{int(rows['n_dropped'].min())}-{int(rows['n_dropped'].max())}"
            )
        if "dead_hidden_encoder" in rows:
            lines.append(
                "    dead hidden units, share median: encoder "
                f"{rows['dead_hidden_encoder'].median():.3f}, decoder "
                f"{rows['dead_hidden_decoder'].median():.3f}"
            )
    devices = sorted(set(fits["device"]))
    threads = sorted({int(t) for t in fits["threads"]})
    lines.append(f"  device {devices}; threads {threads}")
    return lines


def permuted_tuning_check(table: pd.DataFrame, tuning: Sequence[str]) -> list[str]:
    """Check: the tuning masks of the permuted family do not outperform the
    others on the test folds (mean Harrell C per fold, both groups)."""
    perm = table[table["mask_id"].str.match(r"^perm_s\d{4}$")]
    if perm.empty or not set(tuning) & set(perm["mask_id"]):
        return ["Permuted tuning masks against the others: no permuted mask run."]
    perm = perm.assign(tuning=perm["mask_id"].isin(tuning))
    grouped = (
        perm.groupby(["rep", "outer_fold", "tuning"])["c_harrell"].mean().unstack()
    )
    if True not in grouped or False not in grouped:
        return ["Permuted tuning masks against the others: one group is empty."]
    gap = grouped[True] - grouped[False]
    return [
        "Permuted tuning masks against the other permuted masks (check;",
        "mean test Harrell C per fold, tuning minus others):",
        f"  {len(gap)} folds: mean {gap.mean():+.4f}, min {gap.min():+.4f}, max "
        f"{gap.max():+.4f}; tuning masks ahead in {int((gap > 0).sum())} folds",
    ]


def reconstruction_lines(
    store: PredictionStore, ratio: float, expert: str
) -> list[str]:
    """Reconstruction check: the expert autoencoder's validation error against
    the VAE's (outer fits of repetition 1, mean over folds and seeds)."""
    paths = {a: store.artifact_path(a, "fit") for a in ARMS}
    if not all(p.exists() for p in paths.values()):
        return ["Reconstruction check: needs both stores (pae_cox and vae_cox)."]
    pae = pd.read_parquet(paths["pae_cox"])
    vae = pd.read_parquet(paths["vae_cox"])
    pae = pae[(pae["mask_id"] == expert) & (pae["rep"] == 1)]
    vae = vae[vae["rep"] == 1]
    if pae.empty or vae.empty:
        return ["Reconstruction check: repetition 1 missing in a store."]
    a, b = float(pae["best_val_error"].mean()), float(vae["best_val_error"].mean())
    verdict = "PASS" if a <= ratio * b else "FAIL"
    return [
        "Reconstruction check (repetition 1, outer fits, mean validation error):",
        f"  pathway autoencoder ({expert}) {a:.4f}; VAE {b:.4f}; ratio {a / b:.3f} "
        f"(at most {ratio:g}): {verdict}",
    ]


def chosen_lines(table: pd.DataFrame, mask: str) -> list[str]:
    """One line per fold of ``mask``: hyperparameters, α, inner C, test C."""
    rows = table[table["mask_id"] == mask].sort_values(["rep", "outer_fold"])
    lines = []
    for row in rows.itertuples(index=False):
        params = json.loads(str(row.params))
        hp = ", ".join(
            f"{k} {v:.3g}" if isinstance(v, float) else f"{k} {v}"
            for k, v in params["hp"].items()
        )
        inner_c = params["inner_c"][int(params["alpha_index"])]
        lines.append(
            f"  rep {int(row.rep)} fold {int(row.outer_fold)}: {hp}; alpha "
            f"{float(params['alpha']):g}; inner C "
            f"{(float(inner_c) if inner_c is not None else float('nan')):.4f}; test C "
            f"{float(row.c_harrell):.4f}"
        )
    return lines


def _summary_lines(summary: pd.DataFrame) -> list[str]:
    header = (
        f"{'rep':>5}{'folds':>7}{'pairs':>9}{'C_w':>9}{'C min':>9}{'C max':>9}"
        f"{'Uno C':>9}{'AUC 24':>9}{'AUC 36':>9}"
    )
    lines = [header, "-" * len(header)]
    for row in summary.itertuples(index=False):
        lines.append(
            f"{row.rep!s:>5}{int(row.n_folds):>7}{int(row.n_comparable):>9}"
            f"{row.c_w:>9.4f}{row.c_fold_min:>9.4f}{row.c_fold_max:>9.4f}"
            f"{row.uno_c:>9.4f}{row.auc_24:>9.4f}{row.auc_36:>9.4f}"
        )
    return lines


def run_representation_arm(
    cfg: DictConfig, *, base_yaml: Path | None = None
) -> RunSummary:
    """Run ``representation.arm`` over the repeated nested CV.

    With ``representation.variant`` set, the variant's overrides
    are merged into the config first, the fold pipeline removes the
    train-fold PC1 if the variant says so, and the store, the log and the
    folder of the Optuna studies are named after the variant's store
    (``<arm>__<variant>``), so the main analysis's files are never touched.

    Args:
        cfg: The composed config (``configs/train_representations.yaml``).
        base_yaml: Versioned config holding Gate G0 (tests only).

    Returns:
        The runner's summary (aggregates only).

    Raises:
        G0NotPassedError: If Gate G0 is closed (nothing is read or written).
    """
    arm_name = str(cfg.representation.arm)
    variant = read_variant(cfg.representation, arm_name)
    cfg = apply_variant(cfg, variant)
    name = store_name(arm_name, variant)
    if variant is not None and cfg.representation.get("optuna_dir") is not None:
        # The variant's studies never replace the main analysis's files.
        cfg.representation.optuna_dir = str(
            Path(str(cfg.representation.optuna_dir)) / name
        )
    block = cfg.representation
    reps = [int(r) for r in block.reps]
    mode: Literal["merge", "replace"] = (
        "replace" if str(block.store_mode) == "replace" else "merge"
    )
    if str(block.store_mode) not in ("merge", "replace"):
        raise ValueError("representation.store_mode must be merge or replace.")
    data = load_cohort_data(cfg, with_proteomics=True, base_yaml=base_yaml)
    assert data.proteome is not None
    arm = make_arm(cfg)
    if arm.name != arm_name:
        raise RuntimeError(f"make_arm built {arm.name!r}, not {arm_name!r}.")
    expert = str(block.masks.expert) if arm_name == "pae_cox" else "none"
    mask_ids: Any = (
        pae_mask_ids(block.masks, reps) if arm_name == "pae_cox" else ["none"]
    )
    outer = block.get("outer_folds")
    splits = load_repeated_splits(cfg)
    store = store_from_config(cfg)
    remove_pc1 = variant is not None and variant.remove_pc1
    options = runner_options_from_config(cfg, remove_pc1=remove_pc1)
    summary = run_nested_cv(
        arm,
        splits,
        reps,
        data=data,
        store=store,
        options=options,
        mask_ids=mask_ids,
        seeds=[int(s) for s in block.seeds],
        n_jobs=int(cfg.nested_cv.n_jobs),
        outer_folds=None if outer is None else [int(k) for k in outer],
        store_name=name,
        mode=mode,
        resume=bool(block.get("resume", False)),
    )

    table = read_fold_table(store, name)
    fits = pd.read_parquet(store.artifact_path(name, "fit"))
    if isinstance(arm, PathwayAeCoxArm):
        family_of = {m: arm.tuning_group(m) for m in table["mask_id"].unique()}
    else:
        family_of = {m: "vae" for m in table["mask_id"].unique()}
    main = table[table["mask_id"] == expert]
    predictions = read_predictions(store, name)
    main_predictions = predictions[
        (predictions["mask_id"] == expert) & (predictions["seed"] == SEED_AVERAGE)
    ]
    pooled = pooled_vs_within(main_predictions, data.labels)
    runner_lines = [
        line
        for line in format_run_summary(summary).rstrip("\n").split("\n")
        if not line.startswith("    mask ") or f"mask {expert} " in line
    ]
    title = "the pathway autoencoder" if arm_name == "pae_cox" else "the VAE"
    main_label = f"the expert mask ({expert})" if arm_name == "pae_cox" else "the VAE"
    stamp = datetime.now(UTC).isoformat(timespec="seconds")
    heading = (
        f"Representation arm — {title} + Cox ridge (arm {arm_name!r}) over the "
        "repeated nested CV"
        if variant is None
        else f"Representation arm — {title} + Cox ridge (arm {arm_name!r}), variant "
        f"{variant.name!r} (store {name!r})"
    )
    reconstruction = (
        reconstruction_lines(
            store, float(block.reconstruction_ratio), str(block.masks.expert)
        )
        if variant is None
        else ["Reconstruction check: main analysis only (not run for a variant)."]
    )
    lines = [
        heading,
        "=" * 72,
        f"Run (UTC)        : {stamp}",
        f"Git SHA (HEAD)   : {_git_sha()}",
        f"Seed             : {int(cfg.seed)}",
        f"Gate G0          : {data.gate.reason if data.gate else 'not read'}",
        *variant_lines(variant, arm_name),
        f"Repetitions run  : {reps}; outer folds "
        f"{outer if outer is not None else 'all'} (store mode {mode!r}); in the store: "
        f"{sorted(int(r) for r in table['rep'].unique())}",
        f"Cohort           : {data.n} patients, "
        f"{int(data.labels['event'].sum())} events; proteome "
        f"{data.proteome.X_log2.shape[1]} aptamers",
        f"Data fingerprint : {data.fingerprint}",
        f"Masks            : {len(table['mask_id'].unique())} "
        f"({', '.join(sorted(set(family_of.values())))})",
        f"Device           : {block.device}; model seeds {list(block.seeds)}; tuning "
        f"seed {int(block.tuning_seed)}",
        f"Settings         : {json.dumps(arm.settings.as_config())}",
        "",
        f"Chosen per fold for {main_label}:",
        *chosen_lines(table, expert),
        "",
        *family_lines(table, family_of),
        "",
        *fit_lines(fits, family_of),
        "",
        *(
            permuted_tuning_check(table, list(block.masks.permuted_tuning))
            if arm_name == "pae_cox"
            else []
        ),
        "",
        *reconstruction,
        "",
        f"{main_label[0].upper()}{main_label[1:]}, per repetition and over every fold:",
        "",
        *_summary_lines(summarize_fold_table(main)),
        "",
        "Rank-pooled C next to C_w (exploratory): "
        + ", ".join(
            f"rep {int(r.rep)} {r.c_pooled - r.c_w:+.4f}"
            for r in pooled.itertuples(index=False)
        ),
        "",
        f"Runner (C_w lines of {main_label} only; every mask is in the fold table)",
        "------",
        *runner_lines,
    ]
    log_path = Path(str(block.outputs.arm_log).format(arm=name))
    _write_text(log_path, "\n".join(lines) + "\n")
    logger.info("Wrote the arm log to %s", log_path)
    return summary


@hydra.main(
    version_base=None, config_path="../configs", config_name="train_representations"
)
def main(cfg: DictConfig) -> None:
    """Run the requested representation arm."""
    set_all_seeds(int(cfg.seed))
    logger.info(
        "Representation arm %r (seed=%d)", str(cfg.representation.arm), int(cfg.seed)
    )
    run_representation_arm(cfg)


if __name__ == "__main__":
    main()
