"""Time whole fits of the representation models (synthetic, pre-G0).

Reads the composition config ``configs/representation_timing.yaml`` and,
with the training loops of :mod:`tfm.training.representations`, fits at the
real size:

* the pathway autoencoder (expert mask, 5,305 assigned proteins + the dense
  block of 1,700) with early stopping, over a grid of learning rates and
  batch sizes, on an outer and an inner training fold;
* the VAE (7,005 proteins) with early stopping, over learning rates and
  ``beta``, on the same two fold sizes;
* the pathway autoencoder trained to convergence (stability analysis).

Outputs ``reports/tables/representation_timing.csv`` (one row per fit:
epochs, steps, seconds, stopping) and ``reports/logs/representation_timing.txt``
(machine, settings, medians and the arithmetic extrapolation to the planned
fit counts of the config).

Inputs: the expert mask and the dense-block rows (pathway metadata, both
sha256-checked against the mask manifest). The proteome is synthetic
(a random factor model) and the events are random flags that only stratify
the early-stopping split: no patient value and no outcome is read, so the
script runs before G0 (ADR-0017, ADR-0028).

Devices: ``representation_timing.device`` is ``cpu``
or ``mps`` (an Apple-silicon GPU); every model is built on the CPU and moved
there. Before the timing fits, each model is fitted twice for a few epochs on
that device to check that the weights are bit-identical, and once on the CPU
to log how far the device moves them. ``representation_timing.suffix`` keeps
the outputs of another machine or device apart (e.g. ``_mac_mps_1``).
"""

from __future__ import annotations

import subprocess
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import hydra
import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from omegaconf import DictConfig, OmegaConf

from tfm.data.masks import sha256_file
from tfm.models.pathway_ae import PathwayAutoencoder
from tfm.models.tabpfn_local import machine_summary, resolve_device
from tfm.models.vae import VAE
from tfm.training.representations import (
    ConvergenceSettings,
    EarlyStoppingSettings,
    check_device,
    init_generator,
    train_representation,
    train_to_convergence,
)
from tfm.utils.io import ensure_dir
from tfm.utils.logging import get_logger
from tfm.utils.seeds import set_all_seeds

logger = get_logger(__name__)

TABLE_COLUMNS: tuple[str, ...] = (
    "job",
    "model",
    "loop",
    "size",
    "n_rows",
    "n_fit",
    "n_val",
    "lr",
    "batch_size",
    "beta",
    "seed",
    "n_epochs",
    "best_epoch",
    "stopped_early",
    "converged",
    "diverged",
    "n_steps",
    "seconds",
    "seconds_per_epoch",
    "ms_per_step",
    "error",
    "relative_change",
    "max_abs_outside_mask",
    "threads",
)


def _resolve_git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


# -----------------------------------------------------------------------------
# Inputs.
# -----------------------------------------------------------------------------


def load_mask(
    masks_dir: Path, mask: str, unassigned: str
) -> tuple[sp.csr_matrix, np.ndarray, dict[str, str]]:
    """Read a mask and the dense-block rows, each checked against the manifest.

    Returns:
        The mask (boolean CSR, 7,005 x K), the dense-block row indices and the
        sha256 of the two files.
    """
    manifest = pd.read_csv(masks_dir / "manifest.csv")
    pinned = dict(zip(manifest["file"], manifest["sha256"], strict=True))
    files = {"mask": f"{mask}.npz", "unassigned": unassigned}
    hashes: dict[str, str] = {}
    for role, file in files.items():
        digest = sha256_file(masks_dir / file)
        if pinned.get(file) != digest:
            raise ValueError(f"{file} differs from its sha256 in manifest.csv.")
        hashes[role] = digest
    matrix = sp.load_npz(masks_dir / files["mask"]).tocsr()
    rows = np.load(masks_dir / files["unassigned"])
    return matrix, rows, hashes


def synthetic_proteome(
    n: int,
    n_features: int,
    factor_shares: Sequence[float],
    n_minor_factors: int,
    minor_share: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """A z-scored random factor model, float32 ``(n, n_features)``.

    Factor k contributes about ``share_k`` of the variance of every column on
    average; the rest is independent noise. Columns are standardized on the
    rows generated (the "train fold"), as the fold pipeline does.
    """
    shares = [float(s) for s in factor_shares]
    shares += (
        [minor_share / n_minor_factors] * n_minor_factors if n_minor_factors else []
    )
    explained = sum(shares)
    if not 0.0 < explained < 1.0:
        raise ValueError(f"the factor shares must add to (0, 1); got {explained}")
    scale = np.sqrt(np.asarray(shares))
    factors = rng.standard_normal((n, scale.size))
    loadings = rng.standard_normal((scale.size, n_features)) * scale[:, None]
    noise = rng.standard_normal((n, n_features)) * np.sqrt(1.0 - explained)
    x = factors @ loadings + noise
    x = (x - x.mean(axis=0)) / x.std(axis=0)
    result: np.ndarray = x.astype(np.float32)
    return result


def synthetic_events(n: int, rate: float, rng: np.random.Generator) -> np.ndarray:
    """Random event flags (only the split's stratification reads them)."""
    return rng.random(n) < rate


# -----------------------------------------------------------------------------
# Jobs.
# -----------------------------------------------------------------------------


def timing_jobs(block: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The fits to time; convergence fits first (the longest)."""
    jobs: list[dict[str, Any]] = []
    for lr in block["convergence"]["lrs"]:
        for batch in block["convergence"]["batch_sizes"]:
            for seed in block["convergence"]["seeds"]:
                jobs.append(
                    {
                        "model": "pathway_ae",
                        "loop": "convergence",
                        "size": "outer",
                        "lr": float(lr),
                        "batch_size": int(batch),
                        "beta": float("nan"),
                        "seed": int(seed),
                    }
                )
    pae = block["pathway_ae"]
    for size in pae["sizes"]:
        for lr in pae["lrs"]:
            for batch in pae["batch_sizes"]:
                for seed in pae["seeds"]:
                    jobs.append(
                        {
                            "model": "pathway_ae",
                            "loop": "early_stopping",
                            "size": str(size),
                            "lr": float(lr),
                            "batch_size": int(batch),
                            "beta": float("nan"),
                            "seed": int(seed),
                        }
                    )
    vae = block["vae"]
    for size in vae["sizes"]:
        for lr in vae["lrs"]:
            for beta in vae["betas"]:
                for seed in vae["seeds"]:
                    jobs.append(
                        {
                            "model": "vae",
                            "loop": "early_stopping",
                            "size": str(size),
                            "lr": float(lr),
                            "batch_size": -1,  # the VAE config's batch size
                            "beta": float(beta),
                            "seed": int(seed),
                        }
                    )
    for index, job in enumerate(jobs):
        job["job"] = index
    return jobs


def build_model(
    name: str,
    n_features: int,
    mask: sp.csr_matrix,
    unassigned: np.ndarray,
    pae_cfg: Mapping[str, Any],
    vae_cfg: Mapping[str, Any],
    seed: int,
    device: str,
    beta: float | None = None,
) -> torch.nn.Module:
    """Build a model on the CPU from its seed and move it to ``device``."""
    model: torch.nn.Module
    if name == "pathway_ae":
        model = PathwayAutoencoder.from_config(
            pae_cfg, mask, unassigned, generator=init_generator(seed)
        )
    else:
        model = VAE.from_config(
            vae_cfg, n_features, beta=beta, generator=init_generator(seed)
        )
    return model.to(device)


def _cpu_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}


def _global_rng_state(device: str) -> torch.Tensor:
    """State of the global generator that draws the training noise on ``device``."""
    if device == "mps":
        state: torch.Tensor = torch.mps.get_rng_state()
        return state
    return torch.get_rng_state()


def _short_fit(
    name: str,
    x: np.ndarray,
    mask: sp.csr_matrix,
    unassigned: np.ndarray,
    pae_cfg: Mapping[str, Any],
    vae_cfg: Mapping[str, Any],
    *,
    device: str,
    seed: int,
    settings: ConvergenceSettings,
) -> tuple[dict[str, torch.Tensor], list[float], bool]:
    """One capped convergence fit: final weights (on the CPU), losses, and
    whether the device's global generator was left as it was."""
    model = build_model(
        name, x.shape[1], mask, unassigned, pae_cfg, vae_cfg, seed, device
    )
    before = _global_rng_state(device)
    result = train_to_convergence(model, x, seed=seed, settings=settings)
    restored = torch.equal(before, _global_rng_state(device))
    return _cpu_state(model), result.losses.tolist(), restored


def determinism_check(
    x: np.ndarray,
    mask: sp.csr_matrix,
    unassigned: np.ndarray,
    pae_cfg: Mapping[str, Any],
    vae_cfg: Mapping[str, Any],
    *,
    device: str,
    seed: int,
    epochs: int,
    threads: int,
) -> dict[str, str]:
    """Fit each model twice on ``device`` (and once on the CPU) for a few epochs.

    Uses :func:`train_to_convergence` capped at ``epochs`` with each model's
    default learning rate and batch size (the VAE's noise and dropout are
    drawn in every epoch, warm-up or not).

    Returns:
        One line per model: whether the two fits on ``device`` give
        bit-identical weights and losses, whether the global generator of the
        device is left as it was, and (device other than the CPU) the largest
        absolute difference of a weight against the same fit on the CPU.
    """
    previous = torch.get_num_threads()
    torch.set_num_threads(threads)
    lines: dict[str, str] = {}
    try:
        for name in ("pathway_ae", "vae"):
            cfg = pae_cfg if name == "pathway_ae" else vae_cfg
            settings = ConvergenceSettings(
                lr=float(cfg["lr"]),
                batch_size=int(cfg["batch_size"]),
                max_epochs=epochs,
            )
            inputs = (name, x, mask, unassigned, pae_cfg, vae_cfg)
            first, losses_a, restored_a = _short_fit(
                *inputs, device=device, seed=seed, settings=settings
            )
            second, losses_b, restored_b = _short_fit(
                *inputs, device=device, seed=seed, settings=settings
            )
            identical = losses_a == losses_b and all(
                torch.equal(first[key], second[key]) for key in first
            )
            line = (
                f"{epochs} epochs on {device}: identical weights and losses in 2 fits "
                f"{identical}; global generator restored {restored_a and restored_b}"
            )
            if device != "cpu":
                reference, _, _ = _short_fit(
                    *inputs, device="cpu", seed=seed, settings=settings
                )
                difference = max(
                    float((first[key] - reference[key]).abs().max())
                    for key in first
                    if first[key].is_floating_point()
                )
                line += f"; max |weight difference| against cpu {difference:.3g}"
            lines[name] = line
    finally:
        torch.set_num_threads(previous)
    return lines


def run_job(
    job: Mapping[str, Any],
    data: Mapping[str, tuple[np.ndarray, np.ndarray]],
    mask: sp.csr_matrix,
    unassigned: np.ndarray,
    pae_cfg: Mapping[str, Any],
    vae_cfg: Mapping[str, Any],
    fold_key: tuple[int, int, int | None],
    base_seed: int,
    threads: int,
    device: str = "cpu",
) -> dict[str, Any]:
    """Build one model, fit it with the loop of the job and report the fit."""
    torch.set_num_threads(threads)
    x, events = data[job["size"]]
    seed = int(job["seed"])
    row: dict[str, Any] = {key: job[key] for key in ("job", "model", "loop", "size")}
    row.update(lr=job["lr"], beta=job["beta"], seed=seed, n_rows=int(x.shape[0]))
    if job["model"] == "pathway_ae":
        batch = int(job["batch_size"])
        beta = None
    else:
        batch = int(vae_cfg["batch_size"])
        beta = float(job["beta"])
    model = build_model(
        str(job["model"]),
        x.shape[1],
        mask,
        unassigned,
        pae_cfg,
        vae_cfg,
        seed,
        device,
        beta=beta,
    )
    row["batch_size"] = batch
    t0 = time.perf_counter()
    if job["loop"] == "convergence":
        settings = ConvergenceSettings.from_config(
            pae_cfg, lr=job["lr"], batch_size=batch
        )
        conv = train_to_convergence(model, x, seed=seed, settings=settings)
        row.update(
            n_fit=int(x.shape[0]),
            n_val=0,
            n_epochs=conv.n_epochs,
            best_epoch=-1,
            stopped_early=False,
            converged=conv.converged,
            diverged=conv.diverged,
            n_steps=conv.n_steps,
            error=conv.final_loss,
            relative_change=conv.relative_change,
            threads=conv.threads,
        )
    else:
        cfg = pae_cfg if job["model"] == "pathway_ae" else vae_cfg
        settings_es = EarlyStoppingSettings.from_config(
            cfg, lr=job["lr"], batch_size=batch
        )
        fit = train_representation(
            model,
            x,
            events,
            fold_key=fold_key,
            seed=seed,
            base_seed=base_seed,
            settings=settings_es,
        )
        row.update(
            n_fit=fit.n_fit,
            n_val=fit.n_val,
            n_epochs=fit.n_epochs,
            best_epoch=fit.best_epoch,
            stopped_early=fit.stopped_early,
            converged=False,
            diverged=fit.diverged,
            n_steps=fit.n_steps,
            error=fit.best_val_error,
            relative_change=float("nan"),
            threads=fit.threads,
        )
    seconds = time.perf_counter() - t0
    row["seconds"] = seconds
    row["seconds_per_epoch"] = seconds / max(row["n_epochs"], 1)
    row["ms_per_step"] = 1000.0 * seconds / max(row["n_steps"], 1)
    row["max_abs_outside_mask"] = (
        model.max_abs_outside_mask()
        if isinstance(model, PathwayAutoencoder)
        else float("nan")
    )
    return row


# -----------------------------------------------------------------------------
# Summary.
# -----------------------------------------------------------------------------


def fit_medians(table: pd.DataFrame) -> pd.DataFrame:
    """Median seconds, epochs and steps per (model, loop, size)."""
    grouped = table.groupby(["model", "loop", "size"], sort=True)
    return grouped.agg(
        fits=("seconds", "size"),
        median_seconds=("seconds", "median"),
        max_seconds=("seconds", "max"),
        median_epochs=("n_epochs", "median"),
        median_ms_per_step=("ms_per_step", "median"),
    ).reset_index()


def budget_estimate(
    medians: pd.DataFrame, budget: Mapping[str, int], n_jobs: int
) -> pd.DataFrame:
    """Fit counts of the design times the median (and maximum) measured fit.

    An arithmetic estimate: the fits on the real proteome may stop at other
    epochs, and the maximum over the grid is the pessimistic case.
    """
    lookup = {
        (row.model, row.loop, row.size): row for row in medians.itertuples(index=False)
    }
    items = [
        ("pae_tuning_inner", ("pathway_ae", "early_stopping", "inner")),
        ("pae_final_outer", ("pathway_ae", "early_stopping", "outer")),
        ("pae_inner_predictions", ("pathway_ae", "early_stopping", "inner")),
        ("vae_tuning_inner", ("vae", "early_stopping", "inner")),
        ("vae_final_outer", ("vae", "early_stopping", "outer")),
        ("stability_convergence", ("pathway_ae", "convergence", "outer")),
    ]
    rows = []
    for name, key in items:
        if name not in budget or key not in lookup:
            continue
        fits = int(budget[name])
        median = float(lookup[key].median_seconds)
        worst = float(lookup[key].max_seconds)
        rows.append(
            {
                "block": name,
                "fits": fits,
                "median_seconds": median,
                "cpu_hours_median": fits * median / 3600.0,
                "cpu_hours_max": fits * worst / 3600.0,
                "wall_hours_median": fits * median / 3600.0 / n_jobs,
            }
        )
    return pd.DataFrame(rows)


def _format_table(frame: pd.DataFrame, floatfmt: str = "{:.4g}") -> list[str]:
    def fmt(value: Any) -> str:
        if isinstance(value, float | np.floating):
            return floatfmt.format(value)
        return str(value)

    columns = list(frame.columns)
    cells = [[fmt(v) for v in row] for row in frame.itertuples(index=False)]
    widths = [
        max(len(str(c)), *(len(r[i]) for r in cells)) if cells else len(str(c))
        for i, c in enumerate(columns)
    ]
    lines = ["  ".join(str(c).rjust(w) for c, w in zip(columns, widths, strict=True))]
    lines += [
        "  ".join(v.rjust(w) for v, w in zip(r, widths, strict=True)) for r in cells
    ]
    return lines


def write_log(
    path: Path,
    *,
    table: pd.DataFrame,
    medians: pd.DataFrame,
    budget: pd.DataFrame,
    header: Mapping[str, str],
) -> None:
    """Write the log: provenance, every fit, the medians and the estimate."""
    lines = ["Whole-fit timing of the representation models", ""]
    lines += [f"{key}: {value}" for key, value in header.items()]
    lines += [
        "",
        "Fits (one row per fit; error = best validation error or",
        "final loss):",
    ]
    shown = table[
        [
            "job",
            "model",
            "loop",
            "size",
            "n_fit",
            "lr",
            "batch_size",
            "beta",
            "n_epochs",
            "best_epoch",
            "stopped_early",
            "converged",
            "diverged",
            "seconds",
            "ms_per_step",
            "error",
            "max_abs_outside_mask",
        ]
    ]
    lines += _format_table(shown)
    lines += ["", "Medians per model, loop and fold size:"]
    lines += _format_table(medians)
    lines += [
        "",
        "Estimate (arithmetic: design fit counts x measured seconds; synthetic",
        "data, so the real fits may stop at other epochs):",
    ]
    lines += _format_table(budget)
    lines.append("")
    ensure_dir(path.parent)
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


# -----------------------------------------------------------------------------
# Entry point.
# -----------------------------------------------------------------------------


def run_timing(cfg: DictConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run every timing job of the config and write the table and the log."""
    block = cfg.representation_timing
    device = check_device(resolve_device(str(block.get("device", "cpu")))).type
    masks_dir = Path(str(block.masks_dir))
    mask, unassigned, hashes = load_mask(
        masks_dir, str(block.mask), str(block.unassigned)
    )
    rng = np.random.default_rng(int(cfg.seed))
    syn = block.synthetic
    n_features = int(syn.n_features)
    if mask.shape[0] != n_features:
        raise ValueError(
            f"the mask has {mask.shape[0]} rows, the config {n_features} features"
        )
    data: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for size, n in block.sizes.items():
        x = synthetic_proteome(
            int(n),
            n_features,
            list(syn.factor_shares),
            int(syn.n_minor_factors),
            float(syn.minor_share),
            rng,
        )
        data[str(size)] = (x, synthetic_events(int(n), float(syn.event_rate), rng))
    pae_cfg = OmegaConf.to_container(cfg.model, resolve=True)
    vae_cfg = OmegaConf.to_container(cfg.vae_model, resolve=True)
    assert isinstance(pae_cfg, dict) and isinstance(vae_cfg, dict)
    rep, outer, inner = list(block.fold_key)
    fold_key = (int(rep), int(outer), None if inner is None else int(inner))
    jobs = timing_jobs(OmegaConf.to_container(block, resolve=True))  # type: ignore[arg-type]
    n_jobs = int(block.n_jobs)
    threads = int(block.threads_per_worker)
    check = block.get("determinism_check")
    determinism: dict[str, str] = {}
    if check is not None:
        logger.info("Determinism check on %s.", device)
        determinism = determinism_check(
            data[str(check.size)][0],
            mask,
            unassigned,
            pae_cfg,
            vae_cfg,
            device=device,
            seed=0,
            epochs=int(check.epochs),
            threads=threads,
        )
        for name, line in determinism.items():
            logger.info("Determinism %s: %s", name, line)
    logger.info(
        "Timing %d fits on %s with %d workers x %d thread(s).",
        len(jobs),
        device,
        n_jobs,
        threads,
    )
    t0 = time.perf_counter()
    rows = joblib.Parallel(
        n_jobs=n_jobs, backend="loky", inner_max_num_threads=threads
    )(
        joblib.delayed(run_job)(
            job,
            data,
            mask,
            unassigned,
            pae_cfg,
            vae_cfg,
            fold_key,
            int(cfg.seed),
            threads,
            device,
        )
        for job in jobs
    )
    wall = time.perf_counter() - t0
    table = pd.DataFrame(rows, columns=list(TABLE_COLUMNS)).sort_values("job")
    medians = fit_medians(table)
    budget = budget_estimate(medians, dict(block.budget), n_jobs)

    table_path = Path(str(block.table))
    ensure_dir(table_path.parent)
    table.to_csv(table_path, index=False, lineterminator="\n", float_format="%.6g")
    machine = machine_summary()
    header = {
        "date": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "git_head": _resolve_git_sha(),
        "machine": f"{machine['cpu']}, {machine['logical_cores']} logical cores, "
        f"{machine['ram_gb']} GB RAM, torch {machine['torch']}, MPS available "
        f"{machine['mps_available']}",
        "device": f"{device} (models built on the CPU, then moved)",
        "workers": f"{n_jobs} x {threads} torch thread(s); wall {wall / 60:.1f} min",
        **{f"determinism {name}": line for name, line in determinism.items()},
        "mask": f"{block.mask} sha256 {hashes['mask']}; dense block sha256 "
        f"{hashes['unassigned']}",
        "data": "synthetic factor model (no patient value, no outcome); sizes "
        + ", ".join(f"{k} {v}" for k, v in block.sizes.items()),
        "pathway_ae defaults": f"d_u {pae_cfg['d_u']}, l1 {pae_cfg['l1_lambda']}, "
        f"l2 {pae_cfg['l2_lambda']}, max_epochs {pae_cfg['max_epochs']}, patience "
        f"{pae_cfg['early_stopping_patience']}, convergence {pae_cfg['convergence']}",
        "vae defaults": f"d {vae_cfg['latent_dim']}, dropout {vae_cfg['dropout']}, "
        f"weight_decay {vae_cfg['weight_decay']}, batch {vae_cfg['batch_size']}, "
        f"warm-up {vae_cfg['kl_warmup_epochs']}",
    }
    write_log(
        Path(str(block.log)), table=table, medians=medians, budget=budget, header=header
    )
    logger.info("Wrote %s and %s (%.1f min).", table_path, block.log, wall / 60)
    return table, medians, budget


@hydra.main(
    version_base=None, config_path="../configs", config_name="representation_timing"
)
def main(cfg: DictConfig) -> None:
    """Hydra entry point."""
    set_all_seeds(int(cfg.seed))
    run_timing(cfg)


if __name__ == "__main__":
    main()
