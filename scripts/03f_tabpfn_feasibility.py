"""Entry point: TabPFN feasibility check (pre-G0, synthetic data only).

Reads ``configs/tabpfn_feasibility.yaml`` (base + ``configs/model/tabpfn.yaml``)
and writes ``reports/logs/tabpfn_feasibility.txt`` with:

* the ``tabpfn`` version (checked against the pin) and the ``ModelVersion``
  names read from the installed package;
* the sha256 of every weight file in ``TABPFN_MODEL_CACHE_DIR``, checked
  against the pinned values and against the Hugging Face download record;
* the active ``get_inference_config()`` of each pinned model;
* which ensemble members see the time column, at the real widths (7,006
  columns for TabPFN-3.5; k + 1 for RealTabPFN-2.5, k ∈ {250, 500, 1,000,
  2,000}), with the checkpoint's feature subsampling and with the pinned one;
* fit + predict wall time and peak memory on CPU on a synthetic interval
  table, each benchmark in a fresh process, and the determinism check;
* proof of an offline run, the GPU verdict for the TabPFN arm
  (``tabpfn_interval``) and the formulation it will use.

Only the keys ``TABPFN_MODEL_CACHE_DIR`` of ``.env`` is read: the Prior Labs
token never enters this process. Nothing here reads ADNI data.
"""

from __future__ import annotations

import importlib.util
import json
import platform
import socket
import subprocess
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import hydra
import numpy as np
from dotenv import dotenv_values
from omegaconf import DictConfig, OmegaConf

from tfm.data.masks import sha256_file
from tfm.models.tabpfn_local import (
    TIME_COLUMN,
    BenchmarkResult,
    BenchmarkSpec,
    ModelSpec,
    NetworkBlockedError,
    block_network,
    build_classifier,
    column_modality,
    configure_tabpfn,
    env_snapshot,
    inference_config_summary,
    machine_summary,
    make_synthetic_interval_table,
    member_column_coverage,
    resolve_device,
    run_benchmark_isolated,
    verify_weights,
)
from tfm.utils.io import ensure_dir, project_root
from tfm.utils.logging import get_logger
from tfm.utils.seeds import set_all_seeds

logger = get_logger(__name__)

ENV_KEYS = (
    "TABPFN_MODEL_CACHE_DIR",
    "HF_HUB_OFFLINE",
    "TABPFN_DISABLE_TELEMETRY",
    "TABPFN_ALLOW_CPU_LARGE_DATASET",
    "TABPFN_MAX_BATCHED_ESTIMATOR_ROWS",
)


# -----------------------------------------------------------------------------
# Helpers.
# -----------------------------------------------------------------------------


def _resolve_git_sha() -> str:
    """Return the current git commit SHA, or ``"unknown"`` on failure."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _load_cache_dir_from_dotenv() -> None:
    """Copy ``TABPFN_MODEL_CACHE_DIR`` from ``.env`` into the environment.

    Reads ``.env`` without loading it, so no other key (the Prior Labs token
    in particular) enters this process.
    """
    import os

    env_file = project_root() / ".env"
    if "TABPFN_MODEL_CACHE_DIR" in os.environ or not env_file.is_file():
        return
    value = dotenv_values(env_file).get("TABPFN_MODEL_CACHE_DIR")
    if value:
        os.environ["TABPFN_MODEL_CACHE_DIR"] = value


def _model_specs(mcfg: DictConfig) -> dict[str, ModelSpec]:
    """Pinned classifier weight files, keyed as in ``model.models``."""
    return {
        key: ModelSpec(
            key=key,
            version=str(spec.version),
            file=str(spec.file),
            sha256=str(spec.sha256),
        )
        for key, spec in mcfg.models.items()
    }


def _regressor_specs(mcfg: DictConfig) -> list[ModelSpec]:
    """Pinned regressor weight files (decline models)."""
    return [
        ModelSpec(
            key=str(key),
            version=str(spec.version),
            file=str(spec.file),
            sha256=str(spec.sha256),
        )
        for key, spec in mcfg.regressors.items()
    ]


def _hf_download_etag(cache_dir: Path, file_name: str) -> str | None:
    """sha256 recorded by ``huggingface_hub`` when the file was downloaded."""
    record = cache_dir / ".cache" / "huggingface" / "download" / f"{file_name}.metadata"
    if not record.is_file():
        return None
    lines = record.read_text(encoding="utf-8").splitlines()
    return lines[1].strip() if len(lines) > 1 else None


def _telemetry_audit() -> dict[str, Any]:
    """Look for telemetry code in the installed ``tabpfn`` package."""
    import tabpfn

    package_dir = Path(str(tabpfn.__file__)).parent
    hits = [
        str(path.relative_to(package_dir))
        for path in sorted(package_dir.rglob("*.py"))
        if "telemetry" in path.read_text(encoding="utf-8", errors="ignore").lower()
    ]
    return {
        "files_mentioning_telemetry": hits,
        "tabpfn_common_utils_installed": importlib.util.find_spec("tabpfn_common_utils")
        is not None,
        "tabpfn_client_installed": importlib.util.find_spec("tabpfn_client")
        is not None,
    }


def _guard_self_test() -> str:
    """Show that the guard refuses a real host (no packet is sent)."""
    with block_network() as guard:
        try:
            socket.create_connection(("huggingface.co", 443), timeout=1)
        except NetworkBlockedError:
            return f"refused as expected (recorded hosts: {guard.attempts})"
    return "NOT refused: the guard does not work"


def _coverage_rows(
    specs: dict[str, ModelSpec],
    cache_dir: Path,
    mcfg: DictConfig,
    fcfg: DictConfig,
    seed: int,
) -> list[dict[str, Any]]:
    """Member coverage of the time column at the real widths (fit only).

    ``fit`` in the default ``fit_preprocessors`` mode draws the members'
    feature subsets and fits the preprocessing, without the forward pass.
    """
    syn = fcfg.synthetic
    widths: list[tuple[str, int]] = [("tabpfn_v3_5", int(fcfg.n_features_v3_5))]
    widths += [("realtabpfn_v2_5", int(k)) for k in fcfg.k_grid_v2_5]
    rows: list[dict[str, Any]] = []
    import pandas as pd

    for key, n_features in widths:
        table = make_synthetic_interval_table(
            n_features=n_features,
            n_train_patients=int(syn.n_train_patients),
            n_test_patients=int(syn.n_test_patients),
            boundaries=[float(b) for b in syn.boundaries_years],
            censor_low_years=float(syn.censor_low_years),
            censor_high_years=float(syn.censor_high_years),
            seed=int(syn.data_seed),
        )
        x_train = pd.DataFrame(table.x_train, columns=table.columns)
        pinned = mcfg.models[key]
        settings = [
            ("checkpoint", None),
            (str(pinned.feature_subsampling), pinned.n_estimators),
        ]
        for subsampling, n_estimators in settings:
            clf = build_classifier(
                specs[key],
                cache_dir,
                seed=seed,
                n_estimators=None if n_estimators is None else int(n_estimators),
                feature_subsampling=subsampling,
                ignore_pretraining_limits=bool(pinned.ignore_pretraining_limits),
                device=str(mcfg.device),
                inference_precision=str(mcfg.inference_precision),
            )
            clf.fit(x_train, table.y_train)
            sizes, sees_time, coverage = member_column_coverage(clf, len(table.columns))
            rows.append(
                {
                    "model": key,
                    "columns": len(table.columns),
                    "subsampling": str(
                        clf.inference_config_.FEATURE_SUBSAMPLING_METHOD
                    ),
                    "setting": subsampling,
                    "n_estimators": int(clf.n_estimators_),
                    "member_sizes": sizes,
                    "members_seeing_time": sees_time,
                    "coverage": coverage,
                    "time_modality": column_modality(clf, 0),
                }
            )
            logger.info("Coverage %s", rows[-1])
    return rows


def _benchmark_spec(
    bcfg: DictConfig,
    specs: dict[str, ModelSpec],
    cache_dir: Path,
    mcfg: DictConfig,
    fcfg: DictConfig,
    seed: int,
) -> BenchmarkSpec:
    """Typed benchmark inputs from one entry of ``feasibility.benchmarks``."""
    syn = fcfg.synthetic
    key = str(bcfg.model)
    return BenchmarkSpec(
        model=specs[key],
        cache_dir=str(cache_dir),
        label=str(bcfg.label),
        n_features=int(bcfg.n_features),
        n_train_patients=int(syn.n_train_patients),
        n_test_patients=int(syn.n_test_patients),
        boundaries=tuple(float(b) for b in syn.boundaries_years),
        censor_low_years=float(syn.censor_low_years),
        censor_high_years=float(syn.censor_high_years),
        seed=seed,
        data_seed=int(syn.data_seed),
        n_estimators=None if bcfg.n_estimators is None else int(bcfg.n_estimators),
        feature_subsampling=str(bcfg.feature_subsampling),
        max_features_per_estimator=(
            None
            if bcfg.max_features_per_estimator is None
            else int(bcfg.max_features_per_estimator)
        ),
        ignore_pretraining_limits=bool(mcfg.models[key].ignore_pretraining_limits),
        n_threads=None if fcfg.n_threads is None else int(fcfg.n_threads),
        max_batched_estimator_rows=(
            None
            if mcfg.max_batched_estimator_rows is None
            else int(mcfg.max_batched_estimator_rows)
        ),
        n_runs=int(bcfg.n_runs),
        device=str(mcfg.device),
        inference_precision=str(mcfg.inference_precision),
    )


# -----------------------------------------------------------------------------
# Log.
# -----------------------------------------------------------------------------


def _fmt_result(result: BenchmarkResult | str, label: str) -> list[str]:
    """Log lines of one benchmark."""
    if isinstance(result, str):
        return [f"  {label}: {result}"]
    r = result
    total = [f + p for f, p in zip(r.fit_seconds, r.predict_seconds, strict=True)]
    return [
        f"  {r.label}: {r.model_key} ({r.weight_file})",
        f"    train {r.train_shape[0]} x {r.train_shape[1]}, "
        f"test {r.test_shape[0]} x {r.test_shape[1]}; device {r.device}; "
        f"torch threads {r.torch_threads}; autocast {r.use_autocast}; "
        f"deterministic algorithms {r.deterministic_mode}",
        f"    n_estimators {r.n_estimators}; max_features_per_estimator "
        f"{r.max_features_per_estimator}; subsampling {r.feature_subsampling_method}",
        f"    member sizes {r.member_sizes}",
        f"    members seeing {TIME_COLUMN}: {r.members_seeing_time}/{r.n_estimators}; "
        f"columns covered {r.feature_coverage:.1%}; {TIME_COLUMN} typed as "
        f"{r.time_modality}",
        "    fit s "
        + ", ".join(f"{v:.1f}" for v in r.fit_seconds)
        + "; predict s "
        + ", ".join(f"{v:.1f}" for v in r.predict_seconds)
        + "; fit + predict s "
        + ", ".join(f"{v:.1f}" for v in total),
        f"    peak memory: resident {r.peak_memory_gb:.2f} GB (in RAM), committed "
        f"{r.peak_committed_gb:.2f} GB (private memory reserved, an upper "
        "bound of the RAM it needs)"
        + (
            ""
            if r.mps_allocated_gb is None
            else f"; MPS driver memory after the runs {r.mps_allocated_gb:.2f} GB"
        ),
        f"    runs identical: {r.identical_runs} (max |diff| {r.max_abs_diff:.3g}, "
        f"{len(r.fit_seconds)} run(s)); proba sha256 {r.proba_sha256[:16]}",
        f"    synthetic: clip fraction {r.clip_fraction:.3f}; mean p by boundary "
        + ", ".join(f"{v:.3f}" for v in r.mean_proba_by_boundary),
        f"    network attempts refused: {r.network_attempts or 'none'}",
    ]


def _write_log(path: Path, lines: list[str], *, done: bool) -> None:
    """(Re)write the log; a partial log says so in its first line."""
    ensure_dir(path.parent)
    header = [] if done else ["(IN PROGRESS: the run has not finished)", ""]
    path.write_text("\n".join(header + lines) + "\n", encoding="utf-8")


def _design_facts(
    summaries: dict[str, dict[str, Any]], package_dir: Path
) -> list[tuple[str, str]]:
    """Package facts stated by ADR-0023, as installed."""
    v35, v25 = summaries["tabpfn_v3_5"], summaries["realtabpfn_v2_5"]
    download_script = sorted(package_dir.rglob("download_all_models.py"))
    return [
        (
            "TabPFN-3.5 accepts up to 20,000 features",
            f"MAX_NUMBER_OF_FEATURES = {v35['MAX_NUMBER_OF_FEATURES']}, but each "
            f"ensemble member sees at most {min(v35['max_features_per_estimator'])} "
            f"columns and the checkpoint runs {v35['N_ESTIMATORS']} members",
        ),
        (
            "RealTabPFN-2.5 accepts up to 2,000 features",
            f"MAX_NUMBER_OF_FEATURES = {v25['MAX_NUMBER_OF_FEATURES']} (k = 2,000 "
            f"+ t_k = 2,001 needs ignore_pretraining_limits); members see at most "
            f"{min(v25['max_features_per_estimator'])} columns",
        ),
        (
            "CPU row limits 5,000 (3.5) and 1,000 (earlier versions)",
            f"MAX_CPU_SAMPLES = {v35['MAX_CPU_SAMPLES']} and "
            f"{v25['MAX_CPU_SAMPLES']}; lifted by TABPFN_ALLOW_CPU_LARGE_DATASET",
        ),
        (
            "Feature subsampling can leave t_k out (since 8.0.0)",
            f"yes: {v35['FEATURE_SUBSAMPLING_METHOD']} (3.5) and "
            f"{v25['FEATURE_SUBSAMPLING_METHOD']} (2.5); see section 4",
        ),
        (
            "TABPFN_DISABLE_TELEMETRY switches telemetry off",
            "tabpfn 10.2.0 has no telemetry code (section 4); the variable is "
            "set anyway and has no effect",
        ),
        (
            "Weights downloaded with scripts/download_all_models.py",
            (
                "not shipped in the installed package"
                if not download_script
                else f"found at {download_script[0]}"
            ),
        ),
    ]


def _verdict_lines(
    results: dict[str, BenchmarkResult | str], bcfg: DictConfig
) -> tuple[list[str], dict[str, Any]]:
    """Checks and the compute estimate for the TabPFN arm."""
    lines = ["6. Verdict"]
    pinned = {"tabpfn_v3_5": "v3_5_pinned", "realtabpfn_v2_5": "v2_5_k2000_pinned"}
    seconds: dict[str, float] = {}
    predict_seconds: dict[str, float] = {}
    for key, label in pinned.items():
        result = results.get(label)
        if not isinstance(result, BenchmarkResult):
            lines.append(f"  {key}: pinned benchmark did not complete ({result}).")
            continue
        seconds[key] = result.fit_seconds[0] + result.predict_seconds[0]
        predict_seconds[key] = result.predict_seconds[0]
        lines.append(
            f"  {key}: offline {not result.network_attempts}; deterministic "
            f"{result.identical_runs}; every member sees {TIME_COLUMN} "
            f"{result.members_seeing_time == result.n_estimators}; all columns "
            f"covered {result.feature_coverage == 1.0}; fit + predict "
            f"{seconds[key]:.0f} s; peak committed memory "
            f"{result.peak_committed_gb:.1f} GB"
        )
    estimate: dict[str, Any] = {"complete": len(seconds) == len(pinned)}
    if estimate["complete"]:
        inner = int(bcfg.inner_fits_per_config)
        final = int(bcfg.final_fits)
        n35, n25 = int(bcfg.n_configs_v3_5), int(bcfg.n_configs_v2_5)
        hours_fits = (
            inner * (n35 * seconds["tabpfn_v3_5"] + n25 * seconds["realtabpfn_v2_5"])
            + final * max(seconds.values())
        ) / 3600
        passes = int(bcfg.importance_forward_passes)
        hours_importance = passes * max(predict_seconds.values()) / 3600
        total = hours_fits + hours_importance
        estimate.update(
            hours_fits=hours_fits,
            hours_importance=hours_importance,
            hours_total=total,
            gpu_required=total > float(bcfg.max_cpu_hours),
        )
        n_fits = inner * (n35 + n25) + final
        lines += [
            "  TabPFN arm on this machine and device (upper bound: every fit "
            "costed at the outer-fold size; wall clock): "
            f"{hours_fits:.0f} h for the {n_fits} fits + {hours_importance:.0f} h "
            f"for {passes} permutation-importance passes = {total:.0f} h "
            f"(limit {float(bcfg.max_cpu_hours):.0f} h).",
            f"  GPU needed for the TabPFN arm: {estimate['gpu_required']}",
        ]
    return lines, estimate


@hydra.main(
    version_base=None, config_path="../configs", config_name="tabpfn_feasibility"
)
def main(cfg: DictConfig) -> None:
    """Run the feasibility checks and write the log."""
    seed = int(cfg.seed)
    set_all_seeds(seed)
    _load_cache_dir_from_dotenv()
    mcfg, fcfg = cfg.model, cfg.feasibility
    cache_dir = Path(str(mcfg.weights_dir))
    log_path = Path(str(fcfg.log))
    max_batched = mcfg.max_batched_estimator_rows
    configure_tabpfn(
        cache_dir,
        allow_cpu_large_dataset=bool(mcfg.allow_cpu_large_dataset),
        max_batched_estimator_rows=None if max_batched is None else int(max_batched),
    )
    resolve_device(str(mcfg.device))  # fail now, not after an hour of benchmarks
    logger.info("TabPFN feasibility (seed=%d, weights %s)", seed, cache_dir)

    header = [
        "TabPFN feasibility check (ADR-0023) — synthetic data only",
        f"Generated: {datetime.now(UTC).isoformat(timespec='seconds')}",
        f"git HEAD: {_resolve_git_sha()}",
        "",
    ]
    # Sections are filled out of order: the benchmarks (5) run before this
    # process loads any model (3, 4), so its memory does not crowd them out.
    sections: dict[int, list[str]] = {}

    def flush(done: bool) -> None:
        body = [line for k in sorted(sections) for line in sections[k]]
        _write_log(log_path, header + body, done=done)

    with block_network() as guard:
        import tabpfn
        import torch
        from tabpfn.constants import ModelVersion

        version = str(tabpfn.__version__)
        if version != str(mcfg.package_version):
            raise RuntimeError(
                f"tabpfn {version} installed, {mcfg.package_version} pinned."
            )
        specs = _model_specs(mcfg)
        regressors = _regressor_specs(mcfg)
        pinned_digests = verify_weights(cache_dir, [*specs.values(), *regressors])
        live = tabpfn.settings.settings.tabpfn
        package_dir = Path(str(tabpfn.__file__)).parent

        sections[1] = [
            "1. Environment",
            f"  tabpfn {version} (pinned {mcfg.package_version}); torch "
            f"{torch.__version__}; numpy {np.__version__}; python "
            f"{platform.python_version()}; {platform.platform()}",
            f"  Machine: {machine_summary()}",
            f"  Device for TabPFN: {mcfg.device}; inference_precision "
            f"{mcfg.inference_precision}; torch threads {torch.get_num_threads()}",
            "  ModelVersion members in the installed package: "
            + ", ".join(f"{m.name}={m.value!r}" for m in ModelVersion),
            f"  Environment: {env_snapshot(ENV_KEYS)}",
            f"  tabpfn live settings: model_cache_dir={live.model_cache_dir}, "
            f"allow_cpu_large_dataset={live.allow_cpu_large_dataset}, "
            f"max_batched_estimator_rows={live.max_batched_estimator_rows}",
            "",
        ]
        sections[2] = ["2. Weight files in TABPFN_MODEL_CACHE_DIR (sha256)"]
        pinned_files = {s.file: s.key for s in [*specs.values(), *regressors]}
        for path in sorted(cache_dir.glob("tabpfn-*")):
            digest = pinned_digests.get(path.name) or sha256_file(path)
            etag = _hf_download_etag(cache_dir, path.name)
            role = pinned_files.get(path.name, "downloaded, not pinned")
            sections[2].append(
                f"  {path.name}  {path.stat().st_size / 2**20:.1f} MiB  {digest}  "
                f"[{role}; equals HF download etag: {etag == digest}]"
            )
        sections[2].append("")
    first_attempts = list(guard.attempts)
    flush(done=False)

    sections[5] = [
        "5. Benchmarks: fit + predict on CPU, one fresh process each, "
        "network blocked"
    ]
    results: dict[str, BenchmarkResult | str] = {}
    timeout_s = 60.0 * float(fcfg.timeout_minutes)
    for bcfg in fcfg.benchmarks:
        spec = _benchmark_spec(bcfg, specs, cache_dir, mcfg, fcfg, seed)
        logger.info("Benchmark %s ...", spec.label)
        result = run_benchmark_isolated(
            spec, timeout_s=timeout_s, memory_cap_gb=float(fcfg.memory_cap_gb)
        )
        results[spec.label] = result
        logger.info("Benchmark %s: %s", spec.label, result)
        sections[5] += _fmt_result(result, spec.label)
        flush(done=False)
    sections[5].append("")

    with block_network() as guard:
        sections[3] = ["3. get_inference_config() of each pinned classifier"]
        summaries: dict[str, dict[str, Any]] = {}
        for key, spec_ in specs.items():
            pinned = mcfg.models[key]
            clf = build_classifier(
                spec_,
                cache_dir,
                seed=seed,
                ignore_pretraining_limits=bool(pinned.ignore_pretraining_limits),
                device=str(mcfg.device),
                inference_precision=str(mcfg.inference_precision),
            )
            summaries[key] = inference_config_summary(clf)
            sections[3].append(f"  {key} ({spec_.file}), as the checkpoint ships it:")
            sections[3] += [
                f"    {name}: {value}" for name, value in summaries[key].items()
            ]
        sections[3].append("")
        flush(done=False)

        sections[4] = [
            f"4. Members that see {TIME_COLUMN} (column 0) at the real widths "
            "(fit only, synthetic)"
        ]
        for row in _coverage_rows(specs, cache_dir, mcfg, fcfg, seed):
            sections[4].append(
                f"  {row['model']:<16} {row['columns']:>5} columns  "
                f"{row['setting']:<10} -> {row['subsampling']:<21} "
                f"n_est {row['n_estimators']:>2}  member sizes "
                f"{min(row['member_sizes'])}-{max(row['member_sizes'])}  "
                f"see {TIME_COLUMN}: {row['members_seeing_time']}/"
                f"{row['n_estimators']}  covered {row['coverage']:.1%}  "
                f"{TIME_COLUMN} typed {row['time_modality']}"
            )
        sections[4] += ["", "  Telemetry audit of the installed package:"]
        sections[4].append(f"    {_telemetry_audit()}")
    sections[4] += [
        "  Network attempts refused in the main process: "
        f"{(first_attempts + guard.attempts) or 'none'}",
        f"  Network guard self-test: {_guard_self_test()}",
        "",
    ]

    verdict, estimate = _verdict_lines(results, fcfg.budget)
    sections[6] = [
        *verdict,
        f"  Formulation for the TabPFN arm: {mcfg.formulation}",
        "",
    ]
    sections[7] = [
        "7. Facts of ADR-0023 checked against the package",
        *(
            f"  - {claim}: {found}"
            for claim, found in _design_facts(summaries, package_dir)
        ),
        "",
        "Raw benchmark results (JSON):",
        json.dumps(
            {
                k: (asdict(v) if isinstance(v, BenchmarkResult) else v)
                for k, v in results.items()
            },
            indent=1,
        ),
        f"Compute estimate (JSON): {json.dumps(estimate)}",
        "",
        "Resolved model config at run time (configs/model/tabpfn.yaml):",
        OmegaConf.to_yaml(mcfg, resolve=True),
    ]
    flush(done=True)
    logger.info("Wrote %s", log_path)


if __name__ == "__main__":
    main()
