"""Secondary contrasts: H2, H4 and H5 with Holm (ADR-0024, ADR-0025).

Reads the co-expression masks table, the ``pae_cox`` store and the stability
outputs, and computes, exactly as preregistered:

* **H2 (non-inferiority, secondary, OE1):** d_j = mean over
  ``coexp_v01`` … ``coexp_v10`` of C_j(``pae_cox``, version) −
  C_j(``pae_cox``, ``expert_tau1``) on the J = 25 outer folds (Δ_datos);
  corrected resampled t with its 90% and 95% intervals and the one-sided
  non-inferiority p with m = 0.03 and 0.02; the correlation of the two sides'
  per-fold C and the paired bootstrap (comparison only). Computed as expert −
  mean of the versions (the form the primary-contrast functions take) and
  reversed. Reported with the co-expression coverage of
  ``05d_coexpression_masks.py``, checked against the number of proteins each
  co-expression fit of ``pae_cox`` actually received.
* **H4 (secondary, OE3):** the mask-level randomization p of
  ``09_stability.py``, read from ``stability_masks.csv`` and checked against
  its residuals and against ``reports/logs/stability.txt``; not recomputed.
* **H5 (secondary, OE4, conditional):** the decline analysis has not run, so
  its p is 1, Holm runs over three hypotheses (stricter) and this is declared.
* Holm within {H2, H4, H5} at α = 0.05, each hypothesis's rule on its
  adjusted p: once with H2's p at m = 0.03 (decides) and once at
  m = 0.02 (H2's secondary reading).

Before computing it keeps the checks of the primary contrasts: the store's
fold table equals
its predictions (:func:`tfm.training.nested_cv.verify_store`), the expert and
every version hold the same folds with the same sizes, and the data
fingerprint of the store equals the one of the stability run. Nothing is
fitted. Outputs hold aggregates only.

Usage::

    python scripts/08b_secondary_contrasts.py
"""

from __future__ import annotations

import hashlib
import re
import subprocess
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig

from tfm.evaluation.contrasts import (
    bootstrap_contrast,
    contrast_statistics,
    cw_all,
    fold_differences,
    h4_summary,
    holm_family,
    margin_suffix,
    reverse_bootstrap,
    reverse_differences,
    store_identities,
)
from tfm.training.nested_cv import (
    G0NotPassedError,
    g0_gate,
    load_cohort_data,
    read_fold_table,
    read_predictions,
    store_from_config,
    verify_store,
)
from tfm.utils.io import ensure_dir
from tfm.utils.logging import get_logger
from tfm.utils.seeds import set_all_seeds

logger = get_logger(__name__)

#: The family of Holm, in its preregistered order.
FAMILY: tuple[str, str, str] = ("H2", "H4", "H5")
#: Accepted states of H5 until the decline analysis defines its store.
H5_STATUSES: tuple[str, ...] = ("not_run",)
#: Columns of ``secondary_contrasts.csv`` that come first.
LEAD_COLUMNS: tuple[str, ...] = (
    "hypothesis",
    "role",
    "estimand",
    "status",
    "test",
    "estimate",
    "p_raw",
    "p_holm",
    "rule",
    "concluded",
    "p_raw_m002",
    "p_holm_m002",
    "concluded_m002",
)


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _write_text(path: Path, text: str) -> None:
    """UTF-8 with LF line endings (identical on every platform)."""
    ensure_dir(path.parent)
    path.write_bytes(text.encode("utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def coexp_ids(n: int) -> tuple[str, ...]:
    """``coexp_v01`` … ``coexp_v{n}``."""
    if n < 1:
        raise ValueError(f"Need at least one co-expression version, got {n}.")
    return tuple(f"coexp_v{v:02d}" for v in range(1, n + 1))


# -----------------------------------------------------------------------------
# Inputs of H4 and of the coverage.
# -----------------------------------------------------------------------------


def parse_stability_log(text: str) -> dict[str, Any]:
    """The H4 p, the positive control and the fingerprint of the stability log.

    Raises:
        ValueError: If a line is missing.
    """
    p = re.search(r"p = \(1 \+ #\{T_perm >= T_expert\}\) / (\d+) = ([0-9.]+)", text)
    control = re.search(r"positive control \(.*\): (True|False)", text)
    finger = re.search(r"Data fingerprint : ([0-9a-f]{64})", text)
    if p is None or control is None or finger is None:
        raise ValueError(
            "stability.txt lacks the H4 p, the positive control or the data "
            "fingerprint line."
        )
    return {
        "p": float(p.group(2)),
        "denominator": int(p.group(1)),
        "positive_control": control.group(1) == "True",
        "data_fingerprint": finger.group(1),
    }


def coverage_summary(
    coverage: pd.DataFrame,
    fits: pd.DataFrame,
    *,
    reps: Sequence[int],
    versions: Sequence[str],
    expert: str,
    n_assigned_expert: int,
) -> dict[str, Any]:
    """Coverage of the co-expression masks behind H2, checked against the fits.

    The final fits of ``pae_cox`` use versions 1–10 built on each outer
    training fold (``level == "outer"``); tuning and the inner
    predictions used the inner-fold masks. Both summaries are returned. Each
    co-expression fit of ``pae_cox`` records how many proteins entered its
    encoder (``n_assigned``), which must equal the proteins its mask covers.

    Args:
        coverage: ``reports/tables/coexpression_masks.csv``.
        fits: The ``pae_cox`` fit artifact (``rep``, ``outer_fold``,
            ``mask_id``, ``seed``, ``n_assigned``).
        reps: Repetitions of the contrast.
        versions: Co-expression mask ids of H2.
        expert: The expert mask id.
        n_assigned_expert: Proteins with a pathway (5,305).

    Returns:
        Coverage (share of the assigned proteins) of the outer masks and of
        all primary masks (median, min, max), and the counts checked.

    Raises:
        ValueError: If a mask behind H2 has no coverage row or a fit received a
            different number of proteins than its mask covers.
    """
    wanted = {int(v.rsplit("_v", 1)[1]) for v in versions}
    primary = coverage[coverage["variant"] == "primary"]
    primary = primary[primary["version"].round().astype(int).isin(wanted)]
    outer = primary[(primary["level"] == "outer") & primary["rep"].isin(list(reps))]
    expected = 5 * len(reps) * len(versions)
    if len(outer) != expected:
        raise ValueError(
            f"The coverage table holds {len(outer)} outer co-expression masks, "
            f"not {expected}."
        )
    share_outer = outer["n_covered"].to_numpy(dtype=np.float64) / n_assigned_expert
    share_all = primary["n_covered"].to_numpy(dtype=np.float64) / n_assigned_expert

    keyed = outer.assign(
        mask_id=[f"coexp_v{int(round(v)):02d}" for v in outer["version"]],
        rep=outer["rep"].astype(int),
        outer_fold=outer["outer_fold"].astype(int),
    ).set_index(["rep", "outer_fold", "mask_id"])["n_covered"]
    sub = fits[fits["rep"].isin(list(reps))]
    coexp_fits = sub[sub["mask_id"].isin(list(versions))]
    n_checked = 0
    for key, group in coexp_fits.groupby(["rep", "outer_fold", "mask_id"]):
        rep, outer_fold, mask = int(key[0]), int(key[1]), str(key[2])
        if (rep, outer_fold, mask) not in keyed.index:
            raise ValueError(f"A {mask} fit has no coverage row.")
        covered = int(keyed.loc[(rep, outer_fold, mask)])
        if not (group["n_assigned"].astype(int) == covered).all():
            raise ValueError(
                f"A {mask} fit received a number of proteins other than its mask "
                "covers."
            )
        n_checked += len(group)
    if coexp_fits.groupby(["rep", "outer_fold", "mask_id"]).ngroups != expected:
        raise ValueError("Some co-expression mask behind H2 has no fit.")
    expert_fits = sub[sub["mask_id"] == expert]
    if (
        expert_fits.empty
        or not (expert_fits["n_assigned"].astype(int) == n_assigned_expert).all()
    ):
        raise ValueError(
            f"Every {expert} fit must receive {n_assigned_expert} proteins."
        )
    return {
        "coverage_outer_median": float(np.median(share_outer)),
        "coverage_outer_min": float(share_outer.min()),
        "coverage_outer_max": float(share_outer.max()),
        "n_coexp_masks_outer": int(share_outer.size),
        "coverage_all_median": float(np.median(share_all)),
        "coverage_all_min": float(share_all.min()),
        "coverage_all_max": float(share_all.max()),
        "n_coexp_masks_all": int(share_all.size),
        "n_fits_checked": int(n_checked),
        "n_expert_fits_checked": int(len(expert_fits)),
    }


def h1_reading(path: Path, margin: float) -> str | None:
    """H1's reading with the deciding arm from the primary contrasts, if any."""
    if not path.exists():
        return None
    table = pd.read_csv(path).set_index("contrast")
    column = f"h1_reading{margin_suffix(margin)}"
    if "h1_pae_cox" not in table.index or column not in table.columns:
        return None
    return str(table.loc["h1_pae_cox", column])


# -----------------------------------------------------------------------------
# The run.
# -----------------------------------------------------------------------------


def run_secondary(cfg: DictConfig, *, base_yaml: Path | None = None) -> dict[str, Any]:
    """Compute and write the secondary contrasts.

    Args:
        cfg: The composed config (``configs/experiment/secondary.yaml``).
        base_yaml: Versioned config holding Gate G0 (tests only).

    Returns:
        ``{"table": DataFrame, "folds": DataFrame, "holm": dict}``.

    Raises:
        G0NotPassedError: If Gate G0 is closed (nothing is read or written).
        RuntimeError: If a store check fails.
        ValueError: For an unsupported H5 status or inconsistent inputs.
    """
    gate = g0_gate(cfg, base_yaml=base_yaml)
    if not gate.open:
        raise G0NotPassedError(
            "The secondary contrasts read proteomic outcome results: Gate G0 must be "
            "open (ADR-0017, ADR-0028)."
        )
    block = cfg.secondary
    h5_status = str(block.h5.status)
    if h5_status not in H5_STATUSES:
        raise ValueError(
            f"H5 status {h5_status!r} is not supported yet: the decline analysis "
            "must define its store first."
        )
    reps = [int(r) for r in block.reps]
    margins = [float(m) for m in block.margins]
    alpha = float(block.alpha)
    seed = int(cfg.seed)
    arm = str(block.arm)
    expert = str(block.expert)
    versions = coexp_ids(int(block.n_coexp_versions))
    if len(margins) != 2:
        raise ValueError("Give two margins: the deciding one and the secondary one.")
    rules = {name: str(block.rules[name]) for name in FAMILY}
    if set(block.rules) != set(FAMILY):
        raise ValueError(f"Rules must name exactly {FAMILY}.")
    store = store_from_config(cfg)
    outputs = block.outputs

    data = load_cohort_data(cfg, with_proteomics=False, base_yaml=base_yaml)
    labels = data.labels

    # Store checks (as in the primary contrasts).
    identity = store_identities(store, [arm])[arm]
    verified = verify_store(store, arm, labels)
    check_lines = [
        f"  {arm:<16} fingerprint {str(identity['data_fingerprint'])[:8]}  masks "
        f"{int(verified['mask_id'].nunique()):>4}  fold table = predictions (C_w per "
        "mask and repetition): OK"
    ]
    stab_log_path = Path(str(block.stability.log))
    stab_log = parse_stability_log(stab_log_path.read_text(encoding="utf-8"))
    if stab_log["data_fingerprint"] != identity["data_fingerprint"]:
        raise RuntimeError(
            "The stability run and the pae_cox store were made on "
            "different data (fingerprints differ)."
        )
    check_lines.append(
        f"  stability run    fingerprint {stab_log['data_fingerprint'][:8]}  = "
        f"{arm} store: OK"
    )
    table = read_fold_table(store, arm)
    table = table[table["rep"].isin(reps)].reset_index(drop=True)
    for mask in (expert, *versions):
        n_folds = len(table[table["mask_id"] == mask])
        if n_folds != 5 * len(reps):
            raise RuntimeError(
                f"Mask {mask!r} holds {n_folds} folds, not {5 * len(reps)}."
            )
    pred = read_predictions(store, arm)
    pred = pred[(pred["seed"] == -1) & pred["rep"].isin(reps)][
        ["rep", "outer_fold", "RID", "mask_id", "seed", "risk"]
    ].reset_index(drop=True)

    # H2: expert − mean of the versions (same folds and sizes checked), reversed.
    forward = fold_differences(table, expert, table, versions)
    diffs = reverse_differences(forward)
    stats = contrast_statistics(diffs, "noninferiority", margins=margins, alpha=alpha)
    boot = reverse_bootstrap(
        bootstrap_contrast(
            pred, expert, pred, versions, labels, seed=seed, n_boot=int(block.n_boot)
        )
    )
    cw_versions = np.array([cw_all(table, v) for v in versions])
    fits = pd.read_parquet(
        store.artifact_path(arm, "fit"),
        columns=["rep", "outer_fold", "mask_id", "seed", "n_assigned"],
    )
    coverage = coverage_summary(
        pd.read_csv(Path(str(block.coverage.table))),
        fits,
        reps=reps,
        versions=versions,
        expert=expert,
        n_assigned_expert=int(block.coverage.n_assigned_expert),
    )

    # H4: read and check.
    masks_path = Path(str(block.stability.masks_table))
    h4 = h4_summary(
        pd.read_csv(masks_path),
        expert=expert,
        n_permutations=int(block.stability.n_permutations),
    )
    if stab_log["denominator"] != h4["n_permutations"] + 1:
        raise RuntimeError("stability.txt and stability_masks.csv disagree on R.")
    if abs(stab_log["p"] - h4["p"]) > 5e-5:
        raise RuntimeError(
            f"H4 p in stability.txt ({stab_log['p']}) differs from the table "
            f"({h4['p']})."
        )
    if stab_log["positive_control"] != h4["positive_control"]:
        raise RuntimeError(
            "stability.txt and the table disagree on the positive control."
        )

    # H5: not run (conditional), p = 1, as preregistered.
    p_h5 = 1.0

    # Holm within {H2, H4, H5}, at each margin of H2.
    holm_info: dict[float, dict[str, dict[str, Any]]] = {}
    for m in margins:
        pvals = {
            "H2": float(stats[f"noninferiority_p{margin_suffix(m)}"]),
            "H4": float(h4["p"]),
            "H5": p_h5,
        }
        holm_info[m] = holm_family(pvals, rules, alpha=alpha)
    m1, m2 = margins

    def holm_cols(name: str) -> dict[str, Any]:
        return {
            "p_raw": holm_info[m1][name]["p_raw"],
            "p_holm": holm_info[m1][name]["p_holm"],
            "rule": holm_info[m1][name]["rule"],
            "concluded": holm_info[m1][name]["concluded"],
            "p_raw_m002": holm_info[m2][name]["p_raw"],
            "p_holm_m002": holm_info[m2][name]["p_holm"],
            "concluded_m002": holm_info[m2][name]["concluded"],
        }

    h2_stats = {k: v for k, v in stats.items() if not k.startswith("noninferior_")}
    h2_row: dict[str, Any] = {
        "hypothesis": "H2",
        "role": "secondary (OE1)",
        "estimand": "Delta_datos",
        "status": "run",
        "test": "non-inferiority, corrected resampled t",
        "estimate": float(stats["d_bar"]),
        **holm_cols("H2"),
        "arm": arm,
        "side_a": f"mean of {versions[0]}..{versions[-1]}",
        "side_b": expert,
        "n_masks_a": len(versions),
        "c_w_a": float(cw_versions.mean()),
        "c_w_b": cw_all(table, expert),
        "c_w_version_min": float(cw_versions.min()),
        "c_w_version_max": float(cw_versions.max()),
        **h2_stats,
        **boot,
        **coverage,
    }
    h4_row: dict[str, Any] = {
        "hypothesis": "H4",
        "role": "secondary (OE3)",
        "estimand": "T (mean stability residual of the expert mask)",
        "status": "run",
        "test": "mask-level randomization",
        "estimate": float(h4["t_expert"]),
        **holm_cols("H4"),
        **{f"h4_{k}": v for k, v in h4.items() if k != "p"},
    }
    h5_row: dict[str, Any] = {
        "hypothesis": "H5",
        "role": "secondary (OE4), conditional",
        "estimand": "Delta_R2",
        "status": h5_status,
        "test": "not run: the decline analysis was not executed; p set to 1",
        "estimate": float("nan"),
        **holm_cols("H5"),
    }
    rows = [h2_row, h4_row, h5_row]
    extra = []
    for row in rows:
        extra += [k for k in row if k not in LEAD_COLUMNS and k not in extra]
    result = pd.DataFrame(rows)[list(LEAD_COLUMNS) + extra]

    folds = diffs.reset_index()[["rep", "outer_fold", "c_a", "c_b", "d"]].rename(
        columns={"c_a": "c_coexp_mean", "c_b": "c_expert"}
    )
    folds.insert(0, "contrast", "h2")

    reading = h1_reading(Path(str(block.primary_table)), m1)
    notes = interpretation_notes(result, reading, m1, m2)

    out_table = Path(str(outputs.table))
    _write_text(out_table, result.to_csv(index=False, lineterminator="\n"))
    _write_text(
        Path(str(outputs.folds)), folds.to_csv(index=False, lineterminator="\n")
    )
    _write_text(Path(str(outputs.tex)), secondary_tex(result, margins, alpha))
    _write_text(
        Path(str(outputs.markdown)), markdown_report(result, notes, margins, reps)
    )
    inputs = [
        store.fold_table_path(arm),
        store.predictions_path(arm),
        store.artifact_path(arm, "fit"),
        Path(str(block.coverage.table)),
        masks_path,
        stab_log_path,
    ]
    log = log_lines(cfg, result, holm_info, notes, check_lines, inputs, margins)
    _write_text(Path(str(outputs.log)), "\n".join(log) + "\n")
    logger.info("Secondary contrasts written to %s", out_table)
    return {"table": result, "folds": folds, "holm": holm_info}


def interpretation_notes(
    result: pd.DataFrame, h1: str | None, m1: float, m2: float
) -> list[str]:
    """What the results say, in the preregistration's terms."""
    rows = result.set_index("hypothesis")
    h2, h4 = rows.loc["H2"], rows.loc["H4"]
    notes = []
    if h1 is None:
        notes.append(
            "H1's reading not found: the second reading table is not checked here."
        )
    elif h1.startswith(("relevant_benefit", "benefit")):
        notes.append(
            f"H1 shows Delta_bio > 0 ({h1}): Delta_datos enters the second reading "
            "table."
        )
    else:
        notes.append(
            f"H1 does not show Delta_bio > 0 ({h1}), so the second reading table "
            "does not apply; Delta_datos is reported on its own."
        )
    notes.append(
        f"H2 at m = {m1}: Holm-adjusted p {h2['p_holm']:.4f} -> "
        f"{'non-inferior' if h2['concluded'] else 'non-inferiority not shown'}; "
        f"at m = {m2}: {h2['p_holm_m002']:.4f} -> "
        f"{'non-inferior' if h2['concluded_m002'] else 'non-inferiority not shown'}."
    )
    notes.append(
        f"H4: Holm-adjusted p {h4['p_holm']:.4f} -> "
        f"{'expert nodes more stable' if h4['concluded'] else 'not concluded'}; "
        f"positive control {'met' if h4['h4_positive_control'] else 'NOT met'}"
        f"{'' if h4['h4_positive_control'] else ' (H4 uninformative)'}."
    )
    notes.append(
        "H5 not run (the decline analysis is conditional): its p is 1 and Holm "
        "runs over three hypotheses, which is stricter for H2 and H4. Declared "
        "as a deviation from the full plan; if the decline analysis runs later, "
        "H5 is added."
    )
    return notes


# -----------------------------------------------------------------------------
# Readable outputs.
# -----------------------------------------------------------------------------


def _num(x: float, nd: int = 3, sign: bool = False) -> str:
    """``$0{,}743$`` in math mode; ``sign`` forces a leading + or −."""
    text = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return "$" + text.replace(".", "{,}") + "$"


def _p(x: float) -> str:
    if x < 0.001:
        return r"$<0{,}001$"
    return _num(x, 3)


def secondary_tex(result: pd.DataFrame, margins: Sequence[float], alpha: float) -> str:
    """The thesis table of H2, H4 and H5 with Holm."""
    rows = result.set_index("hypothesis")
    h2, h4, h5 = rows.loc["H2"], rows.loc["H4"], rows.loc["H5"]
    m1, m2 = margins[0], margins[1] if len(margins) > 1 else margins[0]

    def verdict_h2(concluded: bool) -> str:
        return "no inferior" if concluded else "no demostrada"

    ci = f"[{_num(h2['ci90_low'], sign=True)}; {_num(h2['ci90_high'], sign=True)}]"
    lines = [
        "% Generado por scripts/08b_secondary_contrasts.py a partir de",
        "% reports/tables/secondary_contrasts.csv. No editar a mano.",
        r"\begin{tabular}{l >{\raggedright\arraybackslash}p{2.6cm} r c r r "
        r">{\raggedright\arraybackslash}p{2.0cm}}",
        r"\hline",
        r"Hipótesis & Prueba & Estimación & IC 90\,\% & $p$ & $p$ Holm & "
        r"Conclusión \\",
        r"\hline",
        rf"H2, $m = {_num(m1, 2)[1:-1]}$ & No inferioridad, $t$ corregido & "
        rf"{_num(h2['estimate'], sign=True)} & {ci} & {_p(h2['p_raw'])} & "
        rf"{_p(h2['p_holm'])} & {verdict_h2(bool(h2['concluded']))} \\",
        rf"H2, $m = {_num(m2, 2)[1:-1]}$ & Ídem (lectura secundaria) & "
        rf"{_num(h2['estimate'], sign=True)} & {ci} & {_p(h2['p_raw_m002'])} & "
        rf"{_p(h2['p_holm_m002'])} & {verdict_h2(bool(h2['concluded_m002']))} \\",
        rf"H4 & Aleatorización por máscara ($R = {int(h4['h4_n_permutations'])}$) & "
        rf"$T = {_num(h4['estimate'], 4, sign=True)[1:-1]}$ & --- & "
        rf"{_p(h4['p_raw'])} & {_p(h4['p_holm'])} & "
        rf"{'más estables' if bool(h4['concluded']) else 'no concluida'} \\",
        rf"H5 & No ejecutada (análisis condicional) & --- & --- & "
        rf"$1$ (convenio) & {_p(h5['p_holm'])} & no ejecutada \\",
        r"\hline",
        r"\end{tabular}",
        "",
    ]
    return "\n".join(lines)


def _f(x: Any, nd: int = 4) -> str:
    return f"{float(x):+.{nd}f}"


def markdown_report(
    result: pd.DataFrame,
    notes: Sequence[str],
    margins: Sequence[float],
    reps: Sequence[int],
) -> str:
    """``secondary_contrasts.md``: the same numbers, readable."""
    rows = result.set_index("hypothesis")
    h2, h4, h5 = rows.loc["H2"], rows.loc["H4"], rows.loc["H5"]
    m1, m2 = margins[0], margins[1] if len(margins) > 1 else margins[0]
    s1, s2 = margin_suffix(m1), margin_suffix(m2)
    lines = [
        "# Secondary contrasts",
        "",
        "Generated by `scripts/08b_secondary_contrasts.py`; repetitions "
        f"{', '.join(str(r) for r in reps)} ({5 * len(reps)} outer folds). Holm "
        "within {H2, H4, H5} at alpha 0.05, each rule on its adjusted p "
        "(ADR-0025). Margins "
        f"{m1} (decides) and {m2}.",
        "",
        "| Hypothesis | Test | Estimate | 90% CI | p | Holm p | Concluded |",
        "|---|---|---|---|---|---|---|",
        f"| H2 (m={m1}) | {h2['test']} | {_f(h2['estimate'])} | "
        f"[{_f(h2['ci90_low'])}, {_f(h2['ci90_high'])}] | {h2['p_raw']:.4f} | "
        f"{h2['p_holm']:.4f} | {bool(h2['concluded'])} |",
        f"| H2 (m={m2}) | same, secondary reading | {_f(h2['estimate'])} | "
        f"[{_f(h2['ci90_low'])}, {_f(h2['ci90_high'])}] | {h2['p_raw_m002']:.4f} | "
        f"{h2['p_holm_m002']:.4f} | {bool(h2['concluded_m002'])} |",
        f"| H4 | {h4['test']} | T {_f(h4['estimate'])} | - | {h4['p_raw']:.4f} | "
        f"{h4['p_holm']:.4f} | {bool(h4['concluded'])} |",
        f"| H5 | {h5['test']} | - | - | {h5['p_raw']:.4f} | {h5['p_holm']:.4f} | "
        f"{bool(h5['concluded'])} |",
        "",
        "## H2 detail",
        "",
        f"C_w {h2['side_a']} {h2['c_w_a']:.4f} (versions "
        f"{h2['c_w_version_min']:.4f}-{h2['c_w_version_max']:.4f}), {h2['side_b']} "
        f"{h2['c_w_b']:.4f}; d-bar {_f(h2['d_bar'])} (se {h2['se']:.4f}, df "
        f"{int(h2['df'])}); 90% CI [{_f(h2['ci90_low'])}, {_f(h2['ci90_high'])}], "
        f"95% CI [{_f(h2['ci95_low'])}, {_f(h2['ci95_high'])}]; non-inferiority p "
        f"{h2[f'noninferiority_p{s1}']:.4f} (m={m1}), "
        f"{h2[f'noninferiority_p{s2}']:.4f} (m={m2}); rho (folds) "
        f"{h2['rho_folds']:.3f}; bootstrap 95% CI [{_f(h2['boot_ci95_low'])}, "
        f"{_f(h2['boot_ci95_high'])}] (rho {h2['boot_rho']:.3f}, "
        f"{int(h2['boot_n'])} replicates).",
        "",
        f"Coverage of the {int(h2['n_coexp_masks_outer'])} outer-fold co-expression "
        "masks behind the final fits (share of the 5,305 assigned proteins): median "
        f"{h2['coverage_outer_median']:.4f} ({h2['coverage_outer_min']:.4f}-"
        f"{h2['coverage_outer_max']:.4f}); all {int(h2['n_coexp_masks_all'])} "
        f"primary masks (outer and inner): median {h2['coverage_all_median']:.4f} "
        f"({h2['coverage_all_min']:.4f}-{h2['coverage_all_max']:.4f}). "
        f"{int(h2['n_fits_checked'])} co-expression fits received exactly the "
        "proteins their mask covers.",
        "",
        "## H4 detail",
        "",
        f"T(expert) {_f(h4['estimate'], 5)}; permuted T mean "
        f"{_f(h4['h4_t_perm_mean'], 5)} (sd {h4['h4_t_perm_sd']:.5f}); "
        f"{int(h4['h4_n_at_or_above'])} of {int(h4['h4_n_permutations'])} at or "
        f"above; p {h4['p_raw']:.4f}. Raw stability: mean S expert "
        f"{h4['h4_mean_s_expert']:.4f}, permuted {h4['h4_mean_s_perm']:.4f} "
        f"({int(h4['h4_n_perm_s_at_or_above'])} at or above); mean kappa "
        f"{h4['h4_mean_kappa_expert']:.4f} vs {h4['h4_mean_kappa_perm']:.4f} "
        f"({int(h4['h4_n_perm_kappa_at_or_above'])} at or above); mean h "
        f"{h4['h4_mean_h_expert']:.4f} vs {h4['h4_mean_h_perm']:.4f}. Positive "
        f"control: lowest co-expression mean S {h4['h4_coexp_min_mean_s']:.4f} vs "
        f"highest static {h4['h4_static_max_mean_s']:.4f} -> "
        f"{bool(h4['h4_positive_control'])}.",
        "",
        "## Notes",
        "",
    ]
    lines += [f"- {note}" for note in notes]
    return "\n".join(lines) + "\n"


def log_lines(
    cfg: DictConfig,
    result: pd.DataFrame,
    holm_info: Mapping[float, Mapping[str, Mapping[str, Any]]],
    notes: Sequence[str],
    check_lines: Sequence[str],
    inputs: Sequence[Path],
    margins: Sequence[float],
) -> list[str]:
    """The run's log (aggregates only)."""
    block = cfg.secondary
    lines = [
        "Secondary contrasts (H2, H4, H5) with Holm",
        f"Date       : {datetime.now(UTC).isoformat(timespec='seconds')}",
        f"Git HEAD   : {_git_sha()}",
        f"Repetitions: {list(block.reps)}; margins {list(block.margins)}; alpha "
        f"{block.alpha}; bootstrap {block.n_boot} (seed {cfg.seed})",
        f"H5 status  : {block.h5.status}",
        "",
        "Store checks:",
        *check_lines,
        "",
        "Input files (sha256):",
    ]
    for path in inputs:
        lines.append(f"  {Path(path).name:<28} {_sha256(Path(path))}")
    lines += ["", "Holm within {H2, H4, H5}:"]
    for m in margins:
        family = holm_info[m]
        cells = "; ".join(
            f"{name} p {v['p_raw']:.4f} -> {v['p_holm']:.4f} "
            f"({'concluded' if v['concluded'] else 'not concluded'})"
            for name, v in family.items()
        )
        lines.append(f"  H2 at m = {m}: {cells}")
    report = markdown_report(result, notes, margins, list(block.reps))
    lines += ["", report.split("\n", 2)[2].rstrip("\n")]
    return lines


@hydra.main(
    config_path="../configs", config_name="experiment/secondary", version_base=None
)
def main(cfg: DictConfig) -> None:
    set_all_seeds(int(cfg.seed))
    run_secondary(cfg)


if __name__ == "__main__":
    main()
