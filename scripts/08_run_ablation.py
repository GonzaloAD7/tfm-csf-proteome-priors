"""Primary contrasts: H1 and H3 (ADR-0024, ADR-0025).

Reads the prediction stores and per-fold tables of every arm and the
cohort's labels, and computes, exactly as preregistered:

* **H1 (decides):** d_j = C_j(``pae_cox``, expert) − mean over
  ``perm_s0001`` … ``perm_s0030`` of C_j(``pae_cox``, ·) on the J = 25 outer
  folds; corrected resampled t with its 90% and 95% intervals, TOST with
  m = 0.03 and 0.02, superiority (95% CI above 0), the reading table and the
  one-sided 95% upper bound; the randomization test with C_w averaged over
  the five repetitions (R = 30).
* **H1 (reference):** the same with ``pc1_cox``, plus its randomization test
  in repetition 1 with R = 999; checked against the quantities that the
  ``pc1_cox`` run stored.
* **H3:** d_j = C_j(``tabpfn_interval``) − C_j(``logit_interval``),
  non-inferiority with m = 0.03 and 0.02.
* **Descriptive:** Δ_práctico (TabPFN − ``coxnet``), TabPFN −
  ``hgb_interval`` and ``hgb_interval`` − ``logit_interval``, with intervals
  and no decision.
* For every contrast the correlation of the two arms' per-fold C and the
  paired bootstrap (comparison only); C_w of every arm; whether H1 and H3
  also survive Holm across the two (a check).

Before computing anything it checks every store (fold table = predictions,
:func:`tfm.training.nested_cv.verify_store`) and that the proteomic stores
share the data fingerprint and metric settings. Nothing is fitted. Outputs
hold aggregates only.

Usage::

    python scripts/08_run_ablation.py
"""

from __future__ import annotations

import hashlib
import subprocess
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from tfm.evaluation.contrasts import (
    ContrastSpec,
    arm_summary,
    bootstrap_contrast,
    check_shared_identity,
    contrast_statistics,
    cw_all,
    fold_differences,
    margin_suffix,
    randomization_test,
    store_identities,
)
from tfm.evaluation.statistical import holm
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

# store_identities and check_shared_identity live in tfm.evaluation.contrasts,
# because the secondary contrasts use them too.

#: Columns of ``primary_contrasts.csv`` (others are appended per margin).
CONTRAST_COLUMNS: tuple[str, ...] = (
    "contrast",
    "hypothesis",
    "role",
    "kind",
    "arm_a",
    "mask_a",
    "arm_b",
    "comparator",
    "n_masks_b",
    "n_folds",
    "n_train_mean",
    "n_test_mean",
    "c_w_a",
    "c_w_b",
    "c_fold_mean_a",
    "c_fold_mean_b",
    "rho_folds",
    "d_bar",
    "se",
    "df",
    "ci90_low",
    "ci90_high",
    "ci95_low",
    "ci95_high",
    "p_two_sided",
)
#: Spanish reading of :func:`tfm.evaluation.statistical.classify_h1`.
READING_ES: dict[str, str] = {
    "relevant_benefit": "aporta, relevante",
    "benefit_below_margin": "aporta, menos que el margen",
    "benefit_uncertain_relevance": "aporta, relevancia incierta",
    "equivalent": "equivalentes",
    "harm": "experta peor",
    "inconclusive": "no concluyente",
}
#: Display names of the arms in the thesis tables.
ARM_ES: dict[str, str] = {
    "clinical_light": "Clínico ligero",
    "clinical_full": "Clínico completo",
    "clinical_csf": "Clínico + LCR",
    "coxnet": "Cox con red elástica",
    "pca_cox": "PCA + Cox",
    "pc1_cox": "PC1 por pathway + Cox",
    "pae_cox": "Pathway-AE + Cox",
    "vae_cox": "VAE + Cox",
    "logit_interval": "Logística por intervalos",
    "hgb_interval": "HGB por intervalos",
    "tabpfn_interval": "TabPFN por intervalos",
}
#: Short labels of the contrasts in the thesis table.
CONTRAST_ES: dict[str, str] = {
    "h1_pae_cox": "H1, Pathway-AE (decide)",
    "h1_pc1_cox": "H1, PC1 por pathway (ref.)",
    "h3": "H3, TabPFN $-$ logística",
    "practical": "TabPFN $-$ Cox red elástica",
    "tabpfn_vs_hgb": "TabPFN $-$ HGB",
    "hgb_vs_logit": "HGB $-$ logística",
}


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _plain(node: Any) -> Any:
    return (
        OmegaConf.to_container(node, resolve=True)
        if OmegaConf.is_config(node)
        else node
    )


def _write_text(path: Path, text: str) -> None:
    """UTF-8 with LF line endings (identical on every platform)."""
    ensure_dir(path.parent)
    path.write_bytes(text.encode("utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def permuted_ids(n: int) -> tuple[str, ...]:
    """``perm_s0001`` … ``perm_s{n}``."""
    if n < 1:
        raise ValueError(f"Need at least one permuted mask, got {n}.")
    return tuple(f"perm_s{r:04d}" for r in range(1, n + 1))


def resolve_masks(value: Any, n_permutations: int) -> tuple[str, ...]:
    """``"permuted"`` → the first ``n_permutations`` permuted masks."""
    if isinstance(value, str):
        if value != "permuted":
            raise ValueError(f"Unknown mask list {value!r}.")
        return permuted_ids(n_permutations)
    return tuple(str(v) for v in value)


def contrast_specs(block: DictConfig) -> list[ContrastSpec]:
    """The contrasts of ``ablation.contrasts``."""
    n_perm = int(block.n_permutations)
    specs = []
    for item in _plain(block.contrasts):
        specs.append(
            ContrastSpec(
                name=str(item["name"]),
                hypothesis=str(item["hypothesis"]),
                role=str(item["role"]),
                kind=str(item["kind"]),
                arm_a=str(item["arm_a"]),
                mask_a=str(item["mask_a"]),
                arm_b=str(item["arm_b"]),
                masks_b=resolve_masks(item["masks_b"], n_perm),
            )
        )
    names = [s.name for s in specs]
    if len(set(names)) != len(names):
        raise ValueError("Two contrasts share a name.")
    return specs


def comparator_label(masks: Sequence[str]) -> str:
    """Readable name of a comparator mask list."""
    if len(masks) == 1:
        return masks[0]
    return f"mean of {masks[0]}..{masks[-1]} ({len(masks)} masks)"


def holm_checks(
    rows: Mapping[str, Mapping[str, Any]], names: Sequence[str], m: float
) -> dict[str, Any]:
    """Holm across H1 and H3 (a check only: each is tested at its own α).

    H1 has two tests (equivalence and superiority) that are not adjusted
    against each other, so Holm is applied twice, once with each of them
    next to H3's non-inferiority p, all at the deciding margin.
    """
    h1_name, h3_name = names
    suffix = margin_suffix(m)
    h1, h3 = rows[h1_name], rows[h3_name]
    p_h3 = float(h3[f"noninferiority_p{suffix}"])
    with_eq = holm({"H1": float(h1[f"tost_p{suffix}"]), "H3": p_h3})
    with_sup = holm({"H1": float(h1["superiority_p"]), "H3": p_h3})
    return {
        "margin": m,
        "h1_equivalence_p": float(h1[f"tost_p{suffix}"]),
        "h1_superiority_p": float(h1["superiority_p"]),
        "h3_noninferiority_p": p_h3,
        "with_equivalence": with_eq,
        "with_superiority": with_sup,
    }


def interpretation_notes(rows: Mapping[str, Mapping[str, Any]], m: float) -> list[str]:
    """What the preregistered second reading table can and cannot say yet."""
    suffix = margin_suffix(m)
    notes = []
    pae = rows.get("h1_pae_cox")
    pc1 = rows.get("h1_pc1_cox")
    if pae is not None:
        reading = str(pae[f"h1_reading{suffix}"])
        if reading.startswith(("relevant_benefit", "benefit")):
            notes.append(
                "Delta_bio > 0 with the deciding arm: its reading needs Delta_datos "
                "(H2) and Delta_bio-perp (conditional), not "
                "computed here."
            )
        else:
            notes.append(
                f"The deciding arm does not show Delta_bio > 0 (reading: {reading}), "
                "so the second reading table (Delta_datos, Delta_bio-perp) does not "
                "apply to it."
            )
    if pae is not None and pc1 is not None:
        r_pae = str(pae[f"h1_reading{suffix}"])
        r_pc1 = str(pc1[f"h1_reading{suffix}"])
        if r_pae == r_pc1:
            notes.append(f"pae_cox and pc1_cox give the same reading ({r_pae}).")
        else:
            notes.append(
                f"pae_cox ({r_pae}) and pc1_cox ({r_pc1}) disagree: discussed in the "
                "thesis (pae_cox decides)."
            )
    return notes


def compare_stored_pc1(
    stored: pd.DataFrame, row: Mapping[str, Any], tol: float = 1e-12
) -> list[str]:
    """The pc1_cox run stored its H1 quantities: they must equal these."""
    if len(stored) != 1:
        raise ValueError("pc1_cox_h1.csv must hold one row.")
    s = stored.iloc[0]
    pairs = {
        "d_bar": "d_bar",
        "se": "se",
        "ci90_low": "ci90_low",
        "ci90_high": "ci90_high",
        "ci95_low": "ci95_low",
        "ci95_high": "ci95_high",
        "p_two_sided": "p_two_sided",
        "cw_expert": "rand_stat_expert",
        "p_randomization": "rand_p",
    }
    lines = []
    for stored_key, key in pairs.items():
        a, b = float(s[stored_key]), float(row[key])
        status = "MATCH" if abs(a - b) <= tol else "DIFFER"
        lines.append(f"    {stored_key:<16} stored {a:+.10f}  now {b:+.10f}  {status}")
        if status == "DIFFER":
            raise RuntimeError(f"pc1_cox {stored_key}: stored {a} != recomputed {b}.")
    return lines


# -----------------------------------------------------------------------------
# Thesis tables (Spanish, decimal comma).
# -----------------------------------------------------------------------------


def _num(x: float, nd: int = 3) -> str:
    """``0{,}743`` in math mode, with a real minus sign."""
    text = f"{x:.{nd}f}".replace(".", "{,}")
    return f"${text}$"


def _interval(low: float, high: float) -> str:
    return f"[{_num(low)}; {_num(high)}]"


def contrasts_tex(rows: Sequence[Mapping[str, Any]], margins: Sequence[float]) -> str:
    """The thesis table of the six contrasts."""
    m1, m2 = margin_suffix(margins[0]), margin_suffix(margins[1])

    def verdict(row: Mapping[str, Any], suffix: str) -> str:
        if row["kind"] == "h1":
            return READING_ES[str(row[f"h1_reading{suffix}"])]
        if row["kind"] == "noninferiority":
            return "no inferior" if row[f"noninferior{suffix}"] else "no demostrada"
        return "descriptivo"

    lines = [
        "% Generado por scripts/08_run_ablation.py a partir de",
        "% reports/tables/primary_contrasts.csv. No editar a mano.",
        r"\begin{tabular}{l r c c r >{\raggedright\arraybackslash}p{1.8cm} "
        r">{\raggedright\arraybackslash}p{1.8cm}}",
        r"\hline",
        r"Contraste & $\bar d$ & IC 90\,\% & IC 95\,\% & $\rho$ & "
        rf"Lectura, $m = {_num(margins[0], 2)[1:-1]}$ & "
        rf"Lectura, $m = {_num(margins[1], 2)[1:-1]}$ \\",
        r"\hline",
    ]
    for row in rows:
        lines.append(
            f"{CONTRAST_ES.get(str(row['contrast']), str(row['contrast']))} & "
            f"{_num(float(row['d_bar']))} & "
            f"{_interval(float(row['ci90_low']), float(row['ci90_high']))} & "
            f"{_interval(float(row['ci95_low']), float(row['ci95_high']))} & "
            f"{_num(float(row['rho_folds']), 2)} & {verdict(row, m1)} & "
            f"{verdict(row, m2)} \\\\"
        )
    lines += [r"\hline", r"\end{tabular}", ""]
    return "\n".join(lines)


def arms_tex(arms: pd.DataFrame) -> str:
    """The thesis table of C_w of every arm."""
    lines = [
        "% Generado por scripts/08_run_ablation.py a partir de",
        "% reports/tables/primary_contrasts_arms.csv. No editar a mano.",
        r"\begin{tabular}{l l r c c}",
        r"\hline",
        r"Brazo & Máscara & $C_w$ & $C_w$ por rep. & C por part. \\",
        r"\hline",
    ]
    for _, row in arms.iterrows():
        mask = str(row["masks"])
        if mask == "none":
            mask_es = "---"
        elif mask == "expert_tau1":
            mask_es = "experta"
        else:
            mask_es = f"{int(row['n_masks'])} permutadas (media)"
        lines.append(
            f"{ARM_ES.get(str(row['arm']), str(row['arm']))} & {mask_es} & "
            f"{_num(float(row['c_w']))} & "
            f"{_num(float(row['c_w_rep_min']))}--{_num(float(row['c_w_rep_max']))} & "
            f"{_num(float(row['c_fold_min']))}--{_num(float(row['c_fold_max']))} \\\\"
        )
    lines += [r"\hline", r"\end{tabular}", ""]
    return "\n".join(lines)


# -----------------------------------------------------------------------------
# The run.
# -----------------------------------------------------------------------------


def run_ablation(cfg: DictConfig, *, base_yaml: Path | None = None) -> dict[str, Any]:
    """Compute and write the primary contrasts.

    Args:
        cfg: The composed config (``configs/experiment/ablation.yaml``).
        base_yaml: Versioned config holding Gate G0 (tests only).

    Returns:
        ``{"contrasts": DataFrame, "arms": DataFrame, "holm": dict}``.

    Raises:
        G0NotPassedError: If Gate G0 is closed (nothing is read or written).
    """
    gate = g0_gate(cfg, base_yaml=base_yaml)
    if not gate.open:
        raise G0NotPassedError(
            "The primary contrasts read proteomic outcome results: Gate G0 must be "
            "open (ADR-0017, ADR-0028)."
        )
    block = cfg.ablation
    reps = [int(r) for r in block.reps]
    margins = [float(m) for m in block.margins]
    alpha = float(block.alpha)
    n_perm = int(block.n_permutations)
    seed = int(cfg.seed)
    store = store_from_config(cfg)
    outputs = block.outputs
    specs = contrast_specs(block)
    arm_items = [
        (str(item["arm"]), resolve_masks(item["masks"], n_perm))
        for item in _plain(block.arms)
    ]
    contrast_arms = sorted({s.arm_a for s in specs} | {s.arm_b for s in specs})
    all_arms = sorted(set(contrast_arms) | {a for a, _ in arm_items})

    data = load_cohort_data(cfg, with_proteomics=False, base_yaml=base_yaml)
    labels = data.labels

    # Store checks.
    check_lines = []
    identities = store_identities(store, all_arms)
    check_shared_identity({a: identities[a] for a in contrast_arms})
    for arm in all_arms:
        verified = verify_store(store, arm, labels)
        n_masks = int(verified["mask_id"].nunique())
        check_lines.append(
            f"  {arm:<16} fingerprint {identities[arm]['data_fingerprint'][:8]}  "
            f"masks {n_masks:>4}  fold table = predictions (C_w per mask and "
            "repetition): OK"
        )
    tables = {}
    for arm in all_arms:
        table = read_fold_table(store, arm)
        tables[arm] = table[table["rep"].isin(reps)].reset_index(drop=True)
    for arm, table in tables.items():
        folds = table[["rep", "outer_fold"]].drop_duplicates()
        if len(folds) != 5 * len(reps):
            raise RuntimeError(
                f"Store {arm!r} holds {len(folds)} folds, not {5 * len(reps)}."
            )
    predictions = {}
    for arm in contrast_arms:
        pred = read_predictions(store, arm)
        predictions[arm] = pred[(pred["seed"] == -1) & pred["rep"].isin(reps)][
            ["rep", "outer_fold", "RID", "mask_id", "seed", "risk"]
        ].reset_index(drop=True)

    # Contrasts.
    randomization = {str(r["contrast"]): r for r in _plain(block.randomization)}
    rows: dict[str, dict[str, Any]] = {}
    fold_frames = []
    for spec in specs:
        diffs = fold_differences(
            tables[spec.arm_a], spec.mask_a, tables[spec.arm_b], spec.masks_b
        )
        stats = contrast_statistics(diffs, spec.kind, margins=margins, alpha=alpha)
        boot = bootstrap_contrast(
            predictions[spec.arm_a],
            spec.mask_a,
            predictions[spec.arm_b],
            spec.masks_b,
            labels,
            seed=seed,
            n_boot=int(block.n_boot),
        )
        row: dict[str, Any] = {
            "contrast": spec.name,
            "hypothesis": spec.hypothesis,
            "role": spec.role,
            "kind": spec.kind,
            "arm_a": spec.arm_a,
            "mask_a": spec.mask_a,
            "arm_b": spec.arm_b,
            "comparator": comparator_label(spec.masks_b),
            "n_masks_b": len(spec.masks_b),
            "c_w_a": cw_all(tables[spec.arm_a], spec.mask_a),
            "c_w_b": float(
                np.mean([cw_all(tables[spec.arm_b], m) for m in spec.masks_b])
            ),
        }
        row.update(stats)
        row.update(boot)
        if spec.name in randomization:
            item = randomization[spec.name]
            rand = randomization_test(
                tables[spec.arm_a],
                spec.mask_a,
                permuted_ids(int(item["n_permutations"])),
                [int(r) for r in item["reps"]],
            )
            row.update(rand.summary())
        rows[spec.name] = row
        frame = diffs.reset_index()[["rep", "outer_fold", "c_a", "c_b", "d"]]
        frame.insert(0, "contrast", spec.name)
        fold_frames.append(frame)

    holm_info = holm_checks(rows, [str(n) for n in block.holm_check], margins[0])
    h1_name, h3_name = (str(n) for n in block.holm_check)
    for key, adjusted in (
        ("holm_with_equivalence_p", holm_info["with_equivalence"]),
        ("holm_with_superiority_p", holm_info["with_superiority"]),
    ):
        rows[h1_name][key] = adjusted["H1"]
        rows[h3_name][key] = adjusted["H3"]
    notes = interpretation_notes(rows, margins[0])

    stored_pc1 = None
    pc1_lines: list[str] = []
    pc1_path = Path(str(block.pc1_cox_h1_table))
    if "h1_pc1_cox" in rows and pc1_path.exists():
        stored_pc1 = pd.read_csv(pc1_path)
        pc1_lines = compare_stored_pc1(stored_pc1, rows["h1_pc1_cox"])

    # Tables.
    extra = sorted({k for r in rows.values() for k in r} - set(CONTRAST_COLUMNS))
    contrasts = pd.DataFrame(list(rows.values()))[list(CONTRAST_COLUMNS) + extra]
    folds = pd.concat(fold_frames, ignore_index=True)
    arm_rows = []
    for arm, masks in arm_items:
        summary = arm_summary(tables[arm], masks)
        label = masks[0] if len(masks) == 1 else "permuted"
        arm_rows.append({"arm": arm, "masks": label, **summary})
    arms = pd.DataFrame(arm_rows)

    out_table = Path(str(outputs.table))
    _write_text(out_table, contrasts.to_csv(index=False, lineterminator="\n"))
    _write_text(
        Path(str(outputs.folds)), folds.to_csv(index=False, lineterminator="\n")
    )
    _write_text(Path(str(outputs.arms)), arms.to_csv(index=False, lineterminator="\n"))
    _write_text(Path(str(outputs.tex)), contrasts_tex(list(rows.values()), margins))
    _write_text(Path(str(outputs.arms_tex)), arms_tex(arms))
    report = markdown_report(contrasts, arms, holm_info, notes, margins, reps)
    _write_text(Path(str(outputs.markdown)), report)
    log = log_lines(
        cfg, contrasts, arms, holm_info, notes, check_lines, pc1_lines, store, all_arms
    )
    _write_text(Path(str(outputs.log)), "\n".join(log) + "\n")
    logger.info("Primary contrasts written to %s", out_table)
    return {"contrasts": contrasts, "arms": arms, "holm": holm_info, "folds": folds}


# -----------------------------------------------------------------------------
# Readable outputs.
# -----------------------------------------------------------------------------


def _f(x: Any, nd: int = 4) -> str:
    return f"{float(x):+.{nd}f}"


def markdown_report(
    contrasts: pd.DataFrame,
    arms: pd.DataFrame,
    holm_info: Mapping[str, Any],
    notes: Sequence[str],
    margins: Sequence[float],
    reps: Sequence[int],
) -> str:
    """``primary_contrasts.md``: the same numbers, readable."""
    m1, m2 = margin_suffix(margins[0]), margin_suffix(margins[1])
    lines = [
        "# Primary contrasts",
        "",
        "Generated by `scripts/08_run_ablation.py` from the prediction stores; "
        f"repetitions {', '.join(str(r) for r in reps)} ({5 * len(reps)} outer "
        "folds). Corrected resampled t over the per-fold differences d_j "
        "(Nadeau-Bengio, Bouckaert-Frank); margins "
        f"{margins[0]} (decides) and {margins[1]}; decision rules in ADR-0025.",
        "",
        "## C_w of every arm",
        "",
        "| Arm | Mask | C_w | C_w by repetition | Per-fold C | Uno's C | AUC 24 "
        "| AUC 36 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for _, a in arms.iterrows():
        mask = (
            a["masks"]
            if a["masks"] != "permuted"
            else f"{int(a['n_masks'])} permuted (mean)"
        )
        lines.append(
            f"| {a['arm']} | {mask} | {a['c_w']:.4f} | {a['c_w_rep_min']:.4f}-"
            f"{a['c_w_rep_max']:.4f} | {a['c_fold_min']:.4f}-{a['c_fold_max']:.4f} | "
            f"{a['uno_c']:.4f} | {a['auc_24']:.4f} | {a['auc_36']:.4f} |"
        )
    lines += [
        "",
        "## Contrasts",
        "",
        "| Contrast | A | B | d-bar | 90% CI | 95% CI | rho (folds) "
        "| bootstrap 95% CI | Decision |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for _, c in contrasts.iterrows():
        if c["kind"] == "h1":
            decision = (
                f"m={margins[0]}: {c[f'h1_reading{m1}']}; m={margins[1]}: "
                f"{c[f'h1_reading{m2}']}"
            )
        elif c["kind"] == "noninferiority":
            decision = (
                f"non-inferior at m={margins[0]}: {bool(c[f'noninferior{m1}'])}; "
                f"at m={margins[1]}: {bool(c[f'noninferior{m2}'])}"
            )
        else:
            decision = "descriptive"
        lines.append(
            f"| {c['contrast']} | {c['arm_a']} ({c['mask_a']}) | {c['arm_b']} "
            f"({c['comparator']}) | {_f(c['d_bar'])} | [{_f(c['ci90_low'])}, "
            f"{_f(c['ci90_high'])}] | [{_f(c['ci95_low'])}, {_f(c['ci95_high'])}] | "
            f"{c['rho_folds']:.3f} | [{_f(c['boot_ci95_low'])}, "
            f"{_f(c['boot_ci95_high'])}] | {decision} |"
        )
    lines += ["", "## H1 detail", ""]
    for _, c in contrasts[contrasts["kind"] == "h1"].iterrows():
        lines += [
            f"**{c['contrast']}** ({c['role']}): C_w expert {c['c_w_a']:.4f}, mean "
            f"C_w of the {int(c['n_masks_b'])} permuted masks {c['c_w_b']:.4f}; "
            f"d-bar {_f(c['d_bar'])} (se {c['se']:.4f}, df {int(c['df'])}); "
            f"one-sided 95% upper bound {_f(c['upper_bound_95'])}; "
            f"TOST p {c[f'tost_p{m1}']:.4f} (m={margins[0]}), "
            f"{c[f'tost_p{m2}']:.4f} (m={margins[1]}); superiority p "
            f"{c['superiority_p']:.4f} (superior: {bool(c['superior'])}); "
            f"randomization over repetitions {c['rand_reps']}: expert "
            f"{c['rand_stat_expert']:.4f}, {int(c['rand_n_controls'])} controls mean "
            f"{c['rand_controls_mean']:.4f} (2.5-97.5%: {c['rand_controls_q025']:.4f}-"
            f"{c['rand_controls_q975']:.4f}), {int(c['rand_n_at_or_above'])} at or "
            f"above, p = {c['rand_p']:.4f}.",
            "",
        ]
    lines += ["## H3 detail", ""]
    for _, c in contrasts[contrasts["kind"] == "noninferiority"].iterrows():
        lines += [
            f"**{c['contrast']}**: C_w {c['arm_a']} {c['c_w_a']:.4f}, {c['arm_b']} "
            f"{c['c_w_b']:.4f}; d-bar {_f(c['d_bar'])} (se {c['se']:.4f}); lower "
            f"limit of the 90% CI {_f(c['ci90_low'])}; non-inferiority p "
            f"{c[f'noninferiority_p{m1}']:.4f} (m={margins[0]}), "
            f"{c[f'noninferiority_p{m2}']:.4f} (m={margins[1]}).",
            "",
        ]
    wq, ws = holm_info["with_equivalence"], holm_info["with_superiority"]
    lines += [
        "## Holm across H1 and H3 (check only)",
        "",
        f"At m = {holm_info['margin']}: with H1's equivalence p "
        f"({holm_info['h1_equivalence_p']:.4f}) and H3's non-inferiority p "
        f"({holm_info['h3_noninferiority_p']:.4f}), adjusted H1 {wq['H1']:.4f}, H3 "
        f"{wq['H3']:.4f}; with H1's superiority p "
        f"({holm_info['h1_superiority_p']:.4f}), adjusted H1 {ws['H1']:.4f}, H3 "
        f"{ws['H3']:.4f}.",
        "",
        "## Interpretation",
        "",
    ]
    lines += [f"- {note}" for note in notes]
    return "\n".join(lines) + "\n"


def log_lines(
    cfg: DictConfig,
    contrasts: pd.DataFrame,
    arms: pd.DataFrame,
    holm_info: Mapping[str, Any],
    notes: Sequence[str],
    check_lines: Sequence[str],
    pc1_lines: Sequence[str],
    store: Any,
    all_arms: Sequence[str],
) -> list[str]:
    """The run's log (aggregates only)."""
    block = cfg.ablation
    lines = [
        "Primary contrasts (H1, H3)",
        f"Date       : {datetime.now(UTC).isoformat(timespec='seconds')}",
        f"Git HEAD   : {_git_sha()}",
        f"Repetitions: {list(block.reps)}; margins {list(block.margins)}; alpha "
        f"{block.alpha}; bootstrap {block.n_boot} (seed {cfg.seed})",
        "",
        "Store checks:",
        *check_lines,
        "",
        "Input files (sha256):",
    ]
    for arm in all_arms:
        for path in (store.fold_table_path(arm), store.predictions_path(arm)):
            lines.append(f"  {Path(path).name:<28} {_sha256(Path(path))}")
    lines += ["", "C_w of every arm:"]
    for _, a in arms.iterrows():
        lines.append(
            f"  {a['arm']:<16} {a['masks']:<12} C_w {a['c_w']:.4f} "
            f"(repetitions {a['c_w_rep_min']:.4f}-{a['c_w_rep_max']:.4f}; folds "
            f"{a['c_fold_min']:.4f}-{a['c_fold_max']:.4f})"
        )
    lines += ["", "Contrasts:"]
    for _, c in contrasts.iterrows():
        lines.append(
            f"  {c['contrast']:<14} d-bar {_f(c['d_bar'])}  90% [{_f(c['ci90_low'])}, "
            f"{_f(c['ci90_high'])}]  95% [{_f(c['ci95_low'])}, {_f(c['ci95_high'])}]  "
            f"rho {c['rho_folds']:.3f}  bootstrap [{_f(c['boot_ci95_low'])}, "
            f"{_f(c['boot_ci95_high'])}] (rho {c['boot_rho']:.3f})"
        )
    report = markdown_report(
        contrasts, arms, holm_info, notes, list(block.margins), list(block.reps)
    )
    detail = report.split("## H1 detail", 1)[1]
    lines += ["", "## H1 detail" + detail.rstrip("\n")]
    if pc1_lines:
        lines += [
            "",
            "pc1_cox: its stored H1 quantities against this run:",
            *pc1_lines,
        ]
    return lines


@hydra.main(
    config_path="../configs", config_name="experiment/ablation", version_base=None
)
def main(cfg: DictConfig) -> None:
    set_all_seeds(int(cfg.seed))
    run_ablation(cfg)


if __name__ == "__main__":
    main()
