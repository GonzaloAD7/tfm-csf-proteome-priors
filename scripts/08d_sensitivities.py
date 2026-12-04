"""Δ_bio⊥, a preregistered sensitivity (ADR-0025).

Repetition 1 with the train-fold PC1 removed from the proteome (the stores
``pae_cox__nopc1`` and ``pc1_cox__nopc1`` of the ``nopc1`` variant), reported
next to the primary result and without Holm. For each
arm, on repetition 1 of its main store and of its variant's store:

* **H1 rules**: d_j = C_j(expert) − mean over ``perm_s0001`` …
  ``perm_s0030`` of C_j on the J = 5 outer folds; corrected resampled t with
  its 90% and 95% intervals, TOST with m = 0.03 and 0.02, superiority, the
  one-sided 95% upper bound and the reading table. For ``pae_cox`` this is
  the preregistered test.
* **Randomization test** over repetition 1: ``pc1_cox`` against its
  999 permuted masks (the preregistered test for that arm); ``pae_cox``
  against its 30 (comparison only).
* The paired bootstrap of the difference in C_w (comparison only).

The H1 rows of the primary contrasts over the 25 folds are quoted next to
them. Nothing is fitted.

Before computing anything it checks every store (fold table = predictions,
:func:`tfm.training.nested_cv.verify_store`); that the four stores share the
data fingerprint and metric settings, that ``remove_pc1`` is false in the
main stores and true in the variant's, that each variant store has its main
store's identity and arm settings except the declared differences, that a
variant store holds repetition 1 only and exactly its masks, and that both
stores of an arm hold the same folds with the same sizes and comparable
pairs. It then checks that repetition 1 of the main analysis gives the
primary contrasts' per-fold differences, that ``pc1_cox``'s randomization
test equals the one they reported, and that the variant's ``pc1_cox``
quantities equal the
ones its arm run stored. A failed check raises before anything is written.
Outputs hold aggregates only.

Usage::

    python scripts/08d_sensitivities.py
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf
from scipy import stats

from tfm.evaluation.contrasts import (
    FOLD_KEYS,
    SHARED_IDENTITY,
    bootstrap_contrast,
    contrast_statistics,
    cw_all,
    fold_differences,
    margin_suffix,
    randomization_test,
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
from tfm.training.variants import STORE_SEPARATOR
from tfm.utils.io import ensure_dir
from tfm.utils.logging import get_logger
from tfm.utils.seeds import set_all_seeds

logger = get_logger(__name__)

#: Identity keys a variant store may not share with its main store.
VARIANT_IDENTITY_KEYS: tuple[str, ...] = ("remove_pc1", "arm_config_sha256")
#: Per-fold columns that both stores of an arm must agree on (same test
#: patients: the comparable pairs depend on their outcomes only).
FOLD_SIZE_COLUMNS: tuple[str, ...] = ("n_train", "n_test", "n_events", "n_comparable")
#: Columns of ``sensitivities_preregistered.csv`` before the per-margin ones.
LEAD_COLUMNS: tuple[str, ...] = (
    "contrast",
    "role",
    "arm",
    "analysis",
    "store",
    "remove_pc1",
    "reps",
    "n_folds",
    "n_masks_b",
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
    "upper_bound_95",
    "superiority_p",
    "superior",
)
#: Columns after the per-margin ones.
TAIL_COLUMNS: tuple[str, ...] = (
    "boot_estimate",
    "boot_cw_a",
    "boot_cw_b",
    "boot_ci95_low",
    "boot_ci95_high",
    "boot_rho",
    "boot_n",
    "rand_reps",
    "rand_stat_expert",
    "rand_n_controls",
    "rand_controls_mean",
    "rand_controls_q025",
    "rand_controls_q975",
    "rand_n_at_or_above",
    "rand_p",
)
#: Stored H1 quantities of a ``pc1_cox`` arm run (its ``_h1.csv`` columns) and the
#: column of this run that must equal each.
STORED_H1_PAIRS: dict[str, str] = {
    "n_folds": "n_folds",
    "n_contrast_masks": "n_masks_b",
    "d_bar": "d_bar",
    "se": "se",
    "df": "df",
    "ci90_low": "ci90_low",
    "ci90_high": "ci90_high",
    "ci95_low": "ci95_low",
    "ci95_high": "ci95_high",
    "p_two_sided": "p_two_sided",
    "n_randomization_masks": "rand_n_controls",
    "cw_expert": "rand_stat_expert",
    "cw_controls_mean": "rand_controls_mean",
    "n_controls_ge_expert": "rand_n_at_or_above",
    "p_randomization": "rand_p",
}
#: Randomization quantities that must equal the primary contrasts' when they
#: ran the same test (same repetitions and R).
RANDOMIZATION_KEYS: tuple[str, ...] = (
    "rand_n_controls",
    "rand_stat_expert",
    "rand_controls_mean",
    "rand_n_at_or_above",
    "rand_p",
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
#: Display names of the arms in the thesis table.
ARM_ES: dict[str, str] = {
    "pae_cox": "Pathway-AE + Cox",
    "pc1_cox": "PC1 por pathway + Cox",
}
#: Spanish roles.
ROLE_ES: dict[str, str] = {"decides": "decide", "reference": "referencia"}
#: Readings that mean Δ_bio > 0.
BENEFIT: frozenset[str] = frozenset(
    {"relevant_benefit", "benefit_below_margin", "benefit_uncertain_relevance"}
)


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


def variant_store(arm: str, variant: str) -> str:
    """``<arm>__<variant>`` (:mod:`tfm.training.variants`)."""
    return f"{arm}{STORE_SEPARATOR}{variant}"


def reps_label(reps: Sequence[int]) -> str:
    """``1+2+3`` (the randomization test's own label)."""
    return "+".join(str(int(r)) for r in sorted(reps))


def parse_reps(value: Any) -> list[int]:
    """Repetitions from a ``1+2`` label, or from a number when pandas read a
    lone ``1`` as such."""
    return sorted(int(float(x)) for x in str(value).split("+"))


# -----------------------------------------------------------------------------
# Checks.
# -----------------------------------------------------------------------------


def read_meta(store: Any, name: str) -> dict[str, Any]:
    """A store's metadata (``<name>.meta.json``)."""
    path = Path(store.meta_path(name))
    if not path.exists():
        raise FileNotFoundError(f"Store {name!r} has no metadata: run its arm first.")
    meta: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return meta


def flatten(tree: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Dotted keys of the leaves of a nested mapping (lists are leaves)."""
    out: dict[str, Any] = {}
    for key, value in tree.items():
        dotted = f"{prefix}{key}"
        if isinstance(value, Mapping) and value:
            out.update(flatten(value, f"{dotted}."))
        else:
            out[dotted] = value
    return out


def config_differences(a: Mapping[str, Any], b: Mapping[str, Any]) -> list[str]:
    """Dotted keys whose value differs between two arm configs (or is absent
    from one of them)."""
    flat_a, flat_b = flatten(a), flatten(b)
    missing = object()
    return sorted(
        key
        for key in set(flat_a) | set(flat_b)
        if flat_a.get(key, missing) != flat_b.get(key, missing)
    )


def check_identities(
    metas: Mapping[tuple[str, str], Mapping[str, Any]],
    arms: Sequence[str],
    variant: str,
    allowed: Mapping[str, Sequence[str]],
) -> list[str]:
    """The four stores of the sensitivity must be comparable.

    * Every store shares :data:`tfm.evaluation.contrasts.SHARED_IDENTITY`
      except ``remove_pc1`` (data fingerprint, τ, AUC horizons, base seed,
      runner version).
    * ``remove_pc1`` is false in each main store and true in each variant's.
    * A variant store has its main store's identity (arm, seeds, survival
      horizons, …) except :data:`VARIANT_IDENTITY_KEYS`, and its main store's
      arm settings except the declared differences.

    Args:
        metas: ``(arm, "main" | variant)`` → the store's metadata.
        arms: The arms.
        variant: The variant's name.
        allowed: Arm → dotted keys of its arm config that may differ.

    Returns:
        Log lines.

    Raises:
        RuntimeError: Naming the first disagreement.
    """
    keys = [(arm, analysis) for arm in arms for analysis in ("main", variant)]
    first_key = keys[0]
    first = metas[first_key]["identity"]
    shared = [k for k in SHARED_IDENTITY if k != "remove_pc1"]
    for key in keys[1:]:
        identity = metas[key]["identity"]
        for item in shared:
            if identity.get(item) != first.get(item):
                raise RuntimeError(
                    f"Stores {first_key} and {key} differ in {item!r}: they cannot "
                    "be compared."
                )
    lines = [
        f"  shared by the {len(keys)} stores: "
        + ", ".join(f"{k} {json.dumps(first.get(k))}" for k in shared)
    ]
    for arm in arms:
        main = metas[(arm, "main")]
        var = metas[(arm, variant)]
        if main["identity"].get("remove_pc1") is not False:
            raise RuntimeError(f"The main store of {arm!r} has remove_pc1 != false.")
        if var["identity"].get("remove_pc1") is not True:
            raise RuntimeError(
                f"The {variant!r} store of {arm!r} was not run with the PC1 removed "
                "(remove_pc1 != true)."
            )
        every = set(main["identity"]) | set(var["identity"])
        for item in sorted(every - set(VARIANT_IDENTITY_KEYS)):
            if main["identity"].get(item) != var["identity"].get(item):
                raise RuntimeError(
                    f"The {variant!r} store of {arm!r} differs from the main store "
                    f"in {item!r}."
                )
        diff = config_differences(
            main.get("arm_config") or {}, var.get("arm_config") or {}
        )
        extra = [k for k in diff if k not in set(allowed.get(arm, ()))]
        if extra:
            raise RuntimeError(
                f"The {variant!r} store of {arm!r} was run with other arm settings: "
                f"{extra}."
            )
        lines.append(
            f"  {arm:<8} main remove_pc1 false, {variant} true; identity equal "
            "otherwise; arm settings equal"
            + (f" except {diff} (declared)" if diff else "")
        )
    return lines


def check_folds(main: pd.DataFrame, variant: pd.DataFrame, expert: str) -> list[str]:
    """Both stores of an arm hold the same folds with the same sizes.

    Compares, on the expert mask's rows of the same repetitions, the
    (rep, outer_fold) keys and :data:`FOLD_SIZE_COLUMNS`.

    Raises:
        RuntimeError: If they differ.
    """
    keys = list(FOLD_KEYS)
    a = main[main["mask_id"] == expert].set_index(keys).sort_index()
    b = variant[variant["mask_id"] == expert].set_index(keys).sort_index()
    if a.empty or not a.index.equals(b.index):
        raise RuntimeError(
            f"The two stores do not hold the same folds ({len(a)} vs {len(b)})."
        )
    for column in FOLD_SIZE_COLUMNS:
        if not np.array_equal(
            a[column].to_numpy(dtype=np.float64), b[column].to_numpy(dtype=np.float64)
        ):
            raise RuntimeError(
                f"Fold {column} differ between the two stores: not the same splits "
                "or patients."
            )
    return [
        f"{len(a)} folds; {', '.join(FOLD_SIZE_COLUMNS)} equal in every fold "
        f"(test sizes {int(a['n_test'].min())}-{int(a['n_test'].max())})"
    ]


def _compare(
    label: str,
    expected: Mapping[str, Any],
    got: Mapping[str, Any],
    pairs: Mapping[str, str],
    tol: float,
) -> list[str]:
    """``expected[k] == got[pairs[k]]`` within ``tol`` for every pair."""
    lines = []
    for stored_key, key in pairs.items():
        a, b = float(expected[stored_key]), float(got[key])
        ok = abs(a - b) <= tol
        lines.append(
            f"    {stored_key:<22} stored {a:+.10f}  now {b:+.10f}  "
            f"{'MATCH' if ok else 'DIFFER'}"
        )
        if not ok:
            raise RuntimeError(f"{label}: {stored_key} stored {a} != recomputed {b}.")
    return lines


def compare_primary_folds(
    primary_folds: pd.DataFrame,
    contrast: str,
    diffs: pd.DataFrame,
    reps: Sequence[int],
    tol: float,
) -> list[str]:
    """Repetition 1 of the main analysis gives the primary contrasts' c_a, c_b, d.

    Raises:
        RuntimeError: If a fold is missing or a value differs.
    """
    rows = primary_folds[
        (primary_folds["contrast"] == contrast) & primary_folds["rep"].isin(reps)
    ].set_index(list(FOLD_KEYS))
    rows = rows.sort_index()
    if not rows.index.equals(diffs.index):
        raise RuntimeError(
            f"{contrast}: the primary per-fold table does not hold the folds of "
            f"repetitions {list(reps)}."
        )
    worst = 0.0
    for column in ("c_a", "c_b", "d"):
        gap = float(
            np.max(
                np.abs(
                    rows[column].to_numpy(dtype=np.float64)
                    - diffs[column].to_numpy(dtype=np.float64)
                )
            )
        )
        worst = max(worst, gap)
        if gap > tol:
            raise RuntimeError(
                f"{contrast}: per-fold {column} of the main store differ from the "
                f"primary contrasts by {gap:.2e}."
            )
    return [
        f"    per-fold c_a, c_b, d of repetitions {reps_label(reps)} equal the "
        f"primary contrasts' ({len(rows)} folds; max |diff| {worst:.1e}): MATCH"
    ]


def width_factor(
    j_small: int, j_large: int, n_train: float, n_test: float, level: float = 0.90
) -> float:
    """How much wider the corrected-t interval is with ``j_small`` folds than
    with ``j_large`` at the same per-fold spread: the ratio of
    t_{J-1} · sqrt(1/J + n_test/n_train)."""
    q = 0.5 + level / 2.0
    r = n_test / n_train

    def half(j: int) -> float:
        return float(stats.t.ppf(q, j - 1) * np.sqrt(1.0 / j + r))

    return half(j_small) / half(j_large)


# -----------------------------------------------------------------------------
# Thesis table (Spanish, decimal comma) and readable outputs.
# -----------------------------------------------------------------------------


def _num(x: float, nd: int = 3) -> str:
    """``0{,}743`` in math mode, with a real minus sign."""
    text = f"{x:.{nd}f}".replace(".", "{,}")
    return f"${text}$"


def _interval(low: float, high: float) -> str:
    return f"[{_num(low)}; {_num(high)}]"


def _analysis_es(row: Mapping[str, Any]) -> str:
    if row["analysis"] == "primary":
        return f"{int(row['n_folds'])} particiones"
    if bool(row["remove_pc1"]):
        return "Repetición 1, sin PC1"
    return "Repetición 1"


def sensitivities_tex(
    rows: Sequence[Mapping[str, Any]],
    margins: Sequence[float],
    tests: Mapping[str, str],
) -> str:
    """The thesis table: per arm, the primary result and repetition 1 with and
    without the train-fold PC1. Each arm shows its preregistered test:
    ``pae_cox`` the H1 rules, ``pc1_cox`` the randomization test (its
    corrected t is shown only for the 25 folds of the primary contrasts). The permuted
    C_w is the mean over the masks of the test the row shows: the corrected
    t's controls, or the randomization test's R controls in a row that shows
    only that test."""
    m1, m2 = margin_suffix(margins[0]), margin_suffix(margins[1])
    lines = [
        "% Generado por scripts/08d_sensitivities.py a partir de",
        "% reports/tables/sensitivities_preregistered.csv. No editar a mano.",
        r"\begin{tabular}{l r r r c >{\raggedright\arraybackslash}p{1.7cm} "
        r">{\raggedright\arraybackslash}p{1.7cm} r}",
        r"\hline",
        r"Análisis & $C_w$ exp. & $C_w$ perm. & $\bar d$ & IC 90\,\% & "
        rf"Lectura, $m = {_num(margins[0], 2)[1:-1]}$ & "
        rf"Lectura, $m = {_num(margins[1], 2)[1:-1]}$ & $p$ aleat. ($R$) \\",
        r"\hline",
    ]
    for arm in dict.fromkeys(str(r["arm"]) for r in rows):
        arm_rows = [r for r in rows if r["arm"] == arm]
        role = ROLE_ES.get(str(arm_rows[0]["role"]), str(arm_rows[0]["role"]))
        lines.append(
            rf"\multicolumn{{8}}{{l}}{{\emph{{{ARM_ES.get(arm, arm)} ({role})}}}} \\"
        )
        for row in arm_rows:
            show_t = tests[arm] == "h1" or row["analysis"] == "primary"
            if show_t:
                cells = (
                    f"{_num(float(row['d_bar']))} & "
                    f"{_interval(float(row['ci90_low']), float(row['ci90_high']))} & "
                    f"{READING_ES[str(row[f'h1_reading{m1}'])]} & "
                    f"{READING_ES[str(row[f'h1_reading{m2}'])]}"
                )
                permuted = float(row["c_w_b"])
            else:
                cells = "--- & --- & --- & ---"
                permuted = float(row["rand_controls_mean"])
            lines.append(
                f"{_analysis_es(row)} & {_num(float(row['c_w_a']))} & "
                f"{_num(permuted)} & {cells} & "
                f"{_num(float(row['rand_p']))} ({int(row['rand_n_controls'])}) \\\\"
            )
        lines.append(r"\hline")
    lines += [r"\end{tabular}", ""]
    return "\n".join(lines)


def _f(x: Any, nd: int = 4) -> str:
    return f"{float(x):+.{nd}f}"


def interpretation_notes(
    rows: Mapping[tuple[str, str], Mapping[str, Any]],
    items: Sequence[Mapping[str, Any]],
    variant: str,
    margins: Sequence[float],
    width: float,
    n_folds: int,
) -> list[str]:
    """What the sensitivity can and cannot say (preregistered reading rules)."""
    m1, m2 = margins[0], margins[1]
    s1, s2 = margin_suffix(m1), margin_suffix(m2)
    notes = []
    decides = [i for i in items if i["role"] == "decides"]
    if decides:
        name = str(decides[0]["name"])
        primary = rows[(name, "primary")]
        reading = str(primary[f"h1_reading{s1}"])
        if reading in BENEFIT:
            notes.append(
                f"Delta_bio > 0 in the primary contrasts ({name}: {reading} at "
                f"m = {m1}): the preregistered rules read a Delta_bio that vanishes "
                "with Delta_bio-perp as pointing to the dominant axis; compare the "
                "rows with the PC1 removed."
            )
        else:
            notes.append(
                f"Delta_bio was not > 0 in the primary analysis ({name}: {reading} "
                f"at m = {m1}), so the preregistered reading of a Delta_bio > 0 that "
                "vanishes with Delta_bio-perp (it points to the dominant axis) does "
                "not apply: this "
                "sensitivity checks whether the H1 reading survives removing the "
                "train-fold PC1."
            )
    notes.append(
        f"J = {n_folds} folds: at the same per-fold spread the corrected-t 90% "
        f"interval is {width:.2f} times as wide as with all 25 folds, "
        "so an inconclusive reading here is expected and says nothing either way."
    )
    for item in items:
        name = str(item["name"])
        main, var = rows[(name, "main")], rows[(name, variant)]
        if item["test"] == "h1":
            notes.append(
                f"{name}, repetition 1: reading {main[f'h1_reading{s1}']} "
                f"(m = {m1}) and {main[f'h1_reading{s2}']} (m = {m2}) in the main "
                f"analysis; {var[f'h1_reading{s1}']} and {var[f'h1_reading{s2}']} "
                f"with the PC1 removed; d-bar {_f(main['d_bar'])} -> "
                f"{_f(var['d_bar'])}."
            )
        notes.append(
            f"{name}, randomization over repetition 1 (R = "
            f"{int(var['rand_n_controls'])}"
            + (", comparison only" if item["test"] == "h1" else "")
            + f"): p = {float(main['rand_p']):.4f} in the main analysis, "
            f"{float(var['rand_p']):.4f} with the PC1 removed."
        )
    return notes


def markdown_report(
    table: pd.DataFrame,
    notes: Sequence[str],
    margins: Sequence[float],
    variant: str,
) -> str:
    """``sensitivities_preregistered.md``: the same numbers, readable."""
    m1, m2 = margin_suffix(margins[0]), margin_suffix(margins[1])
    lines = [
        "# Preregistered sensitivity: Delta_bio-perp",
        "",
        "Generated by `scripts/08d_sensitivities.py` from the prediction stores. "
        "ADR-0025 item 7.3: repetition 1 with the train-fold PC1 "
        f"removed (stores `<arm>__{variant}`), next to repetition 1 of the main "
        "analysis and to the primary result over the 25 folds; no Holm. "
        f"Corrected resampled t over the per-fold differences; margins {margins[0]} "
        f"(decides) and {margins[1]}.",
        "",
        "| Contrast | Analysis | Folds | C_w expert | C_w permuted (mean) | d-bar "
        "| 90% CI | 95% CI | rho | Reading | Bootstrap 95% CI | Randomization |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in table.iterrows():
        reading = (
            f"m={margins[0]}: {r[f'h1_reading{m1}']}; m={margins[1]}: "
            f"{r[f'h1_reading{m2}']}"
        )
        boot = (
            f"[{_f(r['boot_ci95_low'])}, {_f(r['boot_ci95_high'])}]"
            if pd.notna(r["boot_ci95_low"])
            else "-"
        )
        lines.append(
            f"| {r['contrast']} | {r['analysis']} ({r['store']}) | "
            f"{int(r['n_folds'])} | {r['c_w_a']:.4f} | {r['c_w_b']:.4f} | "
            f"{_f(r['d_bar'])} | [{_f(r['ci90_low'])}, {_f(r['ci90_high'])}] | "
            f"[{_f(r['ci95_low'])}, {_f(r['ci95_high'])}] | {r['rho_folds']:.3f} | "
            f"{reading} | {boot} | R = {int(r['rand_n_controls'])} over repetitions "
            f"{r['rand_reps']}: {int(r['rand_n_at_or_above'])} at or above, "
            f"p = {r['rand_p']:.4f} |"
        )
    lines += ["", "## Detail", ""]
    for _, r in table.iterrows():
        lines += [
            f"**{r['contrast']}, {r['analysis']}** (store `{r['store']}`, "
            f"remove_pc1 {bool(r['remove_pc1'])}, repetitions {r['reps']}): "
            f"d-bar {_f(r['d_bar'])} (se {r['se']:.4f}, df {int(r['df'])}); "
            f"one-sided 95% upper bound {_f(r['upper_bound_95'])}; TOST p "
            f"{r[f'tost_p{m1}']:.4f} (m={margins[0]}), {r[f'tost_p{m2}']:.4f} "
            f"(m={margins[1]}); superiority p {r['superiority_p']:.4f} (superior: "
            f"{bool(r['superior'])}); randomization: expert "
            f"{r['rand_stat_expert']:.4f}, {int(r['rand_n_controls'])} controls mean "
            f"{r['rand_controls_mean']:.4f} (2.5-97.5%: {r['rand_controls_q025']:.4f}-"
            f"{r['rand_controls_q975']:.4f}).",
            "",
        ]
    lines += ["## Interpretation", ""]
    lines += [f"- {note}" for note in notes]
    return "\n".join(lines) + "\n"


# -----------------------------------------------------------------------------
# The run.
# -----------------------------------------------------------------------------


def run_sensitivities(
    cfg: DictConfig, *, base_yaml: Path | None = None
) -> dict[str, Any]:
    """Compute and write Δ_bio⊥.

    Args:
        cfg: The composed config (``configs/experiment/sensitivities.yaml``).
        base_yaml: Versioned config holding Gate G0 (tests only).

    Returns:
        ``{"table": DataFrame, "folds": DataFrame, "notes": list}``.

    Raises:
        G0NotPassedError: If Gate G0 is closed (nothing is read or written).
        RuntimeError: If a check fails (nothing is written).
    """
    gate = g0_gate(cfg, base_yaml=base_yaml)
    if not gate.open:
        raise G0NotPassedError(
            "The sensitivities read proteomic outcome results: Gate G0 must be "
            "open (ADR-0017, ADR-0028)."
        )
    block = cfg.sensitivities
    reps = sorted(int(r) for r in block.reps)
    margins = [float(m) for m in block.margins]
    alpha = float(block.alpha)
    n_perm = int(block.n_permutations)
    expert = str(block.expert)
    variant = str(block.variant)
    seed = int(cfg.seed)
    n_boot = int(block.n_boot)
    tol = float(block.check_tol)
    store = store_from_config(cfg)
    outputs = block.outputs
    items: list[dict[str, Any]] = [dict(i) for i in _plain(block.contrasts)]
    for item in items:
        item["test"] = "h1" if item["role"] == "decides" else "randomization"
    arms = [str(i["arm"]) for i in items]
    if len(set(arms)) != len(arms) or not arms:
        raise ValueError("Each arm needs exactly one contrast.")
    allowed = {
        str(k): [str(x) for x in (v or [])]
        for k, v in (_plain(block.allowed_config_differences) or {}).items()
    }
    names = {arm: {"main": arm, variant: variant_store(arm, variant)} for arm in arms}
    analyses = ("main", variant)

    primary_path = Path(str(block.primary_table))
    primary_folds_path = Path(str(block.primary_folds))
    primary = pd.read_csv(primary_path).set_index("contrast")
    primary_folds = pd.read_csv(primary_folds_path)
    data = load_cohort_data(cfg, with_proteomics=False, base_yaml=base_yaml)
    labels = data.labels

    # Store checks.
    metas = {
        (arm, analysis): read_meta(store, names[arm][analysis])
        for arm in arms
        for analysis in analyses
    }
    identity_lines = check_identities(metas, arms, variant, allowed)
    verify_lines = []
    tables: dict[tuple[str, str], pd.DataFrame] = {}
    predictions: dict[tuple[str, str], pd.DataFrame] = {}
    for arm in arms:
        for analysis in analyses:
            name = names[arm][analysis]
            verified = verify_store(store, name, labels)
            table = read_fold_table(store, name)
            held = sorted(int(r) for r in table["rep"].unique())
            if analysis == variant and held != reps:
                raise RuntimeError(
                    f"Store {name!r} holds repetitions {held}, not {reps}."
                )
            if not set(reps) <= set(held):
                raise RuntimeError(f"Store {name!r} lacks repetitions of {reps}.")
            tables[(arm, analysis)] = table[table["rep"].isin(reps)].reset_index(
                drop=True
            )
            pred = read_predictions(store, name)
            predictions[(arm, analysis)] = pred[
                (pred["seed"] == -1) & pred["rep"].isin(reps)
            ][["rep", "outer_fold", "RID", "mask_id", "seed", "risk"]].reset_index(
                drop=True
            )
            verify_lines.append(
                f"  {name:<16} repetitions {held}; masks "
                f"{int(verified['mask_id'].nunique()):>4}; fold table = predictions "
                "(C_w per mask and repetition): OK"
            )
    fold_lines = []
    for item in items:
        arm = str(item["arm"])
        n_rand = int(item["randomization_permutations"])
        expected = {expert, *permuted_ids(max(n_perm, n_rand))}
        held_masks = set(tables[(arm, variant)]["mask_id"])
        if held_masks != expected:
            raise RuntimeError(
                f"Store {names[arm][variant]!r} holds {len(held_masks)} masks, not "
                f"the expert mask and perm_s0001..perm_s{max(n_perm, n_rand):04d}."
            )
        missing = expected - set(tables[(arm, "main")]["mask_id"])
        if missing:
            raise RuntimeError(
                f"Store {arm!r} lacks {len(missing)} masks of the contrast."
            )
        lines = check_folds(tables[(arm, "main")], tables[(arm, variant)], expert)
        fold_lines.append(
            f"  {arm:<8} main vs {variant}: {lines[0]}; {variant} masks: expert + "
            f"{max(n_perm, n_rand)} permuted, nothing else"
        )

    # The contrasts.
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    fold_frames = []
    check_lines: list[str] = []
    controls = permuted_ids(n_perm)
    for item in items:
        name, arm = str(item["name"]), str(item["arm"])
        n_rand = int(item["randomization_permutations"])
        if name not in primary.index:
            raise RuntimeError(f"The primary contrasts' table has no row {name!r}.")
        first = primary.loc[name].to_dict()
        first_reps = sorted(
            int(r)
            for r in primary_folds.loc[
                primary_folds["contrast"] == name, "rep"
            ].unique()
        )
        rows[(name, "primary")] = {
            **first,
            "contrast": name,
            "role": item["role"],
            "arm": arm,
            "analysis": "primary",
            "store": arm,
            "remove_pc1": False,
            "reps": reps_label(first_reps),
        }
        for analysis in analyses:
            table = tables[(arm, analysis)]
            diffs = fold_differences(table, expert, table, controls)
            row: dict[str, Any] = {
                "contrast": name,
                "role": item["role"],
                "arm": arm,
                "analysis": analysis,
                "store": names[arm][analysis],
                "remove_pc1": analysis == variant,
                "reps": reps_label(reps),
                "n_masks_b": len(controls),
                "c_w_a": cw_all(table, expert),
                "c_w_b": float(np.mean([cw_all(table, m) for m in controls])),
            }
            row.update(contrast_statistics(diffs, "h1", margins=margins, alpha=alpha))
            row.update(
                bootstrap_contrast(
                    predictions[(arm, analysis)],
                    expert,
                    predictions[(arm, analysis)],
                    controls,
                    labels,
                    seed=seed,
                    n_boot=n_boot,
                )
            )
            row.update(
                randomization_test(table, expert, permuted_ids(n_rand), reps).summary()
            )
            rows[(name, analysis)] = row
            frame = diffs.reset_index()[[*FOLD_KEYS, "c_a", "c_b", "d"]]
            frame.insert(0, "analysis", analysis)
            frame.insert(0, "contrast", name)
            fold_frames.append(frame)
            if analysis == "main":
                check_lines.append(
                    f"  {name} (main analysis, against the primary contrasts):"
                )
                check_lines += compare_primary_folds(
                    primary_folds, name, diffs, reps, tol
                )
        if bool(item["check_primary_randomization"]):
            ran = parse_reps(first.get("rand_reps"))
            if ran != reps or int(first["rand_n_controls"]) != n_rand:
                raise RuntimeError(
                    f"{name}: the primary randomization test (repetitions {ran}, R = "
                    f"{first['rand_n_controls']}) is not this one."
                )
            check_lines.append(
                f"  {name}: randomization of the main analysis, against the primary "
                "contrasts':"
            )
            check_lines += _compare(
                f"{name} randomization against the primary contrasts",
                first,
                rows[(name, "main")],
                {k: k for k in RANDOMIZATION_KEYS},
                tol,
            )
        stored_h1 = item.get("stored_h1")
        if stored_h1 is not None:
            path = Path(str(stored_h1))
            if not path.exists():
                raise RuntimeError(
                    f"{name}: the variant's stored {path.name} is absent."
                )
            stored = pd.read_csv(path)
            if len(stored) != 1:
                raise RuntimeError(f"{path.name} must hold one row.")
            check_lines.append(f"  {name} ({variant}): against {path.name}:")
            check_lines += _compare(
                f"{name} {variant} against {path.name}",
                stored.iloc[0].to_dict(),
                rows[(name, variant)],
                STORED_H1_PAIRS,
                tol,
            )

    # Tables.
    per_margin = [
        f"{key}{margin_suffix(m)}"
        for m in margins
        for key in ("tost_p", "equivalent", "h1_reading")
    ]
    columns = [*LEAD_COLUMNS, *per_margin, *TAIL_COLUMNS]
    order = [(str(i["name"]), a) for i in items for a in ("primary", *analyses)]
    table = pd.DataFrame([rows[k] for k in order]).reindex(columns=columns)
    folds = pd.concat(fold_frames, ignore_index=True)
    var_rows = [rows[(str(i["name"]), variant)] for i in items]
    j_small = int(var_rows[0]["n_folds"])
    j_large = int(rows[(str(items[0]["name"]), "primary")]["n_folds"])
    width = width_factor(
        j_small,
        j_large,
        float(var_rows[0]["n_train_mean"]),
        float(var_rows[0]["n_test_mean"]),
    )
    notes = interpretation_notes(rows, items, variant, margins, width, j_small)
    tests = {str(i["arm"]): str(i["test"]) for i in items}

    out_table = Path(str(outputs.table))
    _write_text(out_table, table.to_csv(index=False, lineterminator="\n"))
    _write_text(
        Path(str(outputs.folds)), folds.to_csv(index=False, lineterminator="\n")
    )
    records = [dict(r) for _, r in table.iterrows()]
    _write_text(Path(str(outputs.tex)), sensitivities_tex(records, margins, tests))
    _write_text(
        Path(str(outputs.markdown)), markdown_report(table, notes, margins, variant)
    )
    inputs = [primary_path, primary_folds_path]
    for arm in arms:
        for analysis in analyses:
            inputs += [
                Path(store.fold_table_path(names[arm][analysis])),
                Path(store.predictions_path(names[arm][analysis])),
            ]
    inputs += [Path(str(i["stored_h1"])) for i in items if i.get("stored_h1")]
    log = [
        "Preregistered sensitivity Delta_bio-perp",
        f"Date       : {datetime.now(UTC).isoformat(timespec='seconds')}",
        f"Git HEAD   : {_git_sha()}",
        f"Gate G0    : {gate.reason}",
        f"Variant    : {variant} (stores {', '.join(names[a][variant] for a in arms)})",
        f"Repetitions: {reps}; margins {margins}; alpha {alpha}; controls "
        f"perm_s0001..perm_s{n_perm:04d}; bootstrap {n_boot} (seed {seed}); no Holm",
        "",
        "Store identities:",
        *identity_lines,
        "",
        "Store checks:",
        *verify_lines,
        *fold_lines,
        "",
        "Cross-checks:",
        *check_lines,
        "",
        "Input files (sha256):",
        *(f"  {p.name:<40} {_sha256(p)}" for p in inputs),
        "",
        "Results:",
    ]
    for _, r in table.iterrows():
        log.append(
            f"  {r['contrast']:<11} {r['analysis']:<8} folds {int(r['n_folds']):>2}  "
            f"C_w expert {r['c_w_a']:.4f} vs {r['c_w_b']:.4f}  d-bar {_f(r['d_bar'])}  "
            f"90% [{_f(r['ci90_low'])}, {_f(r['ci90_high'])}]  "
            f"rand p {r['rand_p']:.4f} (R = {int(r['rand_n_controls'])}, repetitions "
            f"{r['rand_reps']})"
        )
    log += ["", "Notes:", *(f"  - {n}" for n in notes)]
    _write_text(Path(str(outputs.log)), "\n".join(log) + "\n")
    logger.info("Preregistered sensitivity written to %s", out_table)
    return {"table": table, "folds": folds, "notes": notes}


@hydra.main(
    config_path="../configs", config_name="experiment/sensitivities", version_base=None
)
def main(cfg: DictConfig) -> None:
    set_all_seeds(int(cfg.seed))
    run_sensitivities(cfg)


if __name__ == "__main__":
    main()
