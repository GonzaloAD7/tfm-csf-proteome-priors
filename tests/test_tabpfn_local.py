"""Tests for the local, offline TabPFN helpers (ADR-0023).

The tests that run TabPFN need the pinned weight files of
``configs/model/tabpfn.yaml`` in ``TABPFN_MODEL_CACHE_DIR`` and are skipped
without them. All data are synthetic.
"""

from __future__ import annotations

import os
import socket
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

from tfm.data.masks import sha256_file
from tfm.models.tabpfn_local import (
    TIME_COLUMN,
    ModelSpec,
    NetworkBlockedError,
    block_network,
    build_classifier,
    clip_fraction,
    column_modality,
    configure_tabpfn,
    machine_summary,
    make_synthetic_interval_table,
    member_column_coverage,
    process_committed_bytes,
    resolve_device,
    resolve_precision,
    verify_weights,
)
from tfm.utils.io import project_root

_MODEL_CFG = OmegaConf.load(project_root() / "configs" / "model" / "tabpfn.yaml")
_SPECS = {
    key: ModelSpec(
        key=str(key), version=str(s.version), file=str(s.file), sha256=str(s.sha256)
    )
    for key, s in _MODEL_CFG.models.items()
}


def _weights_dir() -> Path | None:
    """The weight folder if every pinned classifier file is in it."""
    value = os.environ.get("TABPFN_MODEL_CACHE_DIR")
    if not value:
        return None
    folder = Path(value)
    if all((folder / spec.file).is_file() for spec in _SPECS.values()):
        return folder
    return None


_WEIGHTS = _weights_dir()
needs_weights = pytest.mark.skipif(
    _WEIGHTS is None,
    reason="pinned TabPFN weights not found in TABPFN_MODEL_CACHE_DIR",
)


# -----------------------------------------------------------------------------
# Helpers that need no weights.
# -----------------------------------------------------------------------------


def test_block_network_refuses_and_restores() -> None:
    """Non-loopback connections and lookups fail inside the guard only."""
    original = socket.create_connection
    with block_network() as guard:
        with pytest.raises(NetworkBlockedError):
            socket.create_connection(("example.org", 443), timeout=1)
        with pytest.raises(NetworkBlockedError):
            socket.getaddrinfo("example.org", 443)
    assert guard.attempts == ["example.org", "example.org"]
    assert socket.create_connection is original


def test_block_network_allows_loopback() -> None:
    """A loopback server stays reachable inside the guard."""
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    port = server.getsockname()[1]
    try:
        with block_network() as guard:
            client = socket.create_connection(("127.0.0.1", port), timeout=2)
            client.close()
        assert guard.attempts == []
    finally:
        server.close()


def test_synthetic_table_censoring_rule() -> None:
    """Rows exist only for t_k < C_i; time first; test rows at every t_k."""
    table = make_synthetic_interval_table(
        n_features=12,
        n_train_patients=200,
        n_test_patients=10,
        boundaries=[1.0, 2.0, 3.0, 4.0],
        censor_low_years=1.5,
        censor_high_years=5.0,
        seed=3,
    )
    assert table.columns[0] == TIME_COLUMN
    assert table.x_train.shape[1] == 13
    assert table.x_test.shape == (40, 13)
    # C ~ U(1.5, 5): every patient keeps t = 1, so 200 rows at the first one,
    # and fewer rows at each later boundary.
    counts = [int(np.sum(table.x_train[:, 0] == t)) for t in (1.0, 2.0, 3.0, 4.0)]
    assert counts[0] == 200
    assert counts == sorted(counts, reverse=True) and counts[-1] < counts[1]
    np.testing.assert_array_equal(table.x_test[:4, 0], [1.0, 2.0, 3.0, 4.0])
    assert set(np.unique(table.y_train)) <= {0, 1}


def test_synthetic_table_labels_monotone_in_time() -> None:
    """For one patient, once converted by t_k, converted at every later t_l."""
    table = make_synthetic_interval_table(
        n_features=5,
        n_train_patients=50,
        n_test_patients=1,
        boundaries=[1.0, 2.0, 3.0, 4.0],
        censor_low_years=10.0,
        censor_high_years=11.0,
        seed=0,
    )
    labels = table.y_train.reshape(50, 4)
    assert np.all(np.diff(labels, axis=1) >= 0)


def test_clip_fraction_known_case() -> None:
    """Only predictions below an earlier boundary's prediction are clipped."""
    proba = np.array([0.1, 0.3, 0.2, 0.5, 0.2, 0.2, 0.4, 0.6])
    assert clip_fraction(proba, 4) == pytest.approx(1 / 8)


def test_verify_weights_detects_mismatch(tmp_path: Path) -> None:
    """A wrong digest or a missing file is an error."""
    path = tmp_path / "w.ckpt"
    path.write_bytes(b"weights")
    wrong = "0" * 64
    real = sha256_file(path)
    assert verify_weights(tmp_path, [ModelSpec("m", "V2_5", "w.ckpt", real)]) == {
        "w.ckpt": real
    }
    with pytest.raises(ValueError, match="sha256"):
        verify_weights(tmp_path, [ModelSpec("m", "V2_5", "w.ckpt", wrong)])
    with pytest.raises(FileNotFoundError):
        verify_weights(tmp_path, [ModelSpec("m", "V2_5", "missing.ckpt", real)])


def test_resolve_device_rejects_unknown_and_missing() -> None:
    """Unknown devices, and devices this machine lacks, are refused."""
    assert resolve_device("cpu") == "cpu"
    with pytest.raises(ValueError, match="Unknown device"):
        resolve_device("tpu")
    if not torch.backends.mps.is_available():
        with pytest.raises(ValueError, match="not available"):
            resolve_device("mps")
    if not torch.cuda.is_available():
        with pytest.raises(ValueError, match="not available"):
            resolve_device("cuda")


def test_resolve_precision() -> None:
    """Config names map to what tabpfn's inference_precision accepts."""
    assert resolve_precision("auto") == "auto"
    assert resolve_precision("autocast") == "autocast"
    assert resolve_precision("float32") is torch.float32
    assert resolve_precision("float64") is torch.float64
    with pytest.raises(ValueError):
        resolve_precision("half")


def test_machine_summary_and_memory_reader() -> None:
    """The machine card has its keys; this process has memory, a dead pid none."""
    summary = machine_summary()
    for key in ("os", "cpu", "ram_gb", "torch", "cuda_available", "mps_available"):
        assert summary[key]
    assert float(summary["ram_gb"]) > 0
    assert process_committed_bytes(os.getpid()) > 0
    assert process_committed_bytes(2**22 + 7) == 0


# -----------------------------------------------------------------------------
# TabPFN with the pinned weights (skipped without them).
# -----------------------------------------------------------------------------


def _small_table(n_features: int) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    table = make_synthetic_interval_table(
        n_features=n_features,
        n_train_patients=40,
        n_test_patients=6,
        boundaries=[1.2, 2.0, 2.8, 4.0],
        censor_low_years=2.0,
        censor_high_years=8.0,
        seed=1,
    )
    return (
        pd.DataFrame(table.x_train, columns=table.columns),
        table.y_train,
        pd.DataFrame(table.x_test, columns=table.columns),
    )


_DEVICES = [
    "cpu",
    pytest.param(
        "mps",
        marks=pytest.mark.skipif(
            not torch.backends.mps.is_available(), reason="MPS not available"
        ),
    ),
]


@needs_weights
@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("key", sorted(_SPECS))
def test_tabpfn_runs_offline(key: str, device: str) -> None:
    """Each pinned classifier fits and predicts with the network blocked.

    The weight file must match its pinned sha256, the run must make no
    connection attempt, and two fits with the same seed must give identical
    probabilities. The ``mps`` case runs only on Apple silicon,
    with the pinned ``inference_precision``; torch's deterministic mode only
    warns there, and the identical-probabilities check is the real test.
    """
    assert _WEIGHTS is not None
    if device != "cpu":
        torch.use_deterministic_algorithms(True, warn_only=True)
    spec = _SPECS[key]
    pinned = _MODEL_CFG.models[key]
    verify_weights(_WEIGHTS, [spec])
    configure_tabpfn(
        _WEIGHTS,
        allow_cpu_large_dataset=True,
        max_batched_estimator_rows=int(_MODEL_CFG.max_batched_estimator_rows),
    )
    x_train, y_train, x_test = _small_table(30)

    probas = []
    with block_network() as guard:
        for _ in range(2):
            clf = build_classifier(
                spec,
                _WEIGHTS,
                seed=42,
                n_estimators=int(pinned.n_estimators),
                feature_subsampling=str(pinned.feature_subsampling),
                ignore_pretraining_limits=bool(pinned.ignore_pretraining_limits),
                device=device,
                inference_precision=str(_MODEL_CFG.inference_precision),
            )
            clf.fit(x_train, y_train)
            probas.append(clf.predict_proba(x_test)[:, 1])
    assert guard.attempts == []
    assert Path(str(clf.model_path)).name == spec.file
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert np.all((probas[0] >= 0) & (probas[0] <= 1))
    np.testing.assert_array_equal(probas[0], probas[1])
    assert column_modality(clf, 0) == str(_MODEL_CFG.time_column.required_modality)


@needs_weights
@pytest.mark.parametrize("key", sorted(_SPECS))
def test_time_first_keeps_time_in_every_member(key: str) -> None:
    """With the pinned subsampling every member sees t_k on a wide table.

    The table is wider than one member's budget, so the members split the
    columns; ``fit`` alone draws the subsets (no forward pass).
    """
    assert _WEIGHTS is not None
    spec = _SPECS[key]
    pinned = _MODEL_CFG.models[key]
    configure_tabpfn(_WEIGHTS, allow_cpu_large_dataset=True)
    n_features = 1200 if spec.version == "V3_5" else 700
    x_train, y_train, _ = _small_table(n_features)
    with block_network() as guard:
        clf = build_classifier(
            spec,
            _WEIGHTS,
            seed=42,
            n_estimators=int(pinned.n_estimators),
            feature_subsampling=str(pinned.feature_subsampling),
            ignore_pretraining_limits=bool(pinned.ignore_pretraining_limits),
        )
        clf.fit(x_train, y_train)
    sizes, sees_time, coverage = member_column_coverage(clf, n_features + 1)
    assert guard.attempts == []
    assert max(sizes) < n_features + 1
    assert sees_time == int(pinned.n_estimators)
    assert coverage == pytest.approx(1.0)
