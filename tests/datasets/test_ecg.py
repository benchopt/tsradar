"""Tests for the ECG dataset (TSB-UAD)."""

import inspect
from pathlib import Path

import numpy as np
from benchopt.benchmark import Benchmark

BENCHMARK_DIR = Path(__file__).parents[2]
(Dataset,) = Benchmark(BENCHMARK_DIR).check_dataset_patterns(["ECG"], class_only=True)
ecg = inspect.getmodule(Dataset)


def write_record(path, name, n):
    values = np.arange(n, dtype=np.float32)
    np.savetxt(path / f"{name}.out", np.c_[values, values % 2], delimiter=",")
    return np.c_[values, values % 2]


def test_concatenated_record_is_not_loaded_twice(tmp_path, monkeypatch):
    path = tmp_path / "ECG"
    path.mkdir()
    # Different lengths, so that the loaded series tell which file they are.
    parts = [write_record(path, f"MBA_ECG14046_data_{i}", 20 + i) for i in range(2)]
    np.savetxt(path / "MBA_ECG14046_data.out", np.concatenate(parts), delimiter=",")
    write_record(path, "MBA_ECG801_data", 30)
    monkeypatch.setattr(ecg, "fetch_tsb_uad", lambda name: path)

    data = Dataset.get_instance(record_ids="all", number=-1).get_data()

    # The 3 records, without the concatenation of the parts.
    total = sorted(len(x) + len(y) for x, y in zip(data["X_train"], data["X_test"]))
    assert total == [20, 21, 30]
