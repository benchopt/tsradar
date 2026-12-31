"""Tests for the TSB-UAD loader in ``benchmark_utils.download_pooch``."""

import numpy as np

from benchmark_utils.download_pooch import load_data_tsb_uad


def test_tsb_uad_series_are_2d(tmp_path):
    # The data contract asks for (T, C) series, even when univariate, and
    # (T,) point-level labels.
    path = tmp_path / "YAHOO"
    path.mkdir()
    values = np.arange(20, dtype=np.float32)
    labels = (values > 15).astype(int)
    np.savetxt(path / "Yahoo_A1real_1_data.out", np.c_[values, labels], delimiter=",")

    X_train, X_test, y_test = load_data_tsb_uad(
        path, records_ids="all", train_ratio=0.25, number=None
    )

    assert [x.shape for x in X_train] == [(5, 1)]
    assert [x.shape for x in X_test] == [(15, 1)]
    assert [y.shape for y in y_test] == [(15,)]
    assert X_train[0].dtype == X_test[0].dtype == np.float32
    assert y_test[0].dtype == np.int32
    np.testing.assert_array_equal(X_test[0][:, 0], values[5:])
    np.testing.assert_array_equal(y_test[0], labels[5:])
