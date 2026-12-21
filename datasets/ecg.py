"""ECG anomaly detection dataset from TSB-UAD.

Wraps the ECG recordings from the MIT-BIH / TSB-UAD benchmark.
Each recording is split into a training portion (first 10 %) and a test
portion.  Labels are point-level binary anomaly indicators.

Data contract output
--------------------
X_train : List[np.ndarray (T_i, C)]   training portions  (C == 1)
y_train : None                         unsupervised task
X_test  : List[np.ndarray (T_j, C)]   test portions
y_test  : List[np.ndarray (T_j,)]     point-level binary labels
task    : "anomaly_detection"
metrics : ["auc_roc", "auc_pr", "f1_pa"]
"""

from benchopt import BaseDataset

from benchmark_utils.download_pooch import fetch_tsb_uad, load_data_tsb_uad
from benchmark_utils.metrics import AD_METRICS

# MBA_ECG14046_data has the same values as MBA_ECG14046_data_0 to _46 joined
# end to end, and those are loaded too: with it, this recording counts twice.
DUPLICATED_RECORDS = ("MBA_ECG14046_data",)


class Dataset(BaseDataset):
    """ECG anomaly detection dataset (TSB-UAD).

    Parameters
    ----------
    record_ids : list of str or "all"
        Which ECG recordings to include.
    debug : bool
        If True, truncate each recording to 5000 timesteps for fast iteration.
    number : int
        Maximum number of recordings to load (-1 = all).
    train_ratio : float
        Fraction of each recording used as the training (normal) portion.
    """

    name = "ECG"
    # Read by the solvers' skip without loading the data.
    task = "anomaly_detection"

    requirements = ["pip::pooch", "pip::tqdm"]

    parameters = {
        "record_ids": [
            ["MBA_ECG14046_data_1", "MBA_ECG14046_data_2"],
        ],
        "debug": [False],
        "number": [-1],
        "train_ratio": [0.1],
    }

    def get_data(self):
        path = fetch_tsb_uad("ECG")

        X_train, X_test, y_test = load_data_tsb_uad(
            path=path,
            records_ids=self.record_ids,
            train_ratio=self.train_ratio,
            number=self.number,
            exclude=DUPLICATED_RECORDS,
        )

        if not X_test:
            raise ValueError("No valid ECG records found.")

        return dict(
            X_train=X_train,
            y_train=None,
            X_test=X_test,
            y_test=y_test,
            task=self.task,
            metrics=list(AD_METRICS.keys()),
        )
