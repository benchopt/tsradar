"""MONSTER, large time series classification datasets from Monash University.

Wraps a selection of the ``monster-monash`` Hugging Face datasets
(https://arxiv.org/abs/2502.15122). Each one comes with five predefined folds:
a fold lists the test samples, and the model trains on all the others. 
Here we are focusing only on the fold 0.


Data contract output
--------------------
X_train : List[np.ndarray (T, C)]   one array per training sample
y_train : np.ndarray (N,) int       class labels
X_test  : List[np.ndarray (T, C)]
y_test  : np.ndarray (M,) int
task    : "classification"
metrics : ["accuracy", "balanced_accuracy", "f1_weighted"]
n_classes : int
"""

import numpy as np
from benchopt import BaseDataset
from huggingface_hub import hf_hub_download

N_FOLDS = 5

N_CLASSES = {
    "UCIActivity": 6,  # human activity, 9 channels, T=128
    "WISDM": 6,  # human activity, 3 channels, T=100
    "AudioMNIST-DS": 10,  # audio, 1 channel, T=4000
    "Tiselac": 9,  # satellite, 10 channels, T=23
    "FordChallenge": 2,  # driver monitoring, 30 channels, T=40
}
UNIVARIATE = {"AudioMNIST-DS"}


def _download(dataset_name, filename):
    return hf_hub_download(
        f"monster-monash/{dataset_name}", filename, repo_type="dataset"
    )


class Dataset(BaseDataset):
    """MONSTER classification datasets, with their predefined folds.

    Parameters
    ----------
    dataset_name : str
        One of "UCIActivity", "WISDM", "AudioMNIST-DS", "Tiselac" and
        "FordChallenge".
    fold : int
        Predefined fold used as test set, from 0 to 4. The paper averages the
        five folds: run ``fold=[0,1,2,3,4]`` to compare with it. In fold 3 of
        WISDM, two of the six classes only appear in the test set.
    debug : bool
        If True, keep only 20 random samples of each split for fast testing.
    """

    name = "MONSTER"
    # Read by the solvers' skip without loading the data.
    task = "classification"

    requirements = ["pip::huggingface_hub"]

    parameters = {
        "dataset_name": list(N_CLASSES),
        "fold": [0],
        "debug": [False],
    }

    test_parameters = {
        "dataset_name": ["WISDM"],
        "debug": [True],
    }

    # ``prepare`` downloads every fold.
    prepare_cache_ignore = ("fold", "debug")

    @property
    def meta(self):
        """Attributes read by the solvers' skip without loading the data."""
        return {
            "n_classes": N_CLASSES[self.dataset_name],
            "multivariate": self.dataset_name not in UNIVARIATE,
        }

    def prepare(self):
        for suffix in ("X.npy", "y.npy"):
            _download(self.dataset_name, f"{self.dataset_name}_{suffix}")
        for fold in range(N_FOLDS):
            _download(self.dataset_name, f"test_indices_fold_{fold}.txt")

    def get_data(self):
        name = self.dataset_name
        # (N, C, T), memory-mapped so that debug reads a few samples only.
        X = np.load(_download(name, f"{name}_X.npy"), mmap_mode="r")
        y = np.load(_download(name, f"{name}_y.npy")).astype(np.int64)

        # The indices of some datasets are written as floats.
        test = np.loadtxt(_download(name, f"test_indices_fold_{self.fold}.txt"))
        test = np.sort(test.astype(np.int64))
        train = np.setdiff1d(np.arange(len(y)), test)

        if self.debug:
            rng = np.random.default_rng(0)
            train, test = (
                rng.choice(idx, size=20, replace=False) for idx in (train, test)
            )

        X_train, X_test = (
            list(np.asarray(X[idx], dtype=np.float32).transpose(0, 2, 1))
            for idx in (train, test)
        )

        return dict(
            X_train=X_train,
            y_train=y[train],
            X_test=X_test,
            y_test=y[test],
            task=self.task,
            metrics=["accuracy", "balanced_accuracy", "f1_weighted"],
            n_classes=N_CLASSES[name],
        )
