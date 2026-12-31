"""Moment solver for the TSFM benchmark.

Provides ``embed_batch``: pooled patch embeddings for the default adaptation
strategies (classification linear probe, forecasting ridge fallback).

MOMENT-1's forecasting head is randomly initialized and must be trained, so
the solver has no zero-shot forecasting head.

Model loading is done in ``set_objective`` (untimed).

References:
    https://huggingface.co/AutonLab/MOMENT-1-large
"""

import numpy as np
import torch
from momentfm import MOMENTPipeline

from benchmark_utils.adapters import POOLERS
from benchmark_utils.base_solver import BaseTSFMSolver, LinearProbeHead, TaskType


class Solver(LinearProbeHead, BaseTSFMSolver):
    """Moment foundation model solver.

    Supports classification (linear probe) and forecasting (ridge fallback).
    """

    name = "Moment"

    requirements = [
        "pip::momentfm @ git+https://github.com/moment-timeseries-foundation-model/moment.git",
    ]

    sampling_strategy = "run_once"

    parameters = {
        "checkpoint": ["AutonLab/MOMENT-1-large"],
        "pooler": ["mean"],
    }

    test_config = {
        "checkpoint": "AutonLab/MOMENT-1-small",
    }

    @property
    def supported_tasks(self) -> set[TaskType]:
        return {"forecasting", "classification"}

    @property
    def model_id(self):
        return self.checkpoint

    def load_model(self, device, dtype):
        pipeline = MOMENTPipeline.from_pretrained(
            self.checkpoint,
            torch_dtype=torch.float32,
        )
        return pipeline.to(device)

    def embed_batch(self, inputs):
        pooler = POOLERS[self.pooler]()
        device = next(self.model.parameters()).device
        results = []
        for inp in inputs:
            # inp: (T, C) — Moment expects (1, C, T)
            x_enc = inp.float().T.unsqueeze(0).to(device)  # (1, C, T)

            with torch.no_grad():
                outputs = self.model.embed(x_enc=x_enc, reduction="none")
                emb = outputs.embeddings  # (1, C, n_patches, D)

            if isinstance(emb, torch.Tensor):
                emb = emb.cpu().numpy()

            # (1, C, n_patches, D) → (1, n_patches, C, D) to match pooler convention
            emb_4d = emb.transpose(0, 2, 1, 3)
            pooled = pooler.pool(emb_4d)  # (1, C, D)
            results.append(torch.from_numpy(pooled[0].reshape(-1).astype(np.float32)))
        return results
