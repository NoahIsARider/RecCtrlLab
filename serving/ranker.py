"""LightGBM ranker with a versioned, hot-swappable artefact.

CPU only, deliberately. Model version bumps are what the exposure log records, so
any ranking can be reproduced from `model_ver` + `feat_ver` + `delta_ver`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from control.params import Params
from features.compute import MODEL_FEATURES


class Ranker:
    def __init__(self, params: Params, version: str = "lgb-0000") -> None:
        self.params = params
        self.version = version
        self._model: lgb.Booster | None = None

    def fit(self, samples: pd.DataFrame, n_rounds: int | None = None) -> "Ranker":
        if samples.empty or samples["label"].nunique() < 2:
            self._model = None
            return self
        X = samples[MODEL_FEATURES]
        y = samples["label"].astype(int).to_numpy()
        rounds = n_rounds or self.params.lgb_trees
        dtrain = lgb.Dataset(X, label=y, free_raw_data=False)
        lgb_params = {
            "objective": "binary",
            "metric": "auc",
            "learning_rate": self.params.lgb_lr,
            "num_leaves": self.params.lgb_leaves,
            "min_data_in_leaf": 40,
            "feature_fraction": 0.85,
            "bagging_fraction": 0.85,
            "bagging_freq": 1,
            "lambda_l2": 1.0,
            "verbosity": -1,
            "num_threads": 2,
            "seed": self.params.seed,
            "deterministic": True,
            "force_row_wise": True,
        }
        self._model = lgb.train(lgb_params, dtrain, num_boost_round=rounds)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self._model is None:
            # no model yet: rank by item CTR, which is a legal cold-start baseline
            if "i_ctr" in X.columns:
                return X["i_ctr"].to_numpy(dtype=np.float64)
            return np.zeros(len(X), dtype=np.float64)
        arr = X[MODEL_FEATURES].to_numpy(dtype=np.float32)
        return self._model.predict(arr, num_threads=2)

    @property
    def is_fitted(self) -> bool:
        return self._model is not None

    def bump(self, tag: str | None = None) -> str:
        n = int(self.version.split("-")[-1]) + 1
        suffix = tag or ""
        self.version = f"lgb-{n:04d}{suffix}"
        return self.version

    def digest(self) -> str:
        if self._model is None:
            return "unfit"
        return hashlib.sha1(self._model.model_to_string().encode()).hexdigest()[:10]

    def save(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.version}.txt"
        # Write through Python rather than Booster.save_model: the LightGBM C API
        # fails on non-ASCII paths, and this repo lives under one on Windows.
        if self._model is not None:
            path.write_text(self._model.model_to_string(), encoding="utf-8")
        (directory / "latest.json").write_text(
            json.dumps({"version": self.version, "features": MODEL_FEATURES, "digest": self.digest()}),
            encoding="utf-8",
        )
        return path

    @classmethod
    def load(cls, directory: Path, params: Params) -> "Ranker":
        meta = json.loads((directory / "latest.json").read_text(encoding="utf-8"))
        r = cls(params, version=meta["version"])
        model_path = directory / f"{meta['version']}.txt"
        if model_path.exists():
            r._model = lgb.Booster(model_str=model_path.read_text(encoding="utf-8"))
        return r
