"""Wrapper around trained_models.joblib.

The file is a dict with four estimators, all trained on the same 6 predictors:
    RandomForest_regressor, XGBoost_regressor        -> dNBR x1000
    RandomForest_classifier                          -> class label (string)
    XGBoost_classifier = {"model": XGBClassifier, "class_mapping": {label: int}}  -> integer code
This module hides that asymmetry so callers get the same output shape for both families.
"""
import threading
import warnings

import joblib
import numpy as np
import pandas as pd

from fire_engine.config import p

MODEL_FAMILIES = ("RandomForest", "XGBoost")


def dnbr_to_class(dnbr, breaks, classes):
    """dNBR (x1000) -> class name using the thresholds in config (same rule that labelled the training data)."""
    idx = np.digitize(np.asarray(dnbr, dtype=float), breaks)
    return [classes[i] for i in np.atleast_1d(idx)]


class SeverityModels:
    """Lazy, thread-safe loader (the joblib file is ~80 MB, so it is read on first prediction only)."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.sc = cfg["severity"]
        self._m = None
        self._lock = threading.Lock()

    @property
    def predictors(self):
        return list(self.sc["predictors"])

    def _load(self):
        with self._lock:
            if self._m is None:
                path = p(self.cfg, self.sc["models"])
                if not path.exists():
                    raise FileNotFoundError(f"severity models not found at {path}")
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")   # pickle/security notice; versions are pinned in requirements
                    self._m = joblib.load(path)
        return self._m

    def _frame(self, rows):
        X = pd.DataFrame(rows)
        missing = [c for c in self.predictors if c not in X.columns]
        if missing:
            raise ValueError(f"missing predictor(s): {missing}; required: {self.predictors}")
        X = X[self.predictors].astype(float)
        if not np.isfinite(X.to_numpy()).all():
            raise ValueError("predictors must be finite numbers")
        return X

    def _classify(self, family, X):
        m = self._load()
        if family == "RandomForest":
            est = m["RandomForest_classifier"]
            labels = list(est.classes_)
            proba = est.predict_proba(X)
        else:
            est = m["XGBoost_classifier"]["model"]
            mapping = m["XGBoost_classifier"]["class_mapping"]          # label -> code
            inv = {code: label for label, code in mapping.items()}
            labels = [inv[c] for c in range(len(inv))]
            proba = est.predict_proba(X)
        best = proba.argmax(axis=1)
        return [labels[i] for i in best], [dict(zip(labels, map(lambda v: round(float(v), 4), row))) for row in proba]

    def predict(self, rows, families=MODEL_FAMILIES):
        """rows: list of dicts holding the 6 predictors. Returns one dict per row and model family."""
        X = self._frame(rows)
        m = self._load()
        out = [dict() for _ in range(len(X))]
        for fam in families:
            if fam not in MODEL_FAMILIES:
                raise ValueError(f"unknown model '{fam}', use one of {MODEL_FAMILIES}")
            dnbr = m[f"{fam}_regressor"].predict(X)
            cls, proba = self._classify(fam, X)
            implied = dnbr_to_class(dnbr, self.sc["dnbr_breaks"], self.sc["classes"])
            for i in range(len(X)):
                out[i][fam] = {"dnbr": round(float(dnbr[i]), 2), "severity_class": cls[i],
                               "class_from_dnbr": implied[i], "class_probabilities": proba[i]}
        return out
