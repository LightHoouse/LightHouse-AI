"""Local and shadow inference only."""
import hashlib
import json
from pathlib import Path

import numpy as np
import xgboost as xgb

from lab_ai.live import LiveRequest
from ml.features import RANK, SEGMENT, rank_rows, segment_rows
from ml.focus import scope


class Predictor:
    def __init__(self, directory: Path):
        meta = json.loads((directory / "metadata.json").read_text())
        if meta["features"] != [RANK, SEGMENT]:
            raise ValueError("Incompatible feature schema")
        for name in ("ranker.json", "segmentation.json"):
            if hashlib.sha256((directory / name).read_bytes()).hexdigest() != meta["model_hashes"][name]:
                raise ValueError("Invalid model checksum")
        self.ranker = xgb.XGBRanker(n_jobs=1)
        self.classifier = xgb.XGBClassifier(n_jobs=1)
        self.ranker.load_model(directory / "ranker.json")
        self.classifier.load_model(directory / "segmentation.json")

    def rank(self, request: LiveRequest, k=5):
        scores = self.ranker.predict(np.asarray(list(rank_rows(request))))
        allowed = scope(request)
        return [request.steps[i].stepId for i in np.argsort(-scores, kind="stable")
                if i in allowed][:max(k, 0)]

    def tasks(self, steps, starts):
        rows = list(segment_rows(steps, starts))
        if not rows:
            return [1]
        return [1, *(1 + np.cumsum(self.classifier.predict(np.asarray(rows)))).tolist()]
