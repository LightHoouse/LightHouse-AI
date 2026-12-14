"""Local and shadow inference only."""
import hashlib
import json
from pathlib import Path

import numpy as np
import xgboost as xgb

from lab_ai.live import LiveRequest
from ml.features import RANK, SEGMENT, rank_rows, segment_rows


class Predictor:
    def __init__(self, directory: Path, encoder=None):
        meta = json.loads((directory / "metadata.json").read_text())
        self.encoder = encoder
        names = RANK
        if encoder is not None:
            from ml.semantic import FEATURES, REVISION
            names = FEATURES
            if meta.get("encoder") != REVISION:
                raise ValueError("Incompatible semantic encoder")
        if meta["features"] != [names, SEGMENT]:
            raise ValueError("Incompatible feature schema")
        for name in ("ranker.json", "segmentation.json"):
            if hashlib.sha256((directory / name).read_bytes()).hexdigest() != meta["model_hashes"][name]:
                raise ValueError("Invalid model checksum")
        self.ranker = xgb.XGBRanker(n_jobs=1)
        self.classifier = xgb.XGBClassifier(n_jobs=1)
        self.ranker.load_model(directory / "ranker.json")
        self.classifier.load_model(directory / "segmentation.json")

    def rank(self, request: LiveRequest, k=5):
        if self.encoder is None:
            rows = list(rank_rows(request))
        else:
            from ml.semantic import features
            rows = list(features(request, self.encoder))
        scores = self.ranker.predict(np.asarray(rows))
        allowed = {i for i, row in enumerate(rows) if row[RANK.index("in_scope")]}
        return [request.steps[i].stepId for i in np.argsort(-scores, kind="stable")
                if i in allowed][:max(k, 0)]

    def tasks(self, steps, starts):
        rows = list(segment_rows(steps, starts))
        if not rows:
            return [1]
        return [1, *(1 + np.cumsum(self.classifier.predict(np.asarray(rows)))).tolist()]
