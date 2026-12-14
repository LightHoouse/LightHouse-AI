"""Train or evaluate both offline models using one validated dataset."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.metrics import f1_score

from lab_ai.live import LiveRequest, RecordedStep
from ml.features import RANK, SEGMENT, rank_rows, segment_rows
from training.prepare_dataset import DATA

MODELS = Path("models/synthetic-v3")


def examples(records):
    rank, labels, groups, boundaries, changes, kinds = [], [], [], [], [], []
    for r in records:
        steps = [RecordedStep.model_validate(s) for s in r["steps"]]
        ids = {s.stepId for s in steps}
        tasks = r["tasks"]
        if len(ids) != len(steps) or len(tasks) != len(r["starts"]):
            raise ValueError("Invalid recording " + r["id"])
        boundaries.extend(segment_rows(steps, r["starts"]))
        changes.extend(int(a != b) for a, b in zip(tasks, tasks[1:]))
        for query in r["queries"]:
            fields = query.copy()
            correct = fields.pop("correct")
            kinds.append(fields.pop("kind"))
            req = LiveRequest(steps=steps, **fields)
            if correct not in ids or req.currentStepId not in ids:
                raise ValueError("Unknown step in " + r["id"])
            rank.extend(rank_rows(req))
            labels.extend(int(s.stepId == correct) for s in steps)
            groups.append(len(steps))
    return (np.asarray(rank), np.asarray(labels), groups, np.asarray(boundaries),
            np.asarray(changes), kinds)


def ranking_metrics(scores, labels, groups, kinds):
    positions = []
    offset = 0
    for size in groups:
        block = slice(offset, offset + size)
        order = np.argsort(-scores[block], kind="stable")
        index = np.flatnonzero(labels[block][order])[0]
        positions.append(1 + index if np.isfinite(scores[block][order[index]]) else np.inf)
        offset += size
    p = np.asarray(positions)
    return dict(top1=float(np.mean(p == 1)), recall5=float(np.mean(p <= 5)),
                mrr=float(np.mean(1 / p)),
                top1_by_kind={k: float(np.mean(p[np.asarray(kinds) == k] == 1))
                              for k in sorted(set(kinds))})


def run(train, data=DATA, directory=MODELS):
    raw = data.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    records = [json.loads(line) for line in raw.splitlines()]
    if (len({r["id"] for r in records}) != len(records)
            or {r["split"] for r in records} != {"train", "test"}):
        raise ValueError("Expected unique recordings and train/test splits")
    splits = {s: [r for r in records if r["split"] == s] for s in ("train", "test")}
    params = dict(n_estimators=60, max_depth=4, learning_rate=.12, n_jobs=2,
                  random_state=42, tree_method="hist")
    ranker = xgb.XGBRanker(objective="rank:ndcg", **params)
    classifier = xgb.XGBClassifier(objective="binary:logistic", **params)
    rank_path = directory / "ranker.json"
    seg_path = directory / "segmentation.json"
    meta_path = directory / "metadata.json"
    if train:
        x, y, group, b, c, _ = examples(splits["train"])
        ranker.fit(x, y, group=group)
        classifier.fit(b, c)
        directory.mkdir(parents=True, exist_ok=True)
        ranker.save_model(rank_path)
        classifier.save_model(seg_path)
    else:
        meta = json.loads(meta_path.read_text())
        if (meta["sha256"] != digest or meta["features"] != [RANK, SEGMENT]
                or any(hashlib.sha256((directory / name).read_bytes()).hexdigest() != value
                       for name, value in meta["model_hashes"].items())):
            raise ValueError("Dataset, model or feature mismatch. Retrain first.")
    ranker.load_model(rank_path)
    classifier.load_model(seg_path)
    x, y, group, b, c, kinds = examples(splits["test"])
    baseline = x[:, 0] + .1 * x[:, 1] + .1 * x[:, 2]
    ranked = np.where(x[:, RANK.index("in_scope")], ranker.predict(x), -np.inf)
    report = dict(
        sha256=digest, features=[RANK, SEGMENT], xgboost=xgb.__version__,
        model_hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [rank_path, seg_path]},
        counts={s: dict(recordings=len(rows), queries=sum(len(r["queries"]) for r in rows),
                        boundaries=sum(len(r["starts"])-1 for r in rows)) for s, rows in splits.items()},
        test_queries=dict(Counter(kinds)),
        offline_baseline=ranking_metrics(baseline, y, group, kinds),
        ranker=ranking_metrics(ranked, y, group, kinds),
        app_switch_f1=float(f1_score(c, 1 - b[:, 0])),
        segmentation_f1=float(f1_score(c, classifier.predict(b))),
    )
    if train:
        meta_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["train", "evaluate"])
    print(json.dumps(run(parser.parse_args().action == "train"), indent=2))
