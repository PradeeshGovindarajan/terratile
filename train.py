import hashlib
import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import classification_report, confusion_matrix

from terrain import LABELS, MODEL, features, load, predict

IDS = [1, 3, 7, 8]


def dataset(split):
    t = pq.read_table(split + ".parquet")
    X = []
    y = []
    hashes = set()
    for i, label in enumerate(t["label"].to_pylist()):
        if label not in IDS:
            continue
        with Image.open(BytesIO(t["image"][i].as_py()["bytes"])) as im:
            hashes.add(hashlib.sha256(im.convert("RGB").tobytes()).digest())
            X.append(features(im))
            y.append(IDS.index(label))
    return np.array(X), np.array(y), hashes


def export(clf):
    trees = [est.tree_ for est in clf.estimators_]
    roots = np.cumsum([0] + [t.node_count for t in trees[:-1]])

    def children(attr):
        return np.concatenate(
            [
                np.where((v := getattr(t, attr)) < 0, -1, v + r)
                for t, r in zip(trees, roots)
            ]
        ).astype("int32")

    np.savez_compressed(
        MODEL,
        roots=roots,
        left=children("children_left"),
        right=children("children_right"),
        feature=np.concatenate([t.feature for t in trees]).astype("int16"),
        threshold=np.concatenate([t.threshold for t in trees]),
        prob=np.concatenate([t.value[:, 0, :] for t in trees]).astype("float32"),
    )


if __name__ == "__main__":
    X, y, h = dataset("train")
    T, u, k = dataset("test")
    if h & k:
        raise ValueError("Identical pixels across splits")
    clf = ExtraTreesClassifier(
        n_estimators=128, min_samples_leaf=2, random_state=42, n_jobs=3
    ).fit(X, y)
    export(clf)
    model = load()
    scores = np.array([predict(row, model) for row in T])
    np.testing.assert_allclose(scores, clf.predict_proba(T), atol=1e-6)
    pred = scores.argmax(1)
    report = classification_report(u, pred, target_names=LABELS, output_dict=True)
    report.update(
        train_count=len(y),
        confusion=confusion_matrix(u, pred).tolist(),
        review=int((scores.max(1) < 0.65).sum()),
    )
    Path("metrics.json").write_text(json.dumps(report, indent=2))
    print(report)
