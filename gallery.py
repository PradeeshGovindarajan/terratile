import base64
import json
from io import BytesIO
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

from terrain import LABELS, features, load, predict
from train import IDS

m = load()
rows = []
t = pq.read_table("test.parquet")
for i, k in enumerate(t["label"].to_pylist()):
    if k not in IDS:
        continue
    b = t["image"][i].as_py()["bytes"]
    scores = predict(features(Image.open(BytesIO(b))), m)
    rows.append(
        [
            i,
            IDS.index(k),
            int(scores.argmax()),
            round(float(scores.max()), 5),
            base64.b64encode(b).decode(),
        ]
    )
html = Path("gallery.template").read_text()
Path("TerraTile.html").write_text(
    html.replace("DATA_HERE", json.dumps(rows)).replace(
        "NAMES_HERE", json.dumps(LABELS)
    )
)
