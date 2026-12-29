import hashlib
from pathlib import Path
from urllib.request import urlopen

url = "https://huggingface.co/datasets/tanganke/eurosat/resolve/main/data/"
for split, digest in {
    "train": "27f28503c24d6fd64432c25825de0621853d3b04e2881be78748555289902656",
    "test": "815d6c3b86d277dbc3164961936ba47ea0f4b4bafd59059fe93f7cd473cd5044",
}.items():
    path = Path(split + ".parquet")
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(url + split + "-00000-of-00001.parquet", timeout=150) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Unexpected dataset content: " + split)
    if not path.exists():
        path.write_bytes(data)
