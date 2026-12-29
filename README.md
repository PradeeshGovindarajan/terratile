# TerraTile

Classify 64 × 64 Sentinel-2 RGB tiles as forest, highway, urban residential or river, and audit the mistakes in an offline gallery.

## Try the trained model

Open TerraTile.html in a browser to explore 1,074 labeled test tiles without installing anything. Sort your own files with Python 3.12 from this directory.

```sh
python -m pip install -r requirements.txt
python terrain.py samples --out demo.csv --sort sorted
python -m unittest -v
```

Replace samples with a folder of comparable JPEG or PNG tiles. Use fresh output paths. No originals are moved. Scores below 0.65 route to Review. Unreadable or incorrectly sized images route to Invalid. Scores are uncalibrated tree averages and the threshold is a heuristic. The CSV retains the best guess for review cases.

## Evaluation

8,806 training tiles, 1,074 test tiles. 976 correct (90.88%), macro F1 0.902. No exact decoded RGB duplicates across splits. This is a four-class subset, not the full ten-class benchmark. Rows are references, columns predictions.

| Reference | Forest | Highway | Urban residential | River |
|---|---:|---:|---:|---:|
| Forest |312|0|0|0|
| Highway |0|205|9|30|
| Urban residential |0|5|258|0|
| River |2|51|1|201|

188 scores fell below 0.65. Accuracy includes these cases. 81 of 98 mistakes confused highways and rivers. Compare these classes in the gallery. A useful next experiment would compare a spatial model on geographically separated scenes.

## How it works

Color statistics, multiscale pixel differences and gradient histograms feed 128 extremely randomized trees. The trained model stores numeric arrays without pickle. Training checks exported probabilities against scikit-learn on every test tile. To reproduce from the matching dataset files:

```sh
python -m pip install -r training.txt
python fetch.py
python train.py
python gallery.py
```

The downloader verifies SHA-256 checksums. Training replaces the model and metrics. Gallery generation replaces the HTML. No API key, GPU or inference service is needed.

## Limits and provenance

Urban residential represents housing, not every city scene. Each tile receives one label, not a pixel mask. Unsupported landscapes may still receive high scores. No geographic independence or performance outside this dataset is established. Do not use for navigation or safety decisions.

[EuroSAT](https://doi.org/10.5281/zenodo.7711810) by Patrick Helber, Benjamin Bischke, Andreas Dengel and Damian Borth. Contains modified Copernicus Sentinel data. See EuroSAT-LICENSE. [Dataset mirror](https://huggingface.co/datasets/tanganke/eurosat), train/test label IDs 1, 3, 7, 8. Sample filenames use the zero-based test row index. The 20 examples are the first five per class and belong to the reported test set.
