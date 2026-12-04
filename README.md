# Cross-Dataset Generalization of Audio Deepfake Detection: Laboratory Benchmark to In-The-Wild Speech

Study code, results and a local web app for comparing audio deepfake detectors
(LCNN, AASIST, XLS-R SSL and CSPT variants) with and without augmentation.

## Repository layout

| Path | Contents |
|---|---|
| `app/` | Flask web app and inference code (`detectors.py`) |
| `checkpoints/` | Trained weights, thresholds, configs and training histories |
| `scores/`, `tables/`, `figures/` | Evaluation outputs used by the app |
| `demo_samples/` | Example audio clips |
| `deepfake_generalization_full (1).ipynb` | Full experiment notebook |

## Model weights (downloaded automatically)

The repository is intentionally light. The two XLS-R checkpoints are ~1.2 GB each,
above GitHub's 100 MB file limit, so they are **not stored in git**:

- `checkpoints/ssl_noaug_seed1/best.pt`
- `checkpoints/ssl_aug_seed1/best.pt`

They are published as assets of the
[`checkpoints-v1` release](../../releases/tag/checkpoints-v1) and the app
**downloads them automatically on first start** (about 2.4 GB in total, needs
internet access and free disk space). Downloads go to a `.part` file and are
only moved into place when complete, so an interrupted download is simply
retried on the next start. Later runs use the local copies.

The release files are byte-for-byte copies of the original trained weights
(no conversion or compression), and the app verifies each download against its
SHA-256 before using it:

```
ssl_noaug_seed1  626edfb1c5f2264e199e292015eb5ac035e44ca354b9a46201d3702e79a1e446
ssl_aug_seed1    c4108531801ff07db38328ccf47b95cbddf0190ca7ad047fb6de15e7c8dccba1
```

To fetch them by hand instead, download both release assets and save them as:

```
ssl_noaug_seed1_best.pt  ->  checkpoints/ssl_noaug_seed1/best.pt
ssl_aug_seed1_best.pt    ->  checkpoints/ssl_aug_seed1/best.pt
```

All other checkpoints (AASIST, LCNN, CSPT) are already in `checkpoints/`.

## Run the app

```
cd app
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:5000. The first analysis loads (and, if needed,
downloads) all models, so it takes longer than later ones.
