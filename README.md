# Cross-Dataset Generalization of Audio Deepfake Detection: Laboratory Benchmark to In-The-Wild Speech

## Introduction

Audio deepfake technology has advanced rapidly with the development of artificial intelligence and deep learning, making it increasingly difficult to distinguish between genuine human speech and AI-generated or manipulated audio. Although existing audio deepfake detection systems demonstrate promising performance on controlled laboratory datasets, their effectiveness may decrease when applied to real-world speech recordings.

This research investigates the cross-dataset generalization of audio deepfake detection systems, focusing on the challenges of transferring detection performance from laboratory benchmarks to in-the-wild speech environments.

The project evaluates and compares several deep learning-based detection architectures, including Light Convolutional Neural Network (LCNN), Audio Anti-Spoofing using Integrated Spectro-Temporal features (AASIST), XLS-R Self-Supervised Learning (SSL), and CSPT, a proposed model developed as part of this research. It also examines the influence of data augmentation on model performance and generalization.

## Purpose of This Repository

This GitHub repository provides the source code, trained model checkpoints, experimental results, evaluation outputs, and a web-based demonstration application developed for this research.

The repository aims to provide transparency regarding the experimental implementation and allow other researchers and interested users to explore the released detection models and experimental materials.

## Main Components of the Released Code

The released project includes:

Detection Models: Implementations and trained checkpoints for LCNN, AASIST, XLS-R SSL, and the proposed CSPT model.
Experimental Notebook: A Jupyter Notebook containing the main experimental workflow and evaluation procedures.
Evaluation Results: Saved scores, tables, and figures generated during the experiments.
Demo Audio Samples: Example audio recordings for demonstration purposes.
Web Application: A Flask-based application that allows users to interact with the audio deepfake detection system.
## Research Contribution

The main focus of this research is to investigate the generalization capabilities and limitations of audio deepfake detection models across different datasets and recording conditions.

An important contribution of this study is the development and evaluation of the proposed CSPT model, which is compared with existing benchmark architectures. The research also investigates different data augmentation settings to assess their influence on detection performance and cross-dataset generalization.

Through these experiments, the study provides an assessment of model performance and the challenges of applying audio deepfake detection systems in real-world speech environments.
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
