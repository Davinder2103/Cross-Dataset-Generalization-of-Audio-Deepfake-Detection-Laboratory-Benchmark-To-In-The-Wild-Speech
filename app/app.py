"""Results viewer and live detector for the cross-dataset audio-deepfake study.

Run from the project folder:  .venv\\Scripts\\python app\\app.py   then open http://127.0.0.1:5000
Running `python app.py` also switches to the project's isolated environment before importing ML libraries.
All numbers are read from the study outputs (tables/, scores/, checkpoints/, figures/).
"""

import os
import subprocess
import sys
from pathlib import Path


def _use_project_environment():
    """Keep incompatible global Torch/Torchvision packages out of this audio demo."""
    project = Path(__file__).resolve().parent.parent
    executable = project / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not executable.is_file():
        raise SystemExit(f"The demo environment is missing: {executable}. Restore the project .venv before launching.")
    expected = os.path.normcase(os.path.realpath(executable))
    actual = os.path.normcase(os.path.realpath(sys.executable))
    if actual != expected or not sys.flags.isolated:
        print(f"Starting audio demo with isolated project Python: {executable}", flush=True)
        try:
            result = subprocess.run([str(executable), "-I", "-B", str(Path(__file__).resolve()), *sys.argv[1:]],
                                    cwd=str(project))
        except KeyboardInterrupt:
            raise SystemExit(130) from None
        raise SystemExit(result.returncode)


if __name__ == "__main__":
    _use_project_environment()

# -I excludes the script directory; explicitly include only the local application modules.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import base64
import io
import math
import tempfile
import copy
import logging
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from flask import Flask, abort, jsonify, redirect, render_template, request, send_from_directory, url_for
from scipy import signal
from sklearn.metrics import roc_curve

from detectors import NB_SAMP, RUNS, SR, DetectorBank, evaluation_window, load_audio

ROOT = Path(__file__).resolve().parent.parent  # the project folder that holds the study outputs
TABLES, FIGURES, SCORES, CHECKPOINTS, DEMOS = (
    ROOT / n for n in ("tables", "figures", "scores", "checkpoints", "demo_samples"))
FAMILY = {"lcnn": "LFCC-LCNN", "aasist": "AASIST", "ssl": "XLS-R 300M", "cspt": "CSPT"}
SLOT = {"lcnn": 1, "aasist": 2, "ssl": 3}
CSPT_RUNS = {
    "cspt_plain_seed1": ("CSPT plain", "Original plain", 4),
    "cspt_gated_seed1": ("CSPT gated", "Original gated", 5),
    "cspt_gated_channelaug_v2_seed1": ("CSPT v2", "Gated + channel augmentation", 6),
}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 51 * 1024 * 1024  # 50 MiB audio plus multipart overhead
bank = DetectorBank(CHECKPOINTS)
executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="audio-demo")
jobs, jobs_lock = {}, threading.Lock()
MAX_UPLOAD_BYTES = 50 * 1024 * 1024


def new_job(kind):
    job_id = uuid.uuid4().hex
    with jobs_lock:
        now = time.monotonic()
        for key in list(jobs):
            if jobs[key]["state"] in ("done", "error") and now - jobs[key]["started"] > 1800:
                del jobs[key]
        if len(jobs) >= 20:
            completed = [key for key in jobs if jobs[key]["state"] in ("done", "error")]
            if completed:
                del jobs[completed[0]]
            else:
                raise RuntimeError("The demo is busy. Please wait for an analysis to finish.")
        jobs[job_id] = dict(id=job_id, kind=kind, state="queued", message="Waiting for the analysis worker…",
                            started=now, models={r: "ready" if r in bank.models else "waiting" for r in RUNS},
                            rows=[], progress=0, device="CPU")
    return job_id


def update_job(job_id, **values):
    with jobs_lock:
        jobs[job_id].update(values)


def model_progress(job_id, status):
    loaded = status.get("loaded", [])
    models = {r: "ready" if r in loaded else "waiting" for r in RUNS}
    with jobs_lock:
        for row in jobs[job_id]["rows"]:
            models[row["run"]] = "complete"
    run = status.get("current")
    if run:
        models[run] = status["state"]
    state = status["state"]
    message = (f"Loading {describe(run)['name']} · {describe(run)['condition']}…" if state == "loading"
               else f"Scoring {describe(run)['name']} · {describe(run)['condition']}…" if state == "scoring"
               else f"All {len(RUNS)} models loaded. Preparing analysis…")
    progress = (10 + 35 * status["done"] / len(RUNS) if state == "loading"
                else 50 + 40 * status["done"] / len(RUNS) if state == "scoring" else 48)
    update_job(job_id, state=state, message=message, models=models, progress=progress)


def fail_job(job_id, error):
    logging.exception("Demo job %s failed", job_id)
    with jobs_lock:
        job = jobs[job_id]
        for run, state in job["models"].items():
            if state in ("loading", "scoring"):
                job["models"][run] = "failed"
        job.update(state="error", error=str(error), message="Analysis could not be completed.")


def prepare_job(job_id):
    try:
        status = bank.prepare(lambda s: model_progress(job_id, s))
        update_job(job_id, state="done", progress=100, message=f"All {len(RUNS)} models loaded. Choose an audio clip to analyse.",
                   models={r: "ready" for r in RUNS}, result={"prepared": True, "device": status["device"]})
    except Exception as error:
        fail_job(job_id, error)


def describe(run):
    if run in CSPT_RUNS:
        name, condition, slot = CSPT_RUNS[run]
        return dict(run=run, family="cspt", name=name, aug=run.endswith("v2_seed1"),
                    condition=condition, slot=slot)
    family, aug, _ = run.split("_")
    return dict(run=run, family=family, name=FAMILY[family], aug=aug == "aug",
                condition="with augmentation" if aug == "aug" else "no augmentation", slot=SLOT[family])


@lru_cache
def study():
    results = pd.read_csv(TABLES / "main_results.csv")
    rows = [{**describe(r.run), **r._asdict()} for r in results.itertuples(index=False)]
    best = min(rows, key=lambda r: r["itw_eer_pct"])
    gains = pd.read_csv(TABLES / "augmentation_gains.csv").set_index("model").itw_augmentation_gain_pp
    inverted = [r for r in rows if r["itw_auc"] < 0.5]
    gaps = [r["gap_pp"] for r in rows]
    findings = [
        f"Every detector is worse on In-the-Wild than on ASVspoof: the gap ranges from "
        f"{min(gaps):.1f} to {max(gaps):.1f} percentage points of EER.",
        f"{best['name']} ({best['condition']}) generalises best: {best['asv_eer_pct']:.2f} % EER on ASVspoof "
        f"eval and {best['itw_eer_pct']:.1f} % on In-the-Wild (95 % CI {best['itw_eer_low_pct']:.1f}–"
        f"{best['itw_eer_high_pct']:.1f} %).",
        "Channel augmentation changes In-the-Wild EER by "
        + ", ".join(f"{gains[f]:+.1f} pp for {FAMILY[f]}" for f in FAMILY if f in gains)
        + " (positive means it helped).",
    ]
    for r in inverted:
        findings.append(f"{r['name']} ({r['condition']}) has an In-the-Wild AUC of {r['itw_auc']:.2f}, below "
                        f"chance: its scores are systematically inverted on real-world audio.")
    scale_max = math.ceil(max(r["itw_eer_high_pct"] for r in rows) / 10) * 10
    return dict(rows=rows, findings=findings, scale_max=scale_max, best=best)


def table(name):
    return pd.read_csv(TABLES / name)


@lru_cache
def demos():
    """Held-out test clips shipped in demo_samples/, with their true label and study scores."""
    path = DEMOS / "demo_metadata.csv"
    if not path.exists():
        return []
    meta = pd.read_csv(path).fillna("")
    sample_ids = {
        "asv_eval": set(meta.loc[meta.dataset != "in_the_wild", "file"].astype(str)),
        "itw": set(meta.loc[meta.dataset == "in_the_wild", "file"].astype(str)),
    }
    saved_scores = {}
    for run in RUNS:
        for dataset in ("asv_eval", "itw"):
            score_path = SCORES / f"{run}__{dataset}.csv"
            if score_path.is_file():
                frame = pd.read_csv(score_path, usecols=["file", "score"], dtype={"file": str})
                frame = frame[frame.file.isin(sample_ids[dataset])]
                saved_scores[run, dataset] = frame.set_index("file").score.to_dict()
    out = []
    for r in meta.itertuples(index=False):
        itw = r.dataset == "in_the_wild"
        dataset = "itw" if itw else "asv_eval"
        study_scores = {}
        for run in RUNS:
            score = saved_scores.get((run, dataset), {}).get(str(r.file))
            if score is not None:
                study_scores[run] = float(score)
        out.append(dict(
            id=r.demo_file, truth=r.truth, duration=r.duration_s,
            file=r.file, sample_rate=r.sample_rate,
            dataset="In-the-Wild" if itw else "ASVspoof 2019 eval",
            detail=r.speaker if itw else (f"speaker {r.speaker}" if r.attack in ("-", "") else f"attack {r.attack}"),
            study=study_scores,
        ))
    return out


@lru_cache
def score_reference():
    """Per run: spread of held-out scores (to standardise margins) and score histograms by class."""
    ref = {}
    for run in RUNS:
        frames = {d: pd.read_csv(SCORES / f"{run}__{d}.csv") for d in ("asv_eval", "itw") if (SCORES / f"{run}__{d}.csv").exists()}
        if not frames:
            continue
        everything = pd.concat(frames.values())
        lo, hi = np.percentile(everything.score, [0.5, 99.5])
        edges = np.linspace(lo, hi, 41)
        hist = {d: {cls: np.histogram(f.score[f.label == lab].clip(lo, hi), edges)[0].tolist()
                    for cls, lab in (("bonafide", 1), ("spoof", 0))} for d, f in frames.items()}
        ref[run] = dict(std=float(everything.score.std()), edges=edges.round(3).tolist(), hist=hist)
    return ref


@app.route("/")
def overview():
    return render_template("overview.html", demos=demos(), runs=[describe(r) for r in RUNS])


@app.route("/study")
def study_page():
    s = study()
    metrics = [{**describe(r.run), **r._asdict()} for r in table("threshold_metrics.csv").itertuples(index=False)]
    progress = [{**describe(r.run), **r._asdict()} for r in table("training_progress.csv").itertuples(index=False)]
    extension = table("all_nine_comparison.csv") if (TABLES / "all_nine_comparison.csv").exists() else pd.DataFrame()
    return render_template("study.html", s=s, metrics=metrics, progress=progress,
                           extension=extension.to_dict("records"), cspt_runs=CSPT_RUNS,
                           pilot=table("pilot.csv").drop_duplicates("family").to_dict("records"), family=FAMILY,
                           counts=table("dataset_counts.csv"), durations=table("duration_summary.csv").round(2),
                           attacks=table("attack_counts.csv"), figures=sorted(p.name for p in FIGURES.glob("*.png")))


@app.route("/results")
def results():
    return redirect(url_for("study_page") + "#comparison")


@app.route("/training")
def training():
    return redirect(url_for("study_page") + "#training")


@app.route("/data")
def data():
    return redirect(url_for("study_page") + "#datasets")


@app.route("/detect")
def detect():
    return redirect(url_for("overview") + "#detector")


@app.route("/demo-audio/<path:clip>")
def demo_audio(clip):
    if clip not in {d["id"] for d in demos()}:
        abort(404)
    return send_from_directory(DEMOS, clip)


@app.route("/api/status")
def api_status():
    return jsonify(bank.status)


@app.route("/api/prepare", methods=["POST"])
def api_prepare():
    try:
        job_id = new_job("prepare")
    except RuntimeError as error:
        return jsonify(error=str(error)), 429
    executor.submit(prepare_job, job_id)
    return jsonify(job_id=job_id), 202


@app.route("/api/jobs/<job_id>")
def api_job(job_id):
    with jobs_lock:
        if job_id not in jobs:
            return jsonify(error="This analysis has expired. Please analyse the clip again."), 404
        job = copy.deepcopy(jobs[job_id])
    job["elapsed"] = round(time.monotonic() - job.pop("started"), 1)
    return jsonify(job)


@app.errorhandler(413)
def upload_too_large(error):
    return jsonify(error="The upload is too large. Choose an audio file under 50 MiB."), 413


@app.route("/figures/<path:name>")
def figure(name):
    return send_from_directory(FIGURES, name)


@app.route("/api/roc")
def api_roc():
    return jsonify(roc_data())


@lru_cache
def roc_data():
    grid = np.concatenate([np.linspace(0, 0.1, 51), np.linspace(0.1, 1, 91)[1:]])
    out = {}
    for dataset in ("asv_eval", "itw"):
        out[dataset] = []
        for run in RUNS[:6]:
            path = SCORES / f"{run}__{dataset}.csv"
            if path.exists():
                scores = pd.read_csv(path)
                fpr, tpr, _ = roc_curve(scores.label, scores.score)
                out[dataset].append({**describe(run), "x": grid.round(4).tolist(),
                                     "y": np.interp(grid, fpr, tpr).round(4).tolist()})
    return out


@app.route("/api/history")
def api_history():
    return jsonify(history_data())


@lru_cache
def history_data():
    out = []
    for run in RUNS[:6]:
        path = CHECKPOINTS / run / "history.csv"
        if path.exists():
            h = pd.read_csv(path)
            out.append({**describe(run), "epoch": h.epoch.tolist(), "loss": h.train_loss.round(4).tolist(),
                        "dev_eer": (100 * h.dev_eer).round(3).tolist()})
    return out


def spectrogram_png(window):
    f, t, power = signal.spectrogram(window, fs=SR, nperseg=512, noverlap=352)
    fig, ax = plt.subplots(figsize=(7.2, 2.4), dpi=144)
    ax.pcolormesh(t, f / 1000, 10 * np.log10(power + 1e-10), shading="auto", cmap="Blues_r")
    ax.set(xlabel="Time (s)", ylabel="kHz")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", transparent=True)
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


@app.route("/api/detect", methods=["POST"])
def api_detect():
    demo = next((d for d in demos() if d["id"] == request.form.get("demo")), None)
    upload = request.files.get("audio")
    if demo is None and (upload is None or not upload.filename):
        return jsonify(error="Choose a test clip or an audio file first."), 400
    tmp = None
    if demo is not None:
        path = DEMOS / demo["id"]
    else:
        tmp = tempfile.mkdtemp(prefix="deepfake-demo-")
        path = Path(tmp) / "recording"
        try:
            upload.save(path)
            if path.stat().st_size > MAX_UPLOAD_BYTES:
                shutil.rmtree(tmp)
                return jsonify(error="Choose an audio file under 50 MiB."), 413
            if path.stat().st_size == 0:
                shutil.rmtree(tmp)
                return jsonify(error="The audio file is empty."), 400
        except Exception:
            shutil.rmtree(tmp)
            raise
    try:
        job_id = new_job("analyse")
    except RuntimeError as error:
        if tmp:
            shutil.rmtree(tmp)
        return jsonify(error=str(error)), 429
    executor.submit(analyse_job, job_id, path, demo, tmp)
    return jsonify(job_id=job_id), 202


def analyse_job(job_id, path, demo, tmp):
    try:
        update_job(job_id, state="audio", progress=5, message="Decoding audio, converting to mono and resampling to 16 kHz…")
        audio, audio_info = load_audio(path, return_info=True)
        _score_job(job_id, audio, audio_info, demo)
    except Exception as error:
        fail_job(job_id, error)
    finally:
        if tmp:
            shutil.rmtree(tmp)


def _score_job(job_id, audio, audio_info, demo):
    window = evaluation_window(audio)
    update_job(job_id, state="references", progress=8, message="Preparing the audio window and held-out score distributions…")
    ref = score_reference()
    rows = []

    def received(r):
        row = {**describe(r["run"]), **r, "std_margin": r["margin"] / ref[r["run"]]["std"] if r["run"] in ref else None}
        if demo is not None:
            row["study_score"] = demo["study"].get(r["run"])
            row["correct"] = r["real"] == (demo["truth"] == "bonafide")
        rows.append(row)
        with jobs_lock:
            jobs[job_id]["rows"] = copy.deepcopy(rows)
            jobs[job_id]["models"][r["run"]] = "complete"
    bank.score(window, progress=lambda s: model_progress(job_id, s), on_result=received)
    if len(rows) != len(RUNS):
        raise RuntimeError(f"Only {len(rows)} of {len(RUNS)} detectors completed; retry the analysis.")
    update_job(job_id, state="visualizing", progress=94, message=f"All {len(RUNS)} scores received. Rendering waveform and spectrogram…",
               models={r: "complete" for r in RUNS})
    buckets = np.array_split(window, 600)  # waveform envelope for drawing
    result = dict(
        duration=round(len(audio) / SR, 2), window=round(NB_SAMP / SR, 2), repeated=len(audio) < NB_SAMP,
        rows=rows, votes_real=sum(r["real"] for r in rows), spectrogram=spectrogram_png(window),
        envelope=[[float(b.min()), float(b.max())] for b in buckets],
        truth=demo["truth"] if demo else None, clip=demo,
        **audio_info, device="CPU",
        reference={run: {"edges": v["edges"], "hist": v["hist"]} for run, v in ref.items()},
    )
    update_job(job_id, state="done", progress=100, message=f"Analysis complete. All {len(RUNS)} detectors returned a result.", result=result)


if __name__ == "__main__":
    if not (TABLES / "main_results.csv").exists():
        raise SystemExit(f"No study outputs found in {ROOT} (expected tables/, scores/, checkpoints/).")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
