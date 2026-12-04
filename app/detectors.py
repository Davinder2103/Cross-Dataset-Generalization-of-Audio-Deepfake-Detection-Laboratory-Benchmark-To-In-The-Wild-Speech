"""Saved baseline and CSPT detectors, rebuilt for inference only."""

import importlib.util
import gc
import hashlib
import json
import math
import shutil
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
from scipy import signal
from torch import nn
from torch.nn import functional as F

SR, NB_SAMP = 16000, 64600  # mono 16 kHz, first 4.04 s - the evaluation input of the study
VENDOR = Path(__file__).parent / "vendor"
RUNS = [f"{family}_{aug}_seed1" for family in ("lcnn", "aasist", "ssl") for aug in ("noaug", "aug")]
RUNS += ["cspt_plain_seed1", "cspt_gated_seed1", "cspt_gated_channelaug_v2_seed1"]
# The two XLS-R checkpoints (~1.2 GB each) are not in git; they are downloaded on first use.
RELEASE_URL = ("https://github.com/Davinder2103/Cross-Dataset-Generalization-of-Audio-Deepfake-Detection-"
               "Laboratory-Benchmark-To-In-The-Wild-Speech/releases/download/checkpoints-v1")
RELEASE_ASSETS = {"ssl_noaug_seed1": "ssl_noaug_seed1_best.pt", "ssl_aug_seed1": "ssl_aug_seed1_best.pt"}
# SHA-256 of the original trained weights; a download that does not match is rejected.
RELEASE_SHA256 = {
    "ssl_noaug_seed1": "626edfb1c5f2264e199e292015eb5ac035e44ca354b9a46201d3702e79a1e446",
    "ssl_aug_seed1": "c4108531801ff07db38328ccf47b95cbddf0190ca7ad047fb6de15e7c8dccba1",
}


# ---------------------------------------------------------------- audio
def load_audio(path, return_info=False):
    """Mono float32 at 16 kHz; soundfile first, ffmpeg for formats it cannot read (mp3, m4a)."""
    try:
        info = sf.info(str(path))
        if info.duration > 600:
            raise ValueError("Recordings must be no longer than 10 minutes.")
        x, sr = sf.read(str(path), dtype="float32", always_2d=True)
        original_sr, channels = sr, x.shape[1]
        x = x.mean(axis=1)
    except (RuntimeError, ValueError):
        # Do not bypass the duration limit through the decoder fallback.
        if 'info' in locals() and info.duration > 600:
            raise ValueError("Recordings must be no longer than 10 minutes.")
        if shutil.which("ffmpeg") is None:
            raise ValueError("This file could not be decoded. Try WAV or FLAC, or install ffmpeg for additional formats.")
        out = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(path), "-t", "601", "-f", "f32le", "-ar", str(SR), "-ac", "1", "pipe:1"],
            capture_output=True, timeout=120,
        )
        if out.returncode:
            raise ValueError("The file could not be decoded as audio.")
        x, sr = np.frombuffer(out.stdout, dtype="<f4").copy(), SR
        original_sr, channels = None, None
    if len(x) / sr > 600:
        raise ValueError("Recordings must be no longer than 10 minutes.")
    if sr != SR:
        g = math.gcd(SR, sr)
        x = signal.resample_poly(x, SR // g, sr // g).astype(np.float32)
    if not len(x):
        raise ValueError("The file contains no audio samples.")
    if not np.isfinite(x).all():
        raise ValueError("The recording contains invalid audio samples.")
    if return_info:
        return x, {"original_sample_rate": original_sr, "original_channels": channels}
    return x


def evaluation_window(x):
    """First 64,600 samples; shorter clips are repeated, exactly as in evaluation."""
    if len(x) < NB_SAMP:
        x = np.tile(x, int(np.ceil(NB_SAMP / len(x))))
    return x[:NB_SAMP].copy()


# ---------------------------------------------------------------- models
class MFM(nn.Module):
    def forward(self, x):
        return torch.maximum(*x.chunk(2, dim=1))


class LCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.lfcc = torchaudio.transforms.LFCC(
            sample_rate=SR, n_filter=20, n_lfcc=20,
            speckwargs={"n_fft": 512, "win_length": 320, "hop_length": 160},
        )
        self.delta = torchaudio.transforms.ComputeDeltas()
        self.net = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1), MFM(), nn.BatchNorm2d(32), nn.MaxPool2d(2),
            nn.Conv2d(32, 96, 3, padding=1), MFM(), nn.BatchNorm2d(48), nn.MaxPool2d(2),
            nn.Conv2d(48, 128, 3, padding=1), MFM(), nn.BatchNorm2d(64), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), MFM(), nn.BatchNorm2d(64),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, 2),
        )

    def forward(self, x):
        a = self.lfcc(x)
        b = self.delta(a)
        return self.net(torch.cat([a, b, self.delta(b)], dim=1).unsqueeze(1))


class AASIST(nn.Module):
    def __init__(self):
        super().__init__()
        spec = importlib.util.spec_from_file_location("official_aasist", VENDOR / "aasist" / "AASIST.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        conf = json.loads((VENDOR / "aasist" / "AASIST.conf").read_text())["model_config"]
        self.model = module.Model(conf)

    def forward(self, x):
        return self.model(x)[1]


class SSLDetector(nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import Wav2Vec2Config, Wav2Vec2Model

        config = Wav2Vec2Config.from_dict(json.loads((VENDOR / "xlsr_300m_config.json").read_text()))
        config.layerdrop, config.apply_spec_augment = 0.0, False
        self.backbone = Wav2Vec2Model(config)  # weights come from the trained checkpoint
        self.layer_weights = nn.Parameter(torch.zeros(config.num_hidden_layers + 1))
        self.head = nn.Sequential(nn.Linear(1024, 256), nn.GELU(), nn.Dropout(0.3), nn.Linear(256, 2))

    def forward(self, x):
        x = (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-6)
        out = self.backbone(x, output_hidden_states=True)
        states = list(out.hidden_states)
        states[-1] = out.last_hidden_state  # final LayerNorm output, as in training
        weights = torch.softmax(self.layer_weights, 0)
        pooled = (torch.stack(states, 0) * weights[:, None, None, None]).sum(0).mean(1)
        return self.head(pooled)


class CSPTBlock(nn.Module):
    """Time then frequency attention, matching the saved notebook architecture."""

    def __init__(self, width=128, heads=4):
        super().__init__()
        self.time = nn.TransformerEncoderLayer(width, heads, dim_feedforward=256,
                                               dropout=0.1, activation="gelu",
                                               batch_first=True, norm_first=True)
        self.frequency = nn.TransformerEncoderLayer(width, heads, dim_feedforward=256,
                                                    dropout=0.1, activation="gelu",
                                                    batch_first=True, norm_first=True)

    def forward(self, tokens):
        batch, bands, windows, width = tokens.shape
        tokens = self.time(tokens.reshape(batch * bands, windows, width))
        tokens = tokens.reshape(batch, bands, windows, width)
        tokens = tokens.transpose(1, 2).reshape(batch * windows, bands, width)
        tokens = self.frequency(tokens)
        return tokens.reshape(batch, windows, bands, width).transpose(1, 2)


class ChannelStabilityPatchTransformer(nn.Module):
    """CSPT plain/gated model used for the three saved study checkpoints."""

    def __init__(self, gated=True):
        super().__init__()
        self.gated = bool(gated)
        self.lfcc = torchaudio.transforms.LFCC(
            sample_rate=SR, n_filter=20, n_lfcc=20,
            speckwargs={"n_fft": 512, "win_length": 320, "hop_length": 160},
        )
        self.delta = torchaudio.transforms.ComputeDeltas()
        self.project = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 128))
        self.freq_pos = nn.Parameter(torch.zeros(1, 10, 1, 128))
        self.time_pos = nn.Parameter(torch.zeros(1, 1, 32, 128))
        self.blocks = nn.ModuleList([CSPTBlock() for _ in range(2)])
        self.norm = nn.LayerNorm(128)
        self.gate = nn.Linear(128, 1) if self.gated else None
        self.head = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, 2))
        nn.init.normal_(self.freq_pos, std=0.02)
        nn.init.normal_(self.time_pos, std=0.02)

    def forward(self, waveform, return_aux=False):
        features = self.lfcc(waveform)
        delta = self.delta(features)
        features = torch.cat((features, delta, self.delta(delta)), dim=1)
        features = F.pad(features, (0, -features.shape[-1] % 16))
        batch = features.shape[0]
        patches = features.unfold(1, 6, 6).unfold(2, 16, 16)
        patches = patches.contiguous().reshape(batch, 10, -1, 96)
        windows = patches.shape[2]
        if windows > self.time_pos.shape[2]:
            raise ValueError("CSPT input exceeds its positional window limit")
        tokens = self.project(patches)
        tokens = tokens + self.freq_pos + self.time_pos[:, :, :windows]
        for block in self.blocks:
            tokens = block(tokens)
        tokens = self.norm(tokens)
        weights = torch.sigmoid(self.gate(tokens)).squeeze(-1) if self.gated else None
        if weights is None:
            pooled = tokens.mean(dim=(1, 2))
        else:
            pooled = (tokens * weights[..., None]).sum(dim=(1, 2))
            pooled = pooled / weights.sum(dim=(1, 2)).clamp_min(1e-6)[..., None]
        logits = self.head(pooled)
        return (logits, weights, patches) if return_aux else logits


BUILDERS = {"lcnn": LCNN, "aasist": AASIST, "ssl": SSLDetector}


class DetectorBank:
    """Loads each best checkpoint once and scores a clip with all saved runs."""

    def __init__(self, checkpoint_dir):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.models, self.thresholds = {}, {}
        self.status = {"state": "idle", "done": 0, "total": len(RUNS), "current": "", "loaded": [], "device": "CPU"}
        self._lock = threading.Lock()

    def available(self):
        return [r for r in RUNS if (self.checkpoint_dir / r / "best.pt").is_file()]

    def preload(self):
        """Start loading in the background so the first clip does not wait."""
        threading.Thread(target=self._ensure_loaded, daemon=True).start()

    def _download_missing(self, progress=None):
        """Fetch large checkpoints that are not stored in git from the GitHub Release."""
        for run, asset in RELEASE_ASSETS.items():
            target = self.checkpoint_dir / run / "best.pt"
            if target.is_file():
                continue
            url = f"{RELEASE_URL}/{asset}"
            target.parent.mkdir(parents=True, exist_ok=True)
            part = target.with_suffix(".pt.part")
            try:
                digest = hashlib.sha256()
                with urllib.request.urlopen(url, timeout=60) as resp, open(part, "wb") as out:
                    total = int(resp.headers.get("Content-Length") or 0)
                    got, last = 0, 0.0
                    while chunk := resp.read(1 << 20):
                        out.write(chunk)
                        digest.update(chunk)
                        got += len(chunk)
                        if progress and time.monotonic() - last > 1:
                            last = time.monotonic()
                            self.status = {"state": "downloading", "done": 0, "total": len(RUNS), "current": run,
                                           "loaded": list(self.models), "device": "CPU",
                                           "detail": f"{got >> 20} / {total >> 20} MB"}
                            progress(self.status.copy())
                if total and got != total:
                    raise OSError(f"incomplete download ({got} of {total} bytes)")
                if digest.hexdigest() != RELEASE_SHA256[run]:
                    raise OSError("SHA-256 mismatch - file is not the original trained weights")
                part.replace(target)
            except Exception as error:
                part.unlink(missing_ok=True)
                self.status = {"state": "error", "done": 0, "total": len(RUNS), "current": run,
                               "loaded": list(self.models), "device": "CPU", "error": f"{run}: download failed: {error}"}
                raise RuntimeError(f"Could not download {run} from {url}: {error}") from error

    def _ensure_loaded(self, progress=None):
        with self._lock:
            self._download_missing(progress)
            runs = self.available()
            if len(runs) != len(RUNS):
                missing = sorted(set(RUNS) - set(runs))
                raise RuntimeError("Missing trained checkpoints: " + ", ".join(missing))
            for i, run in enumerate(runs):
                if run in self.models:
                    continue
                self.status = {"state": "loading", "done": len(self.models), "total": len(runs), "current": run,
                               "loaded": list(self.models), "device": "CPU"}
                if progress:
                    progress(self.status.copy())
                try:
                    threshold = float(json.loads((self.checkpoint_dir / run / "threshold.json").read_text())["threshold"])
                    if not math.isfinite(threshold):
                        raise ValueError("Non-finite decision threshold")
                    # Build without allocating random XLS-R weights; checkpoints stay file-backed on CPU.
                    family = run.split("_")[0]
                    if family == "cspt":
                        model = ChannelStabilityPatchTransformer(gated=run != "cspt_plain_seed1")
                    elif family == "ssl":
                        with torch.device("meta"):
                            model = BUILDERS[family]()
                    else:
                        # AASIST computes its small sinc filters through NumPy at construction.
                        model = BUILDERS[family]()
                    state = torch.load(self.checkpoint_dir / run / "best.pt", map_location="cpu",
                                       weights_only=True, mmap=True)
                    model.load_state_dict(state, strict=True, assign=True)
                    if any(t.is_meta for t in list(model.parameters()) + list(model.buffers())):
                        raise RuntimeError("Checkpoint left uninitialised model tensors")
                    self.models[run] = model.eval()
                    self.thresholds[run] = threshold
                    del state
                    gc.collect()
                except Exception as error:
                    self.status = {"state": "error", "done": len(self.models), "total": len(runs), "current": run,
                                   "loaded": list(self.models), "device": "CPU", "error": f"{run}: {error}"}
                    raise RuntimeError(f"Could not load {run}: {error}") from error
            self.status = {"state": "ready", "done": len(runs), "total": len(runs), "current": "",
                           "loaded": list(self.models), "device": "CPU"}
            if progress:
                progress(self.status.copy())

    def prepare(self, progress=None):
        self._ensure_loaded(progress)
        return self.status.copy()

    @torch.inference_mode()
    def score(self, window, progress=None, on_result=None):
        self._ensure_loaded(progress)
        x = torch.from_numpy(window)[None]  # one clip at a time (see note on LCNN in the app)
        rows = []
        for i, (run, model) in enumerate(self.models.items()):
            self.status = {"state": "scoring", "done": i, "total": len(self.models), "current": run,
                           "loaded": list(self.models), "device": "CPU"}
            if progress:
                progress(self.status.copy())
            logits = model(x)[0]
            if not torch.isfinite(logits).all():
                raise RuntimeError(f"{run} produced an invalid score.")
            score = float(logits[1] - logits[0])  # bona fide logit minus spoof logit
            rows.append(dict(run=run, score=score, threshold=self.thresholds[run],
                             margin=score - self.thresholds[run], real=score >= self.thresholds[run]))
            if on_result:
                on_result(rows[-1].copy())
        self.status = {"state": "ready", "done": len(self.models), "total": len(self.models), "current": "",
                       "loaded": list(self.models), "device": "CPU"}
        return rows
