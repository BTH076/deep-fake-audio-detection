"""Inference orchestration, shared branch predictions and CPU timings."""

import hashlib
from collections.abc import Callable
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np

from .assets import AASIST, COMPARE, HYBRID, METHODS, WAV2VEC, required_models
from .audio import Window, mp3_roundtrip, white_noise

ORIGINAL = "Original"
NOISE = "Bruit blanc · 20 dB"
MP3 = "MP3 · 64 kb/s"
CONDITIONS = (ORIGINAL, NOISE, MP3)


@dataclass(frozen=True)
class Prediction:
    score: float
    inference_ms: float
    windows: tuple[float, ...] = ()
    aasist_weight: float | None = None


@dataclass
class Analysis:
    preparation_ms: float
    predictions: dict[str, Prediction] = field(default_factory=dict)
    fusion_ms: float = 0.0


def visible_methods(mode: str) -> tuple[str, ...]:
    return METHODS if mode == COMPARE else (mode,)


def analyze(
    windows: tuple[Window, ...],
    mode: str,
    condition: str,
    load: Callable,
    previous: Analysis | None = None,
    *,
    refresh: bool = False,
) -> Analysis:
    required = required_models(mode)
    predictions = previous.predictions.copy() if previous else {}
    if refresh:
        for name in (*required, HYBRID):
            predictions.pop(name, None)

    missing_branches = [
        name
        for name in (AASIST, WAV2VEC)
        if name in required and name not in predictions
    ]
    preparation_ms = previous.preparation_ms if previous else 0.0
    if missing_branches:
        start = perf_counter()
        waves = condition_audio(windows, condition)
        preparation_ms = (perf_counter() - start) * 1000

        for name in missing_branches:
            branch = load(name)
            start = perf_counter()
            scores = np.asarray(branch.predict(waves), dtype=np.float64)
            elapsed_ms = (perf_counter() - start) * 1000
            if (
                scores.shape != (len(windows),)
                or not np.isfinite(scores).all()
                or np.any(scores < 0)
                or np.any(scores > 1)
            ):
                raise ValueError(f"{name} a renvoyé des scores d’inférence invalides.")
            predictions[name] = Prediction(
                float(scores.mean()), elapsed_ms, tuple(map(float, scores))
            )

    fusion_ms = previous.fusion_ms if previous and HYBRID in predictions else 0.0
    if HYBRID in required and HYBRID not in predictions:
        fusion = load(HYBRID)
        a, s = predictions[AASIST], predictions[WAV2VEC]
        start = perf_counter()
        score, weight = fusion.predict(a.score, s.score)
        fusion_ms = (perf_counter() - start) * 1000
        predictions[HYBRID] = Prediction(
            score, a.inference_ms + s.inference_ms + fusion_ms, (), weight
        )
    return Analysis(preparation_ms, predictions, fusion_ms)


def condition_audio(windows: tuple[Window, ...], condition: str) -> np.ndarray:
    if condition == ORIGINAL:
        return np.stack([window.signal for window in windows])
    if condition == MP3:
        return np.stack([mp3_roundtrip(window.signal) for window in windows])
    if condition == NOISE:
        waves = []
        for window in windows:
            # Deterministic analogue of the segment-path seed in notebook 08.
            digest = hashlib.sha256(window.signal.astype("<f4", copy=False).tobytes())
            digest.update(f"|{window.start}|noise_20db|42".encode())
            seed = int(digest.hexdigest()[:8], 16)
            waves.append(white_noise(window.signal, seed))
        return np.stack(waves)
    raise ValueError(f"Condition inconnue : {condition}")
