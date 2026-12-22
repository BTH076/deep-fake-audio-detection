"""Source-level fusion selected on validation in notebook 10."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

THRESHOLD = 0.5


@dataclass(frozen=True)
class Fusion:
    theta: tuple[float, float]

    @classmethod
    def load(cls, directory: Path) -> "Fusion":
        gate = json.loads((directory / "10_gate.json").read_text(encoding="utf-8"))
        selected = json.loads(
            (directory / "10_frozen_selection.json").read_text(encoding="utf-8")
        )
        gate_theta = np.asarray(gate["theta"], dtype=float)
        selected_theta = np.asarray(selected["gate_theta"], dtype=float)
        if (
            selected.get("strategy") != "Fusion adaptative"
            or gate_theta.shape != (2,)
            or selected_theta.shape != (2,)
            or not np.isfinite(gate_theta).all()
            or not np.allclose(gate_theta, selected_theta, rtol=0, atol=1e-10)
        ):
            raise ValueError(
                "Configuration de fusion incompatible avec la sélection figée."
            )
        return cls((float(gate_theta[0]), float(gate_theta[1])))

    def predict(self, aasist: float, wav2vec: float) -> tuple[float, float]:
        a, s = np.clip([aasist, wav2vec], 1e-5, 1 - 1e-5)
        difference = np.clip(abs(logit(a)) - abs(logit(s)), -8, 8)
        weight = expit(self.theta[0] + self.theta[1] * difference)
        score = np.clip(weight * a + (1 - weight) * s, 1e-6, 1 - 1e-6)
        return float(score), float(weight)


def verdict(score: float) -> str:
    return "Fake" if score >= THRESHOLD else "Real"
