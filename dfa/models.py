"""Lazy CPU inference adapters for the official project artifacts."""

import hashlib
import os
from functools import cache
from pathlib import Path

import numpy as np

from .assets import (
    AASIST,
    AASIST_CHECKPOINT,
    AASIST_SHA256_PREFIX,
    ENCODER_DIR,
    HYBRID,
    PROBE,
    WAV2VEC,
)
from .audio import SAMPLE_RATE
from .fusion import Fusion


@cache
def _configure_cpu() -> None:
    import torch

    torch.set_num_threads(max(1, int(os.environ.get("DFA_CPU_THREADS", "2"))))


class AasistDetector:
    def __init__(self, directory: Path):
        import torch

        from .aasist import AASIST as Network
        from .logmel import AasistLogMel

        path = directory / AASIST_CHECKPOINT
        with path.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
            if not digest.startswith(AASIST_SHA256_PREFIX):
                raise ValueError(
                    "Le SHA-256 du checkpoint AASIST diffère de celui du notebook 11."
                )
            file.seek(0)
            checkpoint = torch.load(file, map_location="cpu", weights_only=True)
        self.model = Network()
        self.model.load_state_dict(checkpoint["model"], strict=True)
        self.model.eval().requires_grad_(False)
        self.logmel = AasistLogMel()

    def predict(self, waves: np.ndarray) -> np.ndarray:
        import torch

        with torch.inference_mode():
            spec = self.logmel(torch.from_numpy(waves))
            return self.model(spec).softmax(dim=1)[:, 1].numpy()


class Wav2VecDetector:
    def __init__(self, directory: Path):
        import joblib
        from safetensors import SafetensorError
        from transformers import AutoFeatureExtractor, AutoModel

        # Load only the project's own serialized logistic pipeline.
        self.probe = joblib.load(directory / PROBE)
        if list(self.probe.classes_) != [0, 1] or self.probe.n_features_in_ != 1536:
            raise ValueError(
                "Le classifieur Wav2Vec2 doit accepter 1 536 features et les classes [0, 1]."
            )

        encoder_path = directory / ENCODER_DIR
        self.extractor = AutoFeatureExtractor.from_pretrained(
            encoder_path, local_files_only=True
        )
        try:
            self.encoder = AutoModel.from_pretrained(
                encoder_path,
                local_files_only=True,
                use_safetensors=True,
            )
        except SafetensorError as exc:
            raise ValueError(
                f"Poids illisibles dans {encoder_path / 'model.safetensors'}. {exc}"
            ) from exc
        if (
            self.extractor.sampling_rate != SAMPLE_RATE
            or self.encoder.config.model_type != "wav2vec2"
            or self.encoder.config.hidden_size != 768
        ):
            raise ValueError(
                "L’encodeur doit correspondre à facebook/wav2vec2-base (16 kHz)."
            )
        self.encoder.eval().requires_grad_(False)

    def predict(self, waves: np.ndarray) -> np.ndarray:
        import torch

        with torch.inference_mode():
            # Four-second inputs have equal length. Evaluate one at a time to bound CPU RAM.
            embeddings = []
            for wave in waves:
                inputs = self.extractor(
                    [wave], sampling_rate=SAMPLE_RATE, padding=True, return_tensors="pt"
                )
                hidden = self.encoder(
                    input_values=inputs["input_values"]
                ).last_hidden_state
                embeddings.append(
                    torch.cat([hidden.mean(dim=1), hidden.std(dim=1)], dim=1)
                )
            features = torch.cat(embeddings).float().numpy()
        return self.probe.predict_proba(features)[:, 1]


def load_model(
    model: str, directory: Path
) -> AasistDetector | Wav2VecDetector | Fusion:
    if model == HYBRID:
        return Fusion.load(directory)
    _configure_cpu()
    if model == AASIST:
        return AasistDetector(directory)
    if model == WAV2VEC:
        return Wav2VecDetector(directory)
    raise ValueError(f"Modèle inconnu : {model}")
