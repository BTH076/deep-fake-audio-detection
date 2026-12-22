"""Local artifact catalog and the exact Hugging Face snapshot used for installation."""

import os
from pathlib import Path
from stat import S_ISREG

AASIST_CHECKPOINT = "08_aasist_v2_aug_best.pt"
AASIST_SHA256_PREFIX = "8c59b99fb2af0952"  # Printed by the executed notebook 11.
PROBE = "ssl_logistic.joblib"
FUSION_FILES = ("10_frozen_selection.json", "10_gate.json")
ENCODER_ID = "facebook/wav2vec2-base"
ENCODER_REVISION = "2a1c0a517df4af330ffff46909a1b02704671423"
ENCODER_FILES = ("config.json", "preprocessor_config.json", "model.safetensors")
ENCODER_DIR = "wav2vec2-base"

AASIST = "AASIST V2"
WAV2VEC = "Wav2Vec2"
HYBRID = "Fusion hybride"
COMPARE = "Comparer les trois"
METHODS = (AASIST, WAV2VEC, HYBRID)
ASSETS = {
    AASIST: (AASIST_CHECKPOINT,),
    WAV2VEC: (PROBE, *(f"{ENCODER_DIR}/{name}" for name in ENCODER_FILES)),
    HYBRID: FUSION_FILES,
}


def model_directory() -> Path:
    default = Path(__file__).resolve().parents[1] / "models"
    return Path(os.environ.get("DFA_MODELS_DIR", default)).expanduser().resolve()


def required_models(mode: str) -> tuple[str, ...]:
    if mode == COMPARE or mode == HYBRID:
        return METHODS
    return (mode,)


def missing_assets(directory: Path, mode: str) -> list[str]:
    return list(asset_issues(directory, mode))


def asset_issues(directory: Path, mode: str) -> dict[str, str]:
    issues = {}
    for model in required_models(mode):
        for name in ASSETS[model]:
            try:
                info = (directory / name).stat()
            except FileNotFoundError:
                issues[name] = "fichier absent"
            except OSError as exc:
                issues[name] = f"fichier inaccessible ({exc.strerror})"
            else:
                if not S_ISREG(info.st_mode):
                    issues[name] = "fichier attendu à cet emplacement"
                elif info.st_size == 0:
                    issues[name] = "fichier vide"
    return issues


def asset_signature(directory: Path, model: str) -> tuple[tuple[int, int], ...]:
    return tuple(
        (info.st_size, info.st_mtime_ns)
        for info in ((directory / name).stat() for name in ASSETS[model])
    )
