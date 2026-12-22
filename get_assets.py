"""Install the four project files and explicitly fetch other requested assets."""

import argparse
import hashlib
import os
import tempfile
from pathlib import Path
from zipfile import ZipFile

from dfa.assets import (
    AASIST_CHECKPOINT,
    AASIST_SHA256_PREFIX,
    ENCODER_DIR,
    ENCODER_FILES,
    ENCODER_ID,
    ENCODER_REVISION,
    FUSION_FILES,
    PROBE,
    model_directory,
)
from dfa.fusion import Fusion

PROJECT_FILES = {
    AASIST_CHECKPOINT: 8_000_000,
    PROBE: 300_000,
    **dict.fromkeys(FUSION_FILES, 16_384),
}
REFERENCE_REPO = "modulate/svd-eval-in-the-wild"
REFERENCE_REVISION = "07b416f19f8f69a9ce05f8d43d0420d2c1f4bc22"
REFERENCE_LIST = Path(__file__).resolve().parent / "tests" / "reference_scores.csv"
REFERENCE_DIR = Path(__file__).resolve().parent / "reference_audio"


def install_bundle(bundle: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with ZipFile(bundle) as archive, tempfile.TemporaryDirectory(
        dir=destination
    ) as temp:
        entries = {item.filename: item for item in archive.infolist()}
        if set(entries) != set(PROJECT_FILES) or len(archive.infolist()) != len(
            PROJECT_FILES
        ):
            raise ValueError(
                "Le ZIP doit contenir exactement les quatre artefacts du notebook Colab."
            )
        staged = Path(temp)
        for name, byte_limit in PROJECT_FILES.items():
            if not 0 < entries[name].file_size <= byte_limit:
                raise ValueError(f"Taille inattendue pour {name}.")
            (staged / name).write_bytes(archive.read(entries[name]))
        digest = hashlib.sha256((staged / AASIST_CHECKPOINT).read_bytes()).hexdigest()
        if not digest.startswith(AASIST_SHA256_PREFIX):
            raise ValueError(
                "Le checkpoint AASIST ne correspond pas à celui de l’étape 11."
            )
        Fusion.load(staged)
        for name in PROJECT_FILES:
            target = destination / name
            if target.exists() and target.read_bytes() != (staged / name).read_bytes():
                raise ValueError(
                    f"{target} existe avec un contenu différent. Utilisez un dossier séparé."
                )
        for name in PROJECT_FILES:
            (staged / name).replace(destination / name)


def download_encoder(destination: Path) -> None:
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import hf_hub_download

    for name in ENCODER_FILES:
        hf_hub_download(
            repo_id=ENCODER_ID,
            revision=ENCODER_REVISION,
            filename=name,
            local_dir=destination / ENCODER_DIR,
            token=False,
        )


def download_references(destination: Path) -> None:
    import csv

    from huggingface_hub import hf_hub_download

    with REFERENCE_LIST.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            hf_hub_download(
                repo_id=REFERENCE_REPO,
                repo_type="dataset",
                revision=REFERENCE_REVISION,
                filename=f"audio/{row['file']}",
                local_dir=destination,
                token=False,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, help="ZIP créé avec le notebook Colab")
    parser.add_argument(
        "--encoder",
        action="store_true",
        help="Télécharge uniquement l’encodeur Wav2Vec2",
    )
    parser.add_argument(
        "--references", action="store_true", help="Télécharge trois WAV de référence"
    )
    parser.add_argument("--models-dir", type=Path, default=model_directory())
    parser.add_argument("--reference-dir", type=Path, default=REFERENCE_DIR)
    args = parser.parse_args()
    if not (args.bundle or args.encoder or args.references):
        parser.error("Indiquez --bundle, --encoder ou --references.")
    if args.bundle:
        install_bundle(args.bundle, args.models_dir)
        print(f"Quatre artefacts installés dans {args.models_dir}")
    if args.encoder:
        download_encoder(args.models_dir)
        print(f"Encodeur installé dans {args.models_dir / ENCODER_DIR}")
    if args.references:
        download_references(args.reference_dir)
        print(
            f"Trois audios de référence installés dans {args.reference_dir / 'audio'}"
        )


if __name__ == "__main__":
    main()
