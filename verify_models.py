"""Verify real artifact loading, compare archived scores and benchmark warm CPU inference."""

import argparse
import csv
import math
import pickle
import shutil
from pathlib import Path
from statistics import median
from time import perf_counter

from dfa.assets import (
    AASIST,
    COMPARE,
    HYBRID,
    METHODS,
    WAV2VEC,
    missing_assets,
    model_directory,
)
from dfa.audio import decode_audio, windows_4s
from dfa.fusion import verdict
from dfa.inference import MP3, NOISE, ORIGINAL, analyze
from dfa.models import load_model
from get_assets import REFERENCE_DIR, REFERENCE_LIST

REFERENCE_COLUMNS = {
    AASIST: "p_aasist",
    WAV2VEC: "p_ssl",
    HYBRID: "p_fusion_adaptative",
}


def verify(directory: Path, references: Path, tolerance: float, repeats: int) -> int:
    missing = missing_assets(directory, COMPARE)
    if missing:
        print(f"Artefacts manquants dans {directory}")
        for name in missing:
            print(f"  - {name}")
        return 2

    if not shutil.which("ffmpeg"):
        print("FFmpeg est requis pour vérifier la compression MP3.")
        return 2

    import torch

    if torch.version.cuda is not None:
        print("Installez les distributions PyTorch CPU de la procédure README.")
        return 2

    resources = {}
    print(f"PyTorch {torch.__version__} · inférence float32 sur CPU")
    for name in METHODS:
        start = perf_counter()
        resources[name] = load_model(name, directory)
        print(f"  {name} chargé en {(perf_counter() - start) * 1000:.0f} ms")

    with REFERENCE_LIST.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    audio_paths = [references / "audio" / row["file"] for row in rows]
    if not all(path.is_file() for path in audio_paths):
        print(
            "Chargement réussi. Concordance et chronométrage en attente des trois fichiers WAV."
        )
        return 2

    failed = False
    print(
        f"Comparaison avec l’export 11, tolérance absolue {tolerance:.3f}, verdict identique requis"
    )
    for row, path in zip(rows, audio_paths):
        audio = decode_audio(path.read_bytes(), path.name)
        windows = windows_4s(audio.signal)
        if (
            len(windows) != int(row["n_windows"])
            or abs(audio.duration - float(row["duration_s"])) > 0.001
        ):
            print(f"  {path.name} : durée ou fenêtres incompatibles")
            failed = True
            continue
        result = analyze(windows, COMPARE, ORIGINAL, resources.__getitem__)
        print(f"  {path.name} · {len(windows)} fenêtre(s)")
        for name, column in REFERENCE_COLUMNS.items():
            actual = result.predictions[name].score
            expected = float(row[column])
            difference = abs(actual - expected)
            passed = difference <= tolerance and verdict(actual) == verdict(expected)
            print(
                f"    {name:<14} CPU={actual:.6f}  réf.={expected:.6f}"
                f"  écart={difference:.6f}  {'OK' if passed else 'ÉCHEC'}"
            )
            failed |= not passed

    # Select the reference with the most windows to exercise the slower path.
    path = audio_paths[
        max(range(len(rows)), key=lambda index: int(rows[index]["n_windows"]))
    ]
    audio = decode_audio(path.read_bytes(), path.name)
    windows = windows_4s(audio.signal)
    analyze(windows, COMPARE, ORIGINAL, resources.__getitem__)
    print(
        f"Temps CPU à chaud ({path.name}, {len(windows)} fenêtre(s), {repeats} répétitions)"
    )
    trials = [
        analyze(windows, COMPARE, ORIGINAL, resources.__getitem__)
        for _ in range(repeats)
    ]
    for name in METHODS:
        times = [trial.predictions[name].inference_ms for trial in trials]
        print(f"  {name:<14} médiane {median(times):.1f} ms · min {min(times):.1f} ms")
    for condition in (NOISE, MP3):
        trial = analyze(windows, COMPARE, condition, resources.__getitem__)
        print(f"  {condition:<23} préparation {trial.preparation_ms:.1f} ms")
    return int(failed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=model_directory())
    parser.add_argument("--reference-dir", type=Path, default=REFERENCE_DIR)
    parser.add_argument("--tolerance", type=float, default=0.03)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if (
        args.repeats < 1
        or not math.isfinite(args.tolerance)
        or not 0 <= args.tolerance <= 1
    ):
        parser.error(
            "Utilisez au moins une répétition et une tolérance comprise entre 0 et 1."
        )
    try:
        status = verify(
            args.models_dir, args.reference_dir, args.tolerance, args.repeats
        )
    except (
        OSError,
        ValueError,
        RuntimeError,
        AttributeError,
        KeyError,
        ImportError,
        EOFError,
        pickle.UnpicklingError,
    ) as exc:
        print(f"Vérification interrompue. {exc}")
        status = 2
    raise SystemExit(status)


if __name__ == "__main__":
    main()
