"""Audio decoding and the fixed inference windows from notebook 11."""

import io
import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

SAMPLE_RATE = 16_000
WINDOW_SECONDS = 4
WINDOW_SAMPLES = SAMPLE_RATE * WINDOW_SECONDS
MAX_SECONDS = 120
MAX_BYTES = 32 * 1024**2
MAX_DECODED_SAMPLES = 32_000_000
FORMAT_MIME = {"wav": "audio/wav", "mp3": "audio/mpeg", "flac": "audio/flac"}


class AudioError(ValueError):
    """Audio that cannot be analyzed or converted."""


@dataclass(frozen=True)
class Audio:
    signal: np.ndarray
    sample_rate_original: int
    channels: int
    duration: float
    format: str

    @property
    def silent(self) -> bool:
        return np.max(np.abs(self.signal)) <= 1e-6


@dataclass(frozen=True)
class Window:
    start: int
    valid_samples: int
    signal: np.ndarray

    @property
    def span(self) -> tuple[float, float]:
        return self.start / SAMPLE_RATE, (self.start + self.valid_samples) / SAMPLE_RATE


def _media(command: list[str], raw: bytes, error: str) -> bytes:
    try:
        return subprocess.run(
            command, input=raw, capture_output=True, check=True, timeout=18
        ).stdout
    except FileNotFoundError as exc:
        raise AudioError("Installez FFmpeg et FFprobe pour cette opération.") from exc
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise AudioError(error) from exc


def _decode_with_ffmpeg(raw: bytes) -> tuple[np.ndarray, int, int, str]:
    bad_audio = "Le contenu du fichier audio est illisible."
    probe = _media(
        [
            "ffprobe",
            "-v",
            "error",
            "-protocol_whitelist",
            "pipe",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=sample_rate,channels:format=format_name",
            "-of",
            "json",
            "pipe:0",
        ],
        raw,
        bad_audio,
    )
    try:
        metadata = json.loads(probe)
        stream = metadata["streams"][0]
        rate, channels = int(stream["sample_rate"]), int(stream["channels"])
        file_format = metadata["format"]["format_name"].lower()
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise AudioError(bad_audio) from exc
    _validate_metadata(rate, channels, file_format)
    decode_seconds = min(MAX_SECONDS, MAX_DECODED_SAMPLES / (rate * channels))
    # Keep the original channels until the same float32 mean as notebook 11.
    decoded = _media(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-protocol_whitelist",
            "pipe",
            "-i",
            "pipe:0",
            "-map",
            "0:a:0",
            "-t",
            str(decode_seconds + 0.1),
            "-f",
            "f32le",
            "pipe:1",
        ],
        raw,
        bad_audio,
    )
    return (
        np.frombuffer(decoded, dtype="<f4").reshape(-1, channels),
        rate,
        channels,
        file_format,
    )


def _validate_metadata(rate: int, channels: int, file_format: str) -> None:
    if file_format not in FORMAT_MIME:
        raise AudioError("Formats audio acceptés : WAV, MP3 et FLAC.")
    if not (1 <= channels <= 8 and 1000 <= rate <= 192_000):
        raise AudioError(
            "Fréquence ou nombre de canaux hors des limites prises en charge."
        )


def _validate_length(frames: int, rate: int, channels: int) -> None:
    if frames > rate * MAX_SECONDS:
        raise AudioError(f"Durée maximale prise en charge : {MAX_SECONDS} s.")
    if frames * channels > MAX_DECODED_SAMPLES:
        raise AudioError(
            "Le signal décompressé est trop volumineux pour l’analyse locale."
        )


def decode_audio(raw: bytes, filename: str) -> Audio:
    suffix = Path(filename).suffix.lower().lstrip(".")
    if suffix not in FORMAT_MIME:
        raise AudioError("Choisissez un fichier WAV, MP3 ou FLAC.")
    if not raw or len(raw) > MAX_BYTES:
        raise AudioError("Le fichier doit peser entre 1 octet et 32 Mio.")

    try:
        import soundfile as sf
    except ImportError:
        data, rate, channels, file_format = _decode_with_ffmpeg(raw)
    else:
        try:
            with sf.SoundFile(io.BytesIO(raw)) as source:
                rate, channels = source.samplerate, source.channels
                file_format = source.format.lower()
                if file_format == "wavex":
                    file_format = "wav"
                _validate_metadata(rate, channels, file_format)
                _validate_length(source.frames, rate, channels)
                limit = min(rate * MAX_SECONDS, MAX_DECODED_SAMPLES // channels)
                data = source.read(limit + 1, dtype="float32", always_2d=True)
        except (sf.LibsndfileError, OSError):
            data, rate, channels, file_format = _decode_with_ffmpeg(raw)

    if file_format != suffix:
        raise AudioError("L’extension du fichier diffère du format audio détecté.")
    frames = len(data)
    if not frames:
        raise AudioError("Le signal audio est vide.")
    _validate_length(frames, rate, channels)
    mono = data.mean(axis=1, dtype=np.float32)
    if not np.isfinite(mono).all():
        raise AudioError("Le signal contient des amplitudes non finies.")
    if rate != SAMPLE_RATE:
        divisor = math.gcd(rate, SAMPLE_RATE)
        mono = resample_poly(mono, SAMPLE_RATE // divisor, rate // divisor).astype(
            np.float32
        )
    return Audio(mono, rate, channels, frames / rate, file_format)


def windows_4s(signal: np.ndarray) -> tuple[Window, ...]:
    if not len(signal):
        raise AudioError("Le signal audio est vide.")
    if len(signal) < WINDOW_SAMPLES:
        padded = np.pad(signal, (0, WINDOW_SAMPLES - len(signal))).astype(np.float32)
        return (Window(0, len(signal), padded),)
    starts = np.unique(
        np.rint(np.linspace(0, len(signal) - WINDOW_SAMPLES, 3)).astype(int)
    )
    return tuple(
        Window(int(start), WINDOW_SAMPLES, signal[start : start + WINDOW_SAMPLES])
        for start in starts
    )


def white_noise(wave: np.ndarray, seed: int) -> np.ndarray:
    """Notebook 08's 20 dB white-noise transform without level normalization."""
    noise = np.random.default_rng(seed).normal(size=wave.shape).astype(np.float32)
    signal_rms = np.sqrt(np.mean(wave.astype(np.float64) ** 2))
    noise_rms = np.sqrt(np.mean(noise.astype(np.float64) ** 2))
    return (wave + noise * signal_rms / max(1e-8, 10 * noise_rms)).astype(np.float32)


def mp3_roundtrip(wave: np.ndarray) -> np.ndarray:
    """Notebook 11's FFmpeg settings and post-decode trimming."""
    base = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
    encoded = _media(
        [
            *base,
            "-f",
            "f32le",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-i",
            "pipe:0",
            "-codec:a",
            "libmp3lame",
            "-b:a",
            "64k",
            "-f",
            "mp3",
            "pipe:1",
        ],
        wave.astype("<f4", copy=False).tobytes(),
        "L’encodage MP3 a échoué. Vérifiez que FFmpeg inclut libmp3lame.",
    )
    decoded = _media(
        [
            *base,
            "-f",
            "mp3",
            "-i",
            "pipe:0",
            "-f",
            "f32le",
            "-ar",
            "16000",
            "-ac",
            "1",
            "pipe:1",
        ],
        encoded,
        "Le décodage MP3 de la variante a échoué.",
    )
    signal = np.frombuffer(decoded, dtype="<f4")
    return np.pad(signal, (0, max(0, len(wave) - len(signal))))[: len(wave)]
