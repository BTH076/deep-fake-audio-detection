import csv
import io
import json
import math
import shutil
import subprocess
import unittest
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from dfa.assets import (
    AASIST,
    AASIST_CHECKPOINT,
    COMPARE,
    HYBRID,
    WAV2VEC,
    missing_assets,
)
from dfa.audio import (
    AudioError,
    SAMPLE_RATE,
    WINDOW_SAMPLES,
    decode_audio,
    mp3_roundtrip,
    windows_4s,
)
from dfa.fusion import Fusion, verdict
from dfa.inference import (
    NOISE,
    ORIGINAL,
    Analysis,
    Prediction,
    analyze,
    condition_audio,
)

THETA = (-0.5217421307056169, 0.5741534368831991)
REFERENCE_SCORES = Path(__file__).with_name("reference_scores.csv")


def tone(samples: int, rate: int = SAMPLE_RATE) -> np.ndarray:
    time = np.arange(samples) / rate
    return (0.4 * np.sin(2 * np.pi * 440 * time)).astype("float32")


def wav_bytes(samples: np.ndarray, rate: int = SAMPLE_RATE, channels: int = 1) -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as file:
        file.setparams((channels, 2, rate, 0, "NONE", "not compressed"))
        file.writeframes((samples * 32767).astype("<i2").tobytes())
    return output.getvalue()


class AudioTests(unittest.TestCase):
    def test_invalid_wav(self):
        with self.assertRaises(AudioError):
            decode_audio(b"not a WAV", "invalid.wav")

    def test_empty_and_silent(self):
        with self.assertRaises(AudioError):
            decode_audio(b"", "empty.wav")
        audio = decode_audio(wav_bytes(np.zeros(1600)), "silence.wav")
        self.assertTrue(audio.silent)

    def test_short_stereo_resampling_and_right_padding(self):
        rate = 22_050
        left = tone(rate, rate)
        stereo = np.column_stack((left, left * 0.5))
        audio = decode_audio(wav_bytes(stereo, rate, 2), "short.wav")
        self.assertEqual(
            (audio.sample_rate_original, audio.channels, audio.duration), (rate, 2, 1.0)
        )
        self.assertEqual(len(audio.signal), SAMPLE_RATE)
        self.assertFalse(audio.silent)
        (window,) = windows_4s(audio.signal)
        self.assertEqual(window.span, (0.0, 1.0))
        self.assertEqual(window.signal.shape, (WINDOW_SAMPLES,))
        np.testing.assert_array_equal(window.signal[SAMPLE_RATE:], 0)

    def test_three_starts_and_exact_length(self):
        self.assertEqual(len(windows_4s(tone(WINDOW_SAMPLES))), 1)
        self.assertEqual(
            [w.start for w in windows_4s(tone(10 * SAMPLE_RATE))],
            [0, 3 * SAMPLE_RATE, 6 * SAMPLE_RATE],
        )

    def test_noise_is_reproducible_and_reaches_20_db(self):
        windows = windows_4s(tone(WINDOW_SAMPLES))
        original = condition_audio(windows, ORIGINAL)
        noise = condition_audio(windows, NOISE)
        snr = 20 * math.log10(
            np.linalg.norm(original) / np.linalg.norm(noise - original)
        )
        self.assertAlmostEqual(snr, 20.0, places=4)
        np.testing.assert_array_equal(noise, condition_audio(windows, NOISE))

    @unittest.skipUnless(
        shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg requis"
    )
    def test_mp3_roundtrip_preserves_window_length(self):
        audio = tone(WINDOW_SAMPLES)
        compressed = mp3_roundtrip(audio)
        self.assertEqual(compressed.shape, audio.shape)
        self.assertTrue(np.isfinite(compressed).all())
        self.assertFalse(np.array_equal(compressed, audio))

    @unittest.skipUnless(
        shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg requis"
    )
    def test_mp3_and_flac_import(self):
        source = wav_bytes(tone(SAMPLE_RATE))
        for extension, codec in (("mp3", "libmp3lame"), ("flac", "flac")):
            with self.subTest(extension=extension):
                encoded = subprocess.run(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-f",
                        "wav",
                        "-i",
                        "pipe:0",
                        "-c:a",
                        codec,
                        "-f",
                        extension,
                        "pipe:1",
                    ],
                    input=source,
                    capture_output=True,
                    check=True,
                    timeout=10,
                ).stdout
                audio = decode_audio(encoded, f"source.{extension}")
                self.assertEqual(audio.format, extension)
                self.assertEqual(audio.sample_rate_original, SAMPLE_RATE)
                self.assertAlmostEqual(audio.duration, 1.0, delta=0.15)
                self.assertFalse(audio.silent)


class IntegrationTests(unittest.TestCase):
    def test_model_selection_only_requires_the_selected_branch(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            self.assertEqual(missing_assets(path, AASIST), [AASIST_CHECKPOINT])
            self.assertEqual(len(missing_assets(path, COMPARE)), 7)

    def test_frozen_configs_must_agree(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "10_gate.json").write_text(json.dumps({"theta": THETA}))
            selection = path / "10_frozen_selection.json"
            selection.write_text(
                json.dumps({"strategy": "Fusion adaptative", "gate_theta": THETA})
            )
            self.assertEqual(Fusion.load(path).theta, THETA)
            selection.write_text(
                json.dumps({"strategy": "Fusion adaptative", "gate_theta": [0, 0]})
            )
            with self.assertRaises(ValueError):
                Fusion.load(path)

    def test_fusion_reproduces_archived_scores_without_reloading_branches(self):
        fusion = Fusion(THETA)

        def load(name):
            self.assertEqual(name, HYBRID)
            return fusion

        with REFERENCE_SCORES.open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                with self.subTest(row=row["file"]):
                    a, s = float(row["p_aasist"]), float(row["p_ssl"])
                    prior = Analysis(
                        0.0, {AASIST: Prediction(a, 0), WAV2VEC: Prediction(s, 0)}
                    )
                    result = analyze((), COMPARE, ORIGINAL, load, prior)
                    self.assertAlmostEqual(
                        result.predictions[HYBRID].score,
                        float(row["p_fusion_adaptative"]),
                        places=12,
                    )
                    self.assertIs(result.predictions[AASIST], prior.predictions[AASIST])
                    self.assertIs(
                        result.predictions[WAV2VEC], prior.predictions[WAV2VEC]
                    )
        self.assertEqual(verdict(0.5), "Fake")
