import os
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
from streamlit.testing.v1 import AppTest

from dfa.assets import AASIST, ASSETS, COMPARE, ENCODER_FILES, HYBRID, PROBE, WAV2VEC
from dfa.fusion import Fusion
from tests.test_core import tone, wav_bytes

ENTRY = Path(__file__).resolve().parents[1] / "app.py"


class StreamlitTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.enterContext(patch.dict(os.environ, {"DFA_MODELS_DIR": directory.name}))
        self.app = AppTest.from_file(ENTRY, default_timeout=15).run()
        self.assertFalse(self.app.exception)

    def upload(self, name, content):
        self.app.file_uploader[0].set_value((name, content, "audio/wav")).run()
        self.assertFalse(self.app.exception)

    def add_test_files(self, names):
        for name in names:
            path = self.directory / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"fixture")

    def select(self, mode):
        self.app.selectbox(key="method").set_value(mode).run()
        self.assertFalse(self.app.exception)

    def analyze(self):
        button = self.app.button(key="analyze_audio")
        self.assertFalse(button.proto.disabled)
        button.click().run()
        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.error)

    def test_missing_encoder_explains_why_hybrid_and_compare_are_disabled(self):
        self.add_test_files((*ASSETS[AASIST], *ASSETS[HYBRID], PROBE))
        self.upload("short.wav", wav_bytes(tone(8000)))
        key = self.app.session_state["audio_session"]["key"]
        for mode in (WAV2VEC, HYBRID, COMPARE):
            with self.subTest(mode=mode):
                self.select(mode)
                self.assertTrue(self.app.button(key="analyze_audio").proto.disabled)
                warning = self.app.warning[0].value
                self.assertIn("Wav2Vec2", warning)
                self.assertIn("fichier absent", warning)
                for name in ENCODER_FILES:
                    self.assertIn(f"wav2vec2-base/{name}", warning)
                self.assertNotIn(PROBE, warning)
                self.assertEqual(self.app.session_state["audio_session"]["key"], key)
        self.select(AASIST)
        self.assertFalse(self.app.button(key="analyze_audio").proto.disabled)

    def test_switch_reload_and_compare_keep_the_same_audio(self):
        self.add_test_files((*ASSETS[AASIST], *ASSETS[HYBRID], PROBE))
        aasist = Mock()
        wav2vec = Mock()
        aasist.predict.return_value = np.array([0.2])
        wav2vec.predict.return_value = np.array([0.8])
        models = {AASIST: aasist, WAV2VEC: wav2vec, HYBRID: Fusion((-0.52, 0.57))}
        with patch("dfa.models.load_model", side_effect=lambda name, _: models[name]):
            self.upload("short.wav", wav_bytes(tone(8000)))
            signature = self.app.session_state["audio_session"]["key"]
            self.select(AASIST)
            self.analyze()
            self.select(WAV2VEC)
            self.assertTrue(self.app.button(key="analyze_audio").proto.disabled)

            self.add_test_files(ASSETS[WAV2VEC][1:])
            self.app.run()
            self.assertEqual(self.app.selectbox(key="method").value, WAV2VEC)
            self.analyze()
            self.analyze()
            self.assertEqual((aasist.predict.call_count, wav2vec.predict.call_count), (1, 2))

            self.select(HYBRID)
            self.analyze()
            self.assertEqual((aasist.predict.call_count, wav2vec.predict.call_count), (1, 2))
            self.select(COMPARE)
            self.assertEqual(sum(m.label == "Verdict" for m in self.app.metric), 3)
            self.analyze()
            self.assertEqual((aasist.predict.call_count, wav2vec.predict.call_count), (2, 3))
            self.assertEqual(sum(m.label == "Verdict" for m in self.app.metric), 3)

            self.select(AASIST)
            self.analyze()
            self.assertEqual((aasist.predict.call_count, wav2vec.predict.call_count), (3, 3))
            self.select(COMPARE)
            self.assertFalse(any(m.label == "Verdict" for m in self.app.metric))
            self.analyze()
            self.assertEqual((aasist.predict.call_count, wav2vec.predict.call_count), (3, 3))
            self.assertEqual(self.app.session_state["audio_session"]["key"], signature)
            self.assertEqual(len(self.app.get("audio")), 1)

    def test_invalid_artifact_explains_load_error_without_discarding_audio(self):
        self.add_test_files(ASSETS[WAV2VEC])
        self.upload("short.wav", wav_bytes(tone(8000)))
        self.select(WAV2VEC)
        path = self.directory / ASSETS[WAV2VEC][-1]
        path.write_bytes(b"")
        self.app.run()
        self.assertIn("fichier vide", self.app.warning[0].value)
        self.assertTrue(self.app.button(key="analyze_audio").proto.disabled)
        path.write_bytes(b"invalid")
        with patch("dfa.models.load_model", side_effect=ValueError("poids illisibles")):
            self.app.run()
            self.app.button(key="analyze_audio").click().run()
        self.assertIn("Wav2Vec2 indisponible au chargement", self.app.error[0].value)
        self.assertIn("poids illisibles", self.app.error[0].value)
        self.assertEqual(len(self.app.get("audio")), 1)

    def test_science_can_be_viewed_without_models(self):
        self.app.radio[0].set_value("Résultats scientifiques").run()
        self.assertFalse(self.app.exception)
        self.assertEqual(
            [metric.value for metric in self.app.metric], ["99,0 %", "49,0 %", "52,5 %"]
        )
        self.assertEqual(len(self.app.get("plotly_chart")), 1)

    def test_short_upload_shows_audio_and_two_plots_with_detection_disabled(self):
        self.upload("short.wav", wav_bytes(tone(8000)))
        self.assertFalse(self.app.error)
        self.assertEqual(self.app.metric[3].value, "1")
        self.assertEqual(len(self.app.get("audio")), 1)
        self.assertEqual(len(self.app.get("plotly_chart")), 2)
        self.assertTrue(self.app.button[0].proto.disabled)
        self.app.file_uploader[0].set_value(None).run()
        self.assertFalse(self.app.exception)
        self.assertNotIn("audio_session", self.app.session_state)

    def test_invalid_upload_reports_error_and_silence_has_no_verdict(self):
        self.upload("invalid.wav", b"invalid audio")
        self.assertTrue(self.app.error)
        self.assertFalse(self.app.button)
        self.upload("silent.wav", wav_bytes(np.zeros(8000)))
        self.assertFalse(self.app.error)
        self.assertTrue(self.app.warning)
        self.assertTrue(self.app.button[0].proto.disabled)
        self.assertFalse(any(metric.label == "Verdict" for metric in self.app.metric))

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg requis")
    def test_robustness_preview_works_without_models(self):
        self.upload("short.wav", wav_bytes(tone(8000)))
        self.app.radio[0].set_value("Robustesse").run()
        self.assertFalse(self.app.exception)
        preview = next(
            button for button in self.app.button if button.label == "Préparer l’écoute"
        )
        preview.click().run()
        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.error)
        self.assertEqual(len(self.app.get("audio")), 3)
