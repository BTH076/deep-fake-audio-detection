import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch CPU requis")
class LogMelTests(unittest.TestCase):
    def test_padded_silence_has_finite_zero_features(self):
        import torch

        from dfa.logmel import AasistLogMel

        result = AasistLogMel()(torch.zeros((2, 64000)))
        self.assertEqual(result.shape, (2, 1, 80, 192))
        torch.testing.assert_close(result, torch.zeros_like(result))

    @unittest.skipUnless(importlib.util.find_spec("torchaudio"), "Comparaison facultative avec torchaudio")
    def test_matches_notebook_torchaudio_transform(self):
        import torch
        import torchaudio

        from dfa.logmel import AasistLogMel

        generator = torch.Generator().manual_seed(42)
        waves = torch.randn((3, 64000), generator=generator)
        waves[1] *= 1e-5
        waves[2, 16000:] = 0
        mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=16000, n_fft=512, hop_length=160, win_length=400,
            n_mels=80, f_min=20, f_max=7600, power=2,
        )
        expected = torchaudio.transforms.AmplitudeToDB(stype="power", top_db=80)(mel(waves))
        expected = (expected - expected.mean(dim=(1, 2), keepdim=True)) / (
            expected.std(dim=(1, 2), keepdim=True) + 1e-6
        )
        expected = torch.nn.functional.adaptive_avg_pool2d(expected.unsqueeze(1), (80, 192))
        torch.testing.assert_close(AasistLogMel()(waves), expected)
