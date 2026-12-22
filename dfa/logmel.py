"""Fixed AASIST log-Mel transform from notebook 11, using PyTorch CPU."""

import math

import torch
from torch.nn import functional as F

from .audio import SAMPLE_RATE

FFT_SIZE = 512
MEL_BANDS = 80
WINDOW_LENGTH = 400
HOP_LENGTH = 160


class AasistLogMel:
    def __init__(self) -> None:
        self.window = torch.hann_window(WINDOW_LENGTH, dtype=torch.float32)
        bounds = [2595 * math.log10(1 + hz / 700) for hz in (20, 7600)]
        mel_points = torch.linspace(*bounds, MEL_BANDS + 2, dtype=torch.float32)
        edges = 700 * (10 ** (mel_points / 2595) - 1)
        frequencies = torch.linspace(
            0, SAMPLE_RATE // 2, FFT_SIZE // 2 + 1, dtype=torch.float32
        ).unsqueeze(1)
        widths = edges.diff()
        rising = (frequencies - edges[:-2]) / widths[:-1]
        falling = (edges[2:] - frequencies) / widths[1:]
        self.filters = torch.minimum(rising, falling).clamp_min(0)

    def __call__(self, waves: torch.Tensor) -> torch.Tensor:
        spectrum = torch.stft(
            waves,
            n_fft=FFT_SIZE,
            hop_length=HOP_LENGTH,
            win_length=WINDOW_LENGTH,
            window=self.window,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )
        power = spectrum.abs().square()
        mel = (power.transpose(1, 2) @ self.filters).transpose(1, 2)
        db = 10 * mel.clamp_min(1e-10).log10()
        # The notebook's 3-D input shares one 80 dB floor across its windows.
        db = torch.maximum(db, db.amax() - 80)
        normalized = (db - db.mean(dim=(1, 2), keepdim=True)) / (
            db.std(dim=(1, 2), keepdim=True) + 1e-6
        )
        return F.adaptive_avg_pool2d(normalized.unsqueeze(1), (MEL_BANDS, 192))
