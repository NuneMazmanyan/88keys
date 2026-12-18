import numpy as np
import torch

from pianoscribe.data.audio import SAMPLE_RATE
from pianoscribe.security.cloak import (
    HOP,
    CloakConfig,
    Masker,
    Transforms,
    _slice,
    _windows,
    cloak,
    snr_db,
)


def _tone(seconds=3.0, f=440.0):
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return (0.3 * np.sin(2 * np.pi * f * t)).astype(np.float32)


class ToyTarget:
    """Differentiable stand-in: 'hears' a note in every frame with energy near 440 Hz."""

    onset_threshold = 0.3
    frame_threshold = 0.1

    def __call__(self, wave):
        frames = wave.unfold(-1, 400, HOP)  # (B, T, 400)
        spec = torch.fft.rfft(frames * torch.hann_window(400), dim=-1).abs()
        band = spec[..., 10:13].mean(-1)  # ~400-480 Hz; about 30 for the clean tone
        p = torch.sigmoid(band / 5.0 - 3.0)[..., None].repeat(1, 1, 88)
        p = F_pad_frames(p, wave.shape[-1] // HOP + 1)
        return p, p


def F_pad_frames(p, n):
    return torch.nn.functional.pad(p, (0, 0, 0, n - p.shape[1]))


def test_windows_cover_signal_for_any_offset():
    n = 25 * SAMPLE_RATE
    for offset in (0, 1, 12345, 10 * SAMPLE_RATE - 1):
        starts = _windows(n, offset)
        covered = np.zeros(n, bool)
        for s in starts:
            covered[max(s, 0) : s + 10 * SAMPLE_RATE] = True
        assert covered.all()


def test_slice_pads_outside_signal():
    x = torch.arange(10, dtype=torch.float32)
    assert _slice(x, -3, 6).tolist() == [0, 0, 0, 0, 1, 2]
    assert _slice(x, 7, 6).tolist() == [7, 8, 9, 0, 0, 0]


def test_masker_keeps_perturbation_under_music():
    x = torch.from_numpy(_tone())
    masker = Masker.from_audio(x, margin_db=20)
    delta = masker.project(torch.randn_like(x) * 0.5)
    assert masker.excess(delta) < 0.05  # iSTFT overlap makes the bound approximate
    assert snr_db(x.numpy(), delta.numpy()) > 10  # limit applies per bin, across ~13 bins


def test_cloak_reduces_what_the_model_hears():
    x = _tone()
    res = cloak(x, ToyTarget(), CloakConfig(margin_db=6, steps=30, lr=1e-2, eot=False))
    assert res.loss_history[-1] < res.loss_history[0]
    assert res.audio.shape == x.shape and np.abs(res.audio).max() <= 1.0
    assert res.snr_db > 3


def test_transforms_keep_shape():
    t = Transforms(irs=[torch.tensor([1.0, 0.0, 0.3])], noises=[torch.randn(2 * SAMPLE_RATE)])
    y = t(torch.randn(2, SAMPLE_RATE), torch.Generator().manual_seed(0))
    assert y.shape == (2, SAMPLE_RATE) and torch.isfinite(y).all()
