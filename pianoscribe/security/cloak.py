"""Transcription cloak: a quiet, optimized perturbation that breaks automatic transcription.

Threat model
  Owner     a musician who publishes a recording and does not want its notes extracted.
  Adversary anyone running an automatic transcription model on the published audio,
            possibly after re-recording it (room, noise, phone microphone, compression).
  Goal      the adversary's transcription loses most notes; a human hears the same music.

Method (projected gradient descent, the standard adversarial-example recipe)
  1. Transcribe the original once; the detected notes become the pseudo-labels to erase.
     No ground truth is needed: the musician only has the audio.
  2. Repeat: add the current perturbation, run the model, and push the onset and frame
     probabilities of those notes towards zero (gradient step on the perturbation; the
     loss is -log(1 - p), which keeps pushing until the model is no longer sure).
  3. After every step, project the perturbation under a masking limit: in every
     time-frequency bin it must stay `margin_db` below the music itself (spread over
     neighbouring frequencies, as louder sounds mask nearby quieter ones). Quiet passages
     therefore get almost no perturbation, loud passages hide more.
  4. Robustness ("expectation over transformations"): during optimization the cloaked
     audio is randomly re-recorded with *training* rooms and noises, gain changes and a
     phone band-limit, so the cloak keeps working after such changes. Evaluation uses the
     MAESTRO-Wild *test* rooms and noises, which the cloak never saw.

The masking limit is a simplified psychoacoustic proxy, not a full hearing model; the
thesis checks inaudibility with SNR, the measured limit violations and a listening test.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pianoscribe.data.audio import SAMPLE_RATE

HOP = 160  # model frame hop (100 frames/s)
WINDOW = 10 * SAMPLE_RATE  # the reference model was trained on 10 s segments


# ---------------------------------------------------------------- target models


class ReferenceTarget:
    """Differentiable access to the reference transcription model (note part only)."""

    onset_threshold = 0.3
    frame_threshold = 0.1

    def __init__(self, piano_transcription):
        self.model = piano_transcription.model.note_model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def __call__(self, wave: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(B, samples) -> onset probs, frame probs, each (B, frames, 88)."""
        out = self.model(wave)
        return out["reg_onset_output"], out["frame_output"]


# ---------------------------------------------------------------- masking limit


@dataclass
class Masker:
    """Per-bin amplitude limit for the perturbation, derived from the music itself."""

    limit: torch.Tensor  # (freq, frames) magnitude limit
    n_fft: int = 2048
    hop: int = 512

    @classmethod
    def from_audio(
        cls, x: torch.Tensor, margin_db: float, spread_hz: float = 50.0, n_fft: int = 2048
    ) -> Masker:
        hop = n_fft // 4
        mag = _stft(x, n_fft, hop).abs()
        k = max(1, int(round(spread_hz / (SAMPLE_RATE / n_fft))))
        spread = F.max_pool1d(mag.T[None], kernel_size=2 * k + 1, stride=1, padding=k)[0].T
        return cls(limit=spread * 10 ** (-margin_db / 20), n_fft=n_fft, hop=hop)

    def project(self, delta: torch.Tensor, iters: int = 3) -> torch.Tensor:
        """Scale down every bin of the perturbation that exceeds the limit.

        Resynthesis (iSTFT overlap-add) leaks a little energy back above the limit, so the
        projection is repeated a few times.
        """
        for _ in range(iters):
            d = _stft(delta, self.n_fft, self.hop)
            scale = torch.clamp(self.limit / (d.abs() + 1e-12), max=1.0)
            delta = _istft(d * scale, self.n_fft, self.hop, len(delta))
        return delta

    def excess(self, delta: torch.Tensor) -> float:
        """Share of the perturbation's energy that lies above the masking limit (0 = none)."""
        d = _stft(delta, self.n_fft, self.hop).abs()
        over = torch.clamp(d - self.limit, min=0.0)
        return float((over**2).sum() / ((d**2).sum() + 1e-20))


def _stft(x: torch.Tensor, n_fft: int, hop: int) -> torch.Tensor:
    w = torch.hann_window(n_fft, device=x.device)
    return torch.stft(x, n_fft, hop, window=w, return_complex=True)


def _istft(s: torch.Tensor, n_fft: int, hop: int, length: int) -> torch.Tensor:
    w = torch.hann_window(n_fft, device=s.device)
    return torch.istft(s, n_fft, hop, window=w, length=length)


def snr_db(x: np.ndarray | torch.Tensor, delta: np.ndarray | torch.Tensor) -> float:
    x, delta = np.asarray(x, dtype=np.float64), np.asarray(delta, dtype=np.float64)
    return float(10 * np.log10(np.sum(x**2) / (np.sum(delta**2) + 1e-20)))


# ---------------------------------------------------------------- robustness (EOT)


@dataclass
class Transforms:
    """Random re-recording applied during optimization (training rooms and noises only)."""

    irs: list[torch.Tensor] = field(default_factory=list)
    noises: list[torch.Tensor] = field(default_factory=list)
    p_reverb: float = 0.5
    p_noise: float = 0.5
    p_phone: float = 0.3
    snr_range: tuple[float, float] = (10.0, 30.0)
    gain_db: float = 6.0

    @classmethod
    def from_rirs(cls, rirs_root: Path, max_files: int = 40, seed: int = 0) -> Transforms:
        from pianoscribe.eval import wild

        cat = wild.catalog(rirs_root)
        rng = np.random.default_rng(seed)

        def pick(files):
            files = list(files)
            return [files[i] for i in rng.permutation(len(files))[:max_files]]

        irs = []
        for f in pick(cat["irs"]["train"]):
            ir = wild.load_mono(rirs_root / f)
            ir = ir[int(np.argmax(np.abs(ir))) :][:SAMPLE_RATE]  # direct sound, max 1 s
            irs.append(torch.from_numpy(ir / (np.abs(ir).max() + 1e-12)))
        noises = [
            torch.from_numpy(wild.load_mono(rirs_root / f)) for f in pick(cat["noises"]["train"])
        ]
        return cls(irs=irs, noises=[n for n in noises if len(n) > SAMPLE_RATE])

    def __call__(self, wave: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
        def coin(p):
            return torch.rand((), generator=gen).item() < p

        def randint(n):
            return int(torch.randint(n, (), generator=gen))

        y = wave
        if self.irs and coin(self.p_reverb):
            ir = self.irs[randint(len(self.irs))]
            n = y.shape[-1] + len(ir) - 1
            r = torch.fft.irfft(torch.fft.rfft(y, n) * torch.fft.rfft(ir, n), n)[..., : y.shape[-1]]
            y = r * (_rms(y) / _rms(r))
        if self.noises and coin(self.p_noise):
            noise = self.noises[randint(len(self.noises))]
            if len(noise) < y.shape[-1]:
                noise = noise.repeat(y.shape[-1] // len(noise) + 1)
            start = randint(len(noise) - y.shape[-1] + 1)
            nz = noise[start : start + y.shape[-1]]
            lo, hi = self.snr_range
            snr = lo + (hi - lo) * torch.rand((), generator=gen).item()
            y = y + nz * (_rms(y) / _rms(nz)) / 10 ** (snr / 20)
        if coin(self.p_phone):
            spec = torch.fft.rfft(y)
            freqs = torch.fft.rfftfreq(y.shape[-1], 1 / SAMPLE_RATE)
            y = torch.fft.irfft(spec * ((freqs >= 150) & (freqs <= 7000)), y.shape[-1])
        gain = (2 * torch.rand((), generator=gen).item() - 1) * self.gain_db
        return y * 10 ** (gain / 20)


def _rms(x: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(torch.mean(x**2, dim=-1, keepdim=True) + 1e-12)


# ---------------------------------------------------------------- the cloak


@dataclass
class CloakConfig:
    margin_db: float = 20.0  # perturbation stays this far below the music in every bin
    steps: int = 60
    lr: float = 2e-3
    eot: bool = True
    seed: int = 0


@dataclass
class CloakResult:
    audio: np.ndarray
    delta: np.ndarray
    snr_db: float
    excess: float  # share of perturbation energy above the masking limit
    loss_history: list[float]
    seconds: float


def _windows(n: int, offset: int, win: int = WINDOW) -> list[int]:
    """Window starts covering [0, n), shifted by `offset` so boundaries move every step."""
    return list(range(offset - win if offset else 0, n, win))


def _slice(x: torch.Tensor, start: int, win: int = WINDOW) -> torch.Tensor:
    a, b = max(start, 0), min(start + win, len(x))
    return F.pad(x[a:b], (a - start, start + win - b))


@torch.no_grad()
def pseudo_labels(target, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """What the model hears in the original: (frames, 88) onset and frame masks."""
    n_frames = len(x) // HOP + 1
    on = torch.zeros(n_frames, 88)
    fr = torch.zeros(n_frames, 88)
    for s in _windows(len(x), 0):
        o, f = target(_slice(x, s)[None])
        a = s // HOP
        k = min(WINDOW // HOP, n_frames - a)
        on[a : a + k] = o[0, :k].cpu()
        fr[a : a + k] = f[0, :k].cpu()
    return (on > target.onset_threshold).float(), (fr > target.frame_threshold).float()


def cloak(
    audio: np.ndarray,
    target,
    cfg: CloakConfig | None = None,
    transforms: Transforms | None = None,
) -> CloakResult:
    """Return the cloaked audio for one recording (16 kHz mono float32)."""
    cfg = cfg or CloakConfig()
    t0 = time.perf_counter()
    gen = torch.Generator().manual_seed(cfg.seed)
    x = torch.from_numpy(np.asarray(audio, dtype=np.float32))
    masker = Masker.from_audio(x, cfg.margin_db)
    y_on, y_fr = pseudo_labels(target, x)

    delta = torch.zeros_like(x, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=cfg.lr)
    history = []
    for _ in range(cfg.steps):
        offset = int(torch.randint(WINDOW, (), generator=gen))
        starts = _windows(len(x), offset)
        batch = torch.stack([_slice(x + delta, s) for s in starts])
        if cfg.eot and transforms is not None:
            batch = torch.stack([transforms(b, gen) for b in batch])
        p_on, p_fr = target(batch)

        loss, count = 0.0, 0.0
        for i, s in enumerate(starts):
            a, b = max(s // HOP, 0), min((s + WINDOW) // HOP, y_on.shape[0])
            if b <= a:
                continue
            j = a - s // HOP
            sl = slice(j, j + b - a)
            # -log(1 - p): keeps a strong gradient on notes the model is still sure about,
            # so probabilities are pushed below the detection threshold, not just lowered
            nl_on = -torch.log1p(-p_on[i, sl].clamp(max=1 - 1e-6))
            nl_fr = -torch.log1p(-p_fr[i, sl].clamp(max=1 - 1e-6))
            loss = loss + (nl_on * y_on[a:b]).sum() + (nl_fr * y_fr[a:b]).sum()
            count += float(y_on[a:b].sum() + y_fr[a:b].sum())
        loss = loss / max(count, 1.0)

        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            delta.copy_(masker.project(delta))
        history.append(float(loss.detach()))

    d = delta.detach()
    out = torch.clamp(x + d, -1.0, 1.0)
    d = out - x
    return CloakResult(
        audio=out.numpy().astype(np.float32),
        delta=d.numpy().astype(np.float32),
        snr_db=snr_db(x.numpy(), d.numpy()),
        excess=masker.excess(d),
        loss_history=history,
        seconds=time.perf_counter() - t0,
    )
