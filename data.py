"""Audio loading and fixed-size feature extraction."""
from dataclasses import dataclass
from pathlib import Path
from typing import Union

import torch
import torchaudio

PathLike = Union[str, Path]


@dataclass
class AudioFeatures:
    waveform: torch.Tensor
    mel: torch.Tensor
    cqt: torch.Tensor
    mfcc: torch.Tensor
    sample_rate: int
    duration_seconds: float


class AudioProcessor:
    def __init__(self, sample_rate=22050, max_seconds=60.0, n_fft=1024,
                 hop_length=512, n_mels=80, n_mfcc=40, n_cqt=84,
                 device="cpu"):
        self.sample_rate = sample_rate
        self.max_seconds = max_seconds
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.n_mfcc = n_mfcc
        self.n_cqt = n_cqt
        self.device = torch.device(device)
        self.num_samples = int(round(sample_rate * max_seconds))
        self.num_frames = self.num_samples // hop_length + 1
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate, n_fft=n_fft, hop_length=hop_length,
            n_mels=n_mels, power=2.0, center=True)
        self.mfcc_transform = torchaudio.transforms.MFCC(
            sample_rate=sample_rate, n_mfcc=n_mfcc,
            melkwargs={"n_fft": n_fft, "hop_length": hop_length,
                       "n_mels": n_mels, "power": 2.0, "center": True})

    def fit_frames(self, value):
        value = value[..., :self.num_frames]
        if value.shape[-1] < self.num_frames:
            value = torch.nn.functional.pad(value,
                (0, self.num_frames - value.shape[-1]))
        return value

    def load(self, path: PathLike):
        waveform, source_rate = torchaudio.load(str(path))
        if waveform.numel() == 0:
            raise ValueError(f"Audio file is empty: {path}")
        waveform = waveform.mean(dim=0, keepdim=True)
        if source_rate != self.sample_rate:
            waveform = torchaudio.functional.resample(
                waveform, source_rate, self.sample_rate)
        input_duration = waveform.shape[-1] / self.sample_rate
        waveform = waveform[:, :self.num_samples]
        if waveform.shape[-1] < self.num_samples:
            waveform = torch.nn.functional.pad(
                waveform, (0, self.num_samples - waveform.shape[-1]))
        peak = waveform.abs().amax()
        if peak > 1e-8:
            waveform = waveform / peak

        mel_power = self.fit_frames(self.mel_transform(waveform))
        mel_db = 10 * torch.log10(mel_power.clamp_min(1e-8))
        mel = ((mel_db + 80) / 80).clamp(0, 1)
        mfcc = self.fit_frames(self.mfcc_transform(waveform))
        cqt = self.compute_cqt(waveform)
        return AudioFeatures(waveform=waveform.to(self.device),
                             mel=mel.to(self.device), cqt=cqt.to(self.device),
                             mfcc=mfcc.to(self.device), sample_rate=self.sample_rate,
                             duration_seconds=min(input_duration, self.max_seconds))

    def compute_cqt(self, waveform):
        signal = waveform[0].detach().cpu().numpy()
        try:
            import librosa
            result = librosa.cqt(signal, sr=self.sample_rate,
                                 hop_length=self.hop_length,
                                 fmin=librosa.note_to_hz("C1"),
                                 n_bins=self.n_cqt, bins_per_octave=12)
            result = torch.from_numpy(abs(result).astype("float32"))
            result = torch.log1p(result)
        except Exception:
            stft = torch.stft(torch.from_numpy(signal), n_fft=self.n_fft,
                              hop_length=self.hop_length, center=True,
                              return_complex=True).abs()
            freqs = torch.linspace(0, self.sample_rate / 2, stft.shape[0])
            low = max(32.7, self.sample_rate / self.n_fft)
            targets = torch.logspace(torch.log10(torch.tensor(low)),
                                     torch.log10(torch.tensor(self.sample_rate / 2)),
                                     self.n_cqt)
            indices = torch.searchsorted(freqs, targets).clamp(0, stft.shape[0] - 1)
            result = torch.log1p(stft[indices])
        return self.fit_frames(result.unsqueeze(0)).unsqueeze(0)


def load_audio(path: PathLike, **kwargs):
    return AudioProcessor(**kwargs).load(path)
