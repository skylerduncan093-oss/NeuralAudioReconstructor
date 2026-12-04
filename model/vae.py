"""Convolutional spectral variational autoencoder."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralVAE(nn.Module):
    def __init__(self, n_mels=80, latent_dim=256, channels=32):
        super().__init__()
        if not 128 <= latent_dim <= 512:
            raise ValueError("latent_dim must be between 128 and 512")
        self.n_mels = n_mels
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(
            nn.Conv2d(1, channels, 3, stride=(2, 2), padding=1), nn.GELU(),
            nn.Conv2d(channels, channels * 2, 3, stride=(2, 2), padding=1), nn.GELU(),
            nn.Conv2d(channels * 2, channels * 4, 3, stride=(2, 1), padding=1), nn.GELU(),
            nn.Conv2d(channels * 4, latent_dim * 2, 3, padding=1), nn.GELU())
        self.to_mu = nn.Conv2d(latent_dim * 2, latent_dim, 1)
        self.to_logvar = nn.Conv2d(latent_dim * 2, latent_dim, 1)
        self.decode_in = nn.Conv1d(latent_dim, channels * 4, 3, padding=1)
        self.decoder = nn.Sequential(
            nn.Conv2d(channels * 4, channels * 2, 3, padding=1), nn.GELU(),
            nn.Conv2d(channels * 2, channels, 3, padding=1), nn.GELU(),
            nn.Conv2d(channels, 1, 3, padding=1), nn.Sigmoid())

    def encode(self, mel):
        if mel.ndim == 3:
            mel = mel.unsqueeze(1)
        hidden = self.encoder(mel)
        mu = self.to_mu(hidden).mean(dim=2).transpose(1, 2)
        logvar = self.to_logvar(hidden).clamp(-12, 8).mean(dim=2).transpose(1, 2)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    def decode(self, z, frames):
        hidden = self.decode_in(z.transpose(1, 2))
        hidden = F.interpolate(hidden, size=frames, mode="linear", align_corners=False)
        hidden = hidden.unsqueeze(2).expand(-1, -1, self.n_mels, -1)
        return self.decoder(hidden).squeeze(1)

    def forward(self, mel, sample=True):
        target = mel.squeeze(1) if mel.ndim == 4 else mel
        frames = target.shape[-1]
        mu, logvar = self.encode(target)
        z = self.reparameterize(mu, logvar) if sample else mu
        return self.decode(z, frames), mu, logvar


def spectral_vae_loss(reconstruction, target, mu, logvar, kl_weight=1e-4):
    target = target.squeeze(1) if target.ndim == 4 else target
    l1 = F.l1_loss(reconstruction, target)
    convergence = torch.linalg.vector_norm(reconstruction - target) / torch.linalg.vector_norm(target).clamp_min(1e-6)
    kl = -0.5 * torch.mean(1 + logvar - mu.square() - logvar.exp())
    total = l1 + 0.1 * convergence + kl_weight * kl
    return total, {"l1": l1.detach(), "spectral_convergence": convergence.detach(), "kl": kl.detach()}
