"""GRU temporal latent model."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalModel(nn.Module):
    def __init__(self, latent_dim=256, hidden_dim=512, num_layers=2,
                 cell="gru", dropout=0.1):
        super().__init__()
        rnn_type = {"gru": nn.GRU, "lstm": nn.LSTM}.get(cell.lower())
        if rnn_type is None:
            raise ValueError("cell must be 'gru' or 'lstm'")
        self.rnn = rnn_type(latent_dim, hidden_dim, num_layers=num_layers,
                            batch_first=True,
                            dropout=dropout if num_layers > 1 else 0.0)
        self.projection = nn.Linear(hidden_dim, latent_dim)
        self.norm = nn.LayerNorm(latent_dim)

    def forward(self, z):
        if z.ndim != 3:
            raise ValueError("TemporalModel expects [batch, time, latent_dim]")
        output, _ = self.rnn(z)
        return self.norm(z + self.projection(output))


def temporal_loss(prediction, target, smoothness_weight=0.05):
    reconstruction = F.l1_loss(prediction, target)
    smoothness = ((prediction[:, 1:] - prediction[:, :-1]).abs().mean()
                  if prediction.shape[1] > 1 else prediction.new_zeros(()))
    return reconstruction + smoothness_weight * smoothness, {
        "sequence_reconstruction": reconstruction.detach(),
        "smoothness": smoothness.detach()}
