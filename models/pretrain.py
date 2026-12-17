"""Head for the geometry-dynamics pretraining objective.

Maps the EGTN backbone node-time embeddings h_out [BN, H, T] to the dynamic
geometric representation X_geom [BN, T, tau, M].
"""
import torch
import torch.nn as nn


class GeometryHead(nn.Module):
    def __init__(self, hidden_dim, tau, n_features, head_dim=128, act_fn='silu'):
        super().__init__()
        self.tau = tau
        self.n_features = n_features
        act = {'silu': nn.SiLU, 'relu': nn.ReLU, 'gelu': nn.GELU}[act_fn]
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, head_dim),
            act(),
            nn.Linear(head_dim, tau * n_features),
        )

    def forward(self, h):
        # h: [BN, H, T] -> [BN, T, tau, M]
        out = self.mlp(h.permute(0, 2, 1))  # [BN, T, tau*M]
        return out.reshape(h.size(0), h.size(-1), self.tau, self.n_features)


def load_pretrained_backbone(model, ckpt_path):
    """Load the EGTN backbone weights from a pretraining checkpoint (strict)."""
    ckpt = torch.load(ckpt_path, map_location='cpu')
    state = ckpt['backbone'] if isinstance(ckpt, dict) and 'backbone' in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    return model
