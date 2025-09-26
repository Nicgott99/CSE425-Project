"""
Variational Layer for Regularization
"""

import torch
import torch.nn as nn


class VariationalLayer(nn.Module):
    """Variational bottleneck for better representation learning"""

    def __init__(self, input_dim: int, latent_dim: int):
        super().__init__()
        self.mu = nn.Linear(input_dim, latent_dim)
        self.logvar = nn.Linear(input_dim, latent_dim)

    def forward(self, x):
        mu = self.mu(x)
        logvar = self.logvar(x)

        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            z = mu + eps * std
        else:
            z = mu

        return z, mu, logvar