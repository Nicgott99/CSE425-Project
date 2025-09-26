"""
Advanced Clustering Autoencoder with Multiple Components
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from .attention import MultiHeadAttention
from .variational import VariationalLayer


class AdvancedClusteringAutoencoder(nn.Module):
    """Next-generation clustering autoencoder with multiple advanced features"""

    def __init__(self, input_dim: int, config):
        super().__init__()
        self.config = config
        self.input_dim = input_dim

        # Build encoder
        self.encoder = self._build_encoder()

        # Variational component
        if config.use_variational:
            self.variational = VariationalLayer(config.encoder_layers[-1], config.latent_dimensions)

        # Attention mechanism
        if config.use_attention:
            self.attention = MultiHeadAttention(config.latent_dimensions)

        # Decoder
        self.decoder = self._build_decoder()

        # Prototype-based clustering
        if config.use_prototype:
            self.prototypes = nn.Parameter(torch.randn(config.num_clusters, config.latent_dimensions))
            nn.init.xavier_normal_(self.prototypes)

        # Contrastive learning components
        if config.use_contrastive:
            self.projection_head = nn.Sequential(
                nn.Linear(config.latent_dimensions, 256),
                nn.ReLU(),
                nn.Linear(256, 128)
            )

    def _build_encoder(self) -> nn.Module:
        """Build advanced encoder with skip connections"""
        layers = []
        prev_dim = self.input_dim

        for i, hidden_dim in enumerate(self.config.encoder_layers):
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim) if self.config.batch_normalization else nn.Identity(),
                nn.ReLU(),
                nn.Dropout(self.config.dropout_rate)
            ])
            prev_dim = hidden_dim

        return nn.Sequential(*layers)

    def _build_decoder(self) -> nn.Module:
        """Build decoder with skip connections"""
        layers = []
        decoder_layers = self.config.encoder_layers[::-1] + [self.input_dim]
        prev_dim = self.config.latent_dimensions

        for i, hidden_dim in enumerate(decoder_layers):
            if i == len(decoder_layers) - 1:  # Output layer
                layers.append(nn.Linear(prev_dim, hidden_dim))
                layers.append(nn.Sigmoid())
            else:
                layers.extend([
                    nn.Linear(prev_dim, hidden_dim),
                    nn.BatchNorm1d(hidden_dim) if self.config.batch_normalization else nn.Identity(),
                    nn.ReLU(),
                    nn.Dropout(self.config.dropout_rate)
                ])
            prev_dim = hidden_dim

        return nn.Sequential(*layers)

    def encode(self, x):
        """Enhanced encoding with attention and variational components"""
        h = self.encoder(x)

        if self.config.use_variational:
            z, mu, logvar = self.variational(h)
        else:
            z = h
            mu = logvar = None

        if self.config.use_attention:
            # Reshape for attention (add sequence dimension)
            z_reshaped = z.unsqueeze(1)
            z_attended = self.attention(z_reshaped)
            z = z_attended.squeeze(1)

        return z, mu, logvar

    def decode(self, z):
        """Decode latent representation"""
        return self.decoder(z)

    def forward(self, x):
        """Forward pass through the complete network"""
        z, mu, logvar = self.encode(x)
        x_recon = self.decode(z)
        return x_recon, z, mu, logvar

    def get_cluster_assignment(self, z):
        """Advanced cluster assignment using student t-distribution"""
        if not self.config.use_prototype:
            return None

        # Calculate distances to prototypes
        distances = torch.cdist(z, self.prototypes)

        # Student t-distribution with temperature
        q = 1.0 / (1.0 + distances ** 2 / self.config.alpha) ** ((self.config.alpha + 1.0) / 2.0)
        q = q / torch.sum(q, dim=1, keepdim=True)

        return q