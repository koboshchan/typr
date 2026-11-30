"""Continuous Latent Writer Persona VAE (shared across Macro Planner & Micro MotorNet).

Why a Latent Persona instead of just an average writer?
  Human writers span a huge multi-modal space: fast touch-typists, slow thoughtful pausers,
  clean linear drafters, compulsive non-linear revisers. A standard conditional LM collapses
  toward the "average writer" (which resembles no actual human).

  WriterPersonaVAE maps a writer's 30-dim behavioral signature to a smooth 16-dim continuous
  latent vector `z` (trained with beta-VAE reconstruction + KL to N(0, I) on train writers).
  At inference time, sampling `z` from the empirical posterior bank (or N(0, I)) conditions
  BOTH the Macro Pointer-Generator and the Micro Character MotorNet with the SAME coherent
  writer identity from start to finish of the essay!
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from typr.style import FEATURE_NAMES, NUM_FEATURES


class WriterPersonaVAE(nn.Module):
    """Lightweight beta-VAE over 30-dim human writing behavioral fingerprints."""

    def __init__(self, in_dim: int = NUM_FEATURES, latent_dim: int = 16, hidden_dim: int = 96) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim

        self.register_buffer("feat_mean", torch.zeros(in_dim))
        self.register_buffer("feat_std", torch.ones(in_dim))

        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, in_dim),
        )

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.feat_mean) / self.feat_std.clamp(min=1e-5)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(self.normalize(x))
        return self.fc_mu(h), self.fc_logvar(h).clamp(-8.0, 4.0)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x_norm = self.normalize(x)
        h = self.encoder(x_norm)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h).clamp(-8.0, 4.0)
        z = self.reparameterize(mu, logvar) if self.training else mu
        recon = self.decoder(z)
        return recon, x_norm, mu, logvar

    @torch.no_grad()
    def sample_prior(self, n: int = 1, device: torch.device | None = None, temperature: float = 1.0) -> torch.Tensor:
        dev = device or self.feat_mean.device
        return torch.randn(n, self.latent_dim, device=dev) * temperature


def fit_persona_vae(
    train_feats: np.ndarray,
    val_feats: np.ndarray,
    *,
    latent_dim: int = 16,
    epochs: int = 120,
    batch_size: int = 128,
    lr: float = 2e-3,
    beta: float = 0.15,
    seed: int = 20261125,
) -> tuple[WriterPersonaVAE, dict[str, float]]:
    """Train WriterPersonaVAE strictly on training writers and return model + val metrics."""
    torch.manual_seed(seed)
    model = WriterPersonaVAE(in_dim=train_feats.shape[1], latent_dim=latent_dim)
    x_tr = torch.tensor(train_feats, dtype=torch.float32)
    x_va = torch.tensor(val_feats, dtype=torch.float32)

    model.feat_mean.copy_(x_tr.mean(dim=0))
    model.feat_std.copy_(x_tr.std(dim=0).clamp(min=1e-4))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    n = len(x_tr)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        # Warm up KL beta over first 25 epochs to prevent posterior collapse
        cur_beta = beta * min(1.0, (ep + 1) / 25.0)
        for i in range(0, n, batch_size):
            xb = x_tr[perm[i : i + batch_size]]
            recon, x_norm, mu, logvar = model(xb)
            recon_loss = F.mse_loss(recon, x_norm)
            kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
            loss = recon_loss + cur_beta * kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        recon_va, x_va_norm, mu_va, logvar_va = model(x_va)
        val_mse = float(F.mse_loss(recon_va, x_va_norm).item())
        val_kl = float((-0.5 * torch.mean(1.0 + logvar_va - mu_va.pow(2) - logvar_va.exp())).item())
        # Active latent dims (std of posterior means > 0.1)
        active_dims = int((mu_va.std(dim=0) > 0.1).sum().item())

    return model, {
        "val_recon_mse": round(val_mse, 4),
        "val_kl": round(val_kl, 4),
        "active_latent_dims": active_dims,
        "latent_dim": latent_dim,
    }


def save_persona_vae(model: WriterPersonaVAE, train_latents: np.ndarray, out_dir: Path, metrics: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "in_dim": model.in_dim,
            "latent_dim": model.latent_dim,
            "hidden_dim": model.hidden_dim,
            "feature_names": list(FEATURE_NAMES),
            "empirical_latents": torch.tensor(train_latents, dtype=torch.float32),
        },
        out_dir / "persona_vae.pt",
    )
    (out_dir / "persona_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def load_persona_vae(path: Path, device: torch.device | str = "cpu") -> tuple[WriterPersonaVAE, torch.Tensor]:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = WriterPersonaVAE(
        in_dim=ckpt["in_dim"],
        latent_dim=ckpt["latent_dim"],
        hidden_dim=ckpt["hidden_dim"],
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt["empirical_latents"].to(device)
