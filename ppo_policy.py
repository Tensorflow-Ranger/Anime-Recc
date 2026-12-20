"""Shared PPO actor and critic used by offline training and recommendation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
try:
    import torch
    from torch import nn
except ImportError:  # Web inference uses the exported NumPy actor weights.
    torch = None
    nn = None


FEATURES = 6


def item_features(item, profile: dict[int, int], item_mean: float, global_mean: float,
                  genre_by_id: dict[int, tuple[str, ...]] | None = None) -> np.ndarray:
    """Build leakage-free context features from catalog data and known ratings."""
    profile_mean = float(np.mean(list(profile.values()))) if profile else global_mean
    genre_ratings: dict[str, list[float]] = {}
    for anime_id, rating in profile.items():
        genres = (genre_by_id or {}).get(anime_id, ())
        for genre in genres:
            genre_ratings.setdefault(genre, []).append(float(rating))
    matches = [np.mean(genre_ratings[g]) for g in item.genres if g in genre_ratings]
    genre_match = float(np.mean(matches)) if matches else profile_mean
    return np.asarray([
        1.0,
        (float(item_mean) - global_mean) / 4.5,
        float(item.popularity) / 15.0,
        (profile_mean - 5.5) / 4.5,
        (genre_match - 5.5) / 4.5,
        len(matches) / max(1, len(item.genres)),
    ], dtype=np.float32)


_ModuleBase = nn.Module if nn is not None else object


class SharedActorCritic(_ModuleBase):
    """Score item/profile features with one shared actor and state critic."""

    def __init__(self) -> None:
        if nn is None:
            raise RuntimeError("PyTorch is required for PPO training and checkpoint conversion.")
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(FEATURES, 64), nn.Tanh(), nn.Linear(64, 32), nn.Tanh(), nn.Linear(32, 1))
        self.critic = nn.Sequential(nn.Linear(FEATURES, 64), nn.Tanh(), nn.Linear(64, 1))

    def forward(self, candidates: torch.Tensor, lengths: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        # Candidate logits define the policy; the mean candidate representation
        # is a compact state summary shared across the whole action set.
        logits = self.actor(candidates).squeeze(-1)
        if candidates.ndim == 2:
            state = candidates.mean(dim=0)
        elif lengths is None:
            state = candidates.mean(dim=1)
        else:
            mask = torch.arange(candidates.shape[1], device=candidates.device)[None, :] < lengths[:, None]
            state = (candidates * mask.unsqueeze(-1)).sum(dim=1) / lengths[:, None]
        value = self.critic(state).squeeze(-1)
        return logits, value


def load_actor(path: Path, device: str = "cpu") -> SharedActorCritic | None:
    if torch is None:
        return None
    if not path.exists():
        return None
    model = SharedActorCritic().to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    model.eval()
    return model


class NumpyActor:
    """Small actor-only inference model with no PyTorch runtime dependency."""

    def __init__(self, path: Path):
        archive = np.load(path)
        self.layers = []
        for index in (0, 2, 4):
            self.layers.append((archive[f"actor__{index}__weight"], archive[f"actor__{index}__bias"]))

    def __call__(self, features: np.ndarray) -> np.ndarray:
        values = features
        for index, (weight, bias) in enumerate(self.layers):
            values = values @ weight.T + bias
            if index < len(self.layers) - 1:
                values = np.tanh(values)
        return values[:, 0]

