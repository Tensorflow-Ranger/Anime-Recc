"""Compare shared PPO checkpoints on common simulated MAL user profiles."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from ppo_policy import item_features, load_actor
from recommender import HybridRecommender


ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anime", type=Path, default=ROOT / "data" / "anime.csv")
    parser.add_argument("--ratings", type=Path, default=ROOT / "data" / "rating.csv")
    parser.add_argument("--users", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=701)
    parser.add_argument("--small-model", type=Path, default=ROOT / "models" / "ppo_actor_critic.pt")
    parser.add_argument("--large-model", type=Path, default=ROOT / "models" / "ppo_actor_critic_large.pt")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    torch.set_num_threads(1)
    rec = HybridRecommender(args.anime, args.ratings, build_cf=False)
    small = load_actor(args.small_model)
    large = load_actor(args.large_model)
    if small is None or large is None:
        raise FileNotFoundError("Both PPO checkpoints must exist for comparison.")

    matrix = rec.ratings.tocsr()
    eligible_set = {rec.item_to_col[aid] for aid, item in rec.catalog.items()
                    if rec._eligible_candidate(item)}
    users = np.asarray([
        row for row in range(matrix.shape[0])
        if sum(int(col) in eligible_set
               for col in matrix.indices[matrix.indptr[row]:matrix.indptr[row + 1]]) >= 16
    ])
    selected = rng.choice(users, size=min(args.users, len(users)), replace=False)
    rewards = {"small PPO": [], "large PPO": [], "random": []}
    scores = {key: [] for key in rewards}

    for user in selected:
        start, end = matrix.indptr[user:user + 2]
        cols, values = matrix.indices[start:end], matrix.data[start:end]
        keep = np.asarray([int(col) in eligible_set for col in cols])
        cols, values = cols[keep], values[keep]
        order = rng.permutation(len(cols))
        warm_n = min(10, max(5, len(cols) // 3))
        profile = {int(rec.item_ids[cols[i]]): float(values[i]) for i in order[:warm_n]}
        target_ix = order[warm_n:]
        rng.shuffle(target_ix)
        target_ix = target_ix[:128]
        anime_ids = [int(rec.item_ids[cols[i]]) for i in target_ix]
        truth = np.asarray([float(values[i]) for i in target_ix])
        features = torch.as_tensor(np.stack([
            item_features(rec.catalog[aid], profile,
                          float(rec.item_means[rec.item_to_col[aid]]), rec.global_mean,
                          rec.genre_by_id)
            for aid in anime_ids
        ]))
        with torch.no_grad():
            small_logits, _ = small(features)
            large_logits, _ = large(features)
        choices = {
            "small PPO": int(small_logits.argmax().item()),
            "large PPO": int(large_logits.argmax().item()),
            "random": int(rng.integers(len(truth))),
        }
        for name, choice in choices.items():
            rating = float(truth[choice])
            scores[name].append(rating)
            rewards[name].append((rating - 5.5) / 4.5)

    print(f"Evaluated {len(selected):,} profiles; each model chose from the same held-out set of up to 128 titles.")
    for name in rewards:
        print(f"{name}: mean rating {np.mean(scores[name]):.3f}/10; centered reward {np.mean(rewards[name]):.3f}")


if __name__ == "__main__":
    main()
