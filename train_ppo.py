"""Offline PPO training on simulated users drawn from MAL ratings."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Categorical

from ppo_policy import SharedActorCritic, item_features
from recommender import HybridRecommender


ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anime", type=Path, default=ROOT / "data" / "anime.csv")
    parser.add_argument("--ratings", type=Path, default=ROOT / "data" / "rating.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "models" / "ppo_actor_critic.pt")
    parser.add_argument("--episodes", type=int, default=4000,
                        help="number of simulated-user episodes; 8 recommendations max each")
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    rec = HybridRecommender(args.anime, args.ratings, build_cf=False)
    matrix = rec.ratings.tocsr()
    genre_by_id = {aid: item.genres for aid, item in rec.catalog.items()}
    eligible_cols = np.asarray([
        col for col, aid in enumerate(rec.item_ids)
        if aid in rec.catalog and rec._eligible_candidate(rec.catalog[int(aid)])
    ], dtype=np.int32)
    eligible_set = set(map(int, eligible_cols))
    users = [row for row in range(matrix.shape[0])
             if sum(int(col) in eligible_set for col in matrix.indices[matrix.indptr[row]:matrix.indptr[row + 1]]) >= 16]
    if not users:
        raise RuntimeError("No users have enough eligible scored ratings for simulation.")

    model = SharedActorCritic()
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    gamma, gae_lambda, clip = 0.95, 0.9, 0.2
    updates = max(1, (args.episodes + 63) // 64)
    print(f"Training shared PPO actor–critic on {len(users):,} simulated MAL users")

    for update in range(updates):
        trajectories = []
        episode_rewards = []
        episodes_per_update = min(64, args.episodes - update * 64)
        for _ in range(episodes_per_update):
            user = int(rng.choice(users))
            start, end = matrix.indptr[user:user + 2]
            cols = matrix.indices[start:end]
            vals = matrix.data[start:end]
            keep = np.asarray([int(col) in eligible_set for col in cols])
            cols, vals = cols[keep], vals[keep]
            order = rng.permutation(len(cols))
            warm_n = min(10, max(5, len(cols) // 3))
            warm = order[:warm_n]
            targets = order[warm_n:]
            profile = {int(rec.item_ids[cols[i]]): float(vals[i]) for i in warm}
            target_by_id = {int(rec.item_ids[cols[i]]): float(vals[i]) for i in targets}
            pool = list(target_by_id)
            episode = []
            total = 0.0
            for _step in range(min(8, len(pool))):
                # Subsample a manageable candidate set while always including
                # the held-out choices that define this user's simulated taste.
                candidates = [aid for aid in pool if aid not in profile]
                if not candidates:
                    break
                rng.shuffle(candidates)
                candidates = candidates[:128]
                features = np.stack([
                    item_features(rec.catalog[aid], profile,
                                  float(rec.item_means[rec.item_to_col[aid]]), rec.global_mean, genre_by_id)
                    for aid in candidates
                ])
                tensor = torch.as_tensor(features)
                logits, value = model(tensor)
                dist = Categorical(logits=logits)
                action = int(dist.sample().item())
                aid = candidates[action]
                reward = (target_by_id[aid] - 5.5) / 4.5
                episode.append((features, action, float(dist.log_prob(torch.tensor(action)).item()),
                                float(value.item()), float(reward)))
                total += reward
                profile[aid] = target_by_id[aid]
                pool.remove(aid)
            episode_rewards.append(total / max(1, len(episode)))
            # Generalized advantage estimation over each simulated session.
            next_value = 0.0
            gae = 0.0
            for step_index in range(len(episode) - 1, -1, -1):
                step = episode[step_index]
                _, _, _, value, reward = step
                delta = reward + gamma * next_value - value
                gae = delta + gamma * gae_lambda * gae
                episode[step_index] = step + (gae, gae + value)
                next_value = value
            trajectories.extend(episode)

        if trajectories:
            advantages = torch.tensor([t[5] for t in trajectories], dtype=torch.float32)
            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
            returns = torch.tensor([t[6] for t in trajectories], dtype=torch.float32)
            old_log_probs = torch.tensor([t[2] for t in trajectories], dtype=torch.float32)
            max_candidates = max(len(t[0]) for t in trajectories)
            padded = np.zeros((len(trajectories), max_candidates, 6), dtype=np.float32)
            lengths = np.empty(len(trajectories), dtype=np.int64)
            actions = np.empty(len(trajectories), dtype=np.int64)
            for j, transition in enumerate(trajectories):
                lengths[j] = len(transition[0])
                padded[j, :lengths[j]] = transition[0]
                actions[j] = transition[1]
            padded = torch.as_tensor(padded)
            lengths = torch.as_tensor(lengths)
            actions = torch.as_tensor(actions)
            action_mask = torch.arange(max_candidates)[None, :] < lengths[:, None]
            for _ in range(4):
                indices = rng.permutation(len(trajectories))
                for batch_start in range(0, len(indices), 128):
                    batch = indices[batch_start:batch_start + 128]
                    optimizer.zero_grad()
                    ids = torch.as_tensor(batch)
                    logits, value = model(padded[ids], lengths[ids])
                    mask = action_mask[ids]
                    logits = logits.masked_fill(~mask, -1e9)
                    dist = Categorical(logits=logits)
                    log_prob = dist.log_prob(actions[ids])
                    ratio = torch.exp(log_prob - old_log_probs[ids])
                    unclipped = ratio * advantages[ids]
                    clipped = torch.clamp(ratio, 1 - clip, 1 + clip) * advantages[ids]
                    actor_loss = -torch.minimum(unclipped, clipped).mean()
                    critic_loss = (value - returns[ids]).square().mean()
                    loss = actor_loss + 0.5 * critic_loss - 0.01 * dist.entropy().mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    optimizer.step()
        if (update + 1) % max(1, updates // 10) == 0 or update + 1 == updates:
            print(f"update {update + 1}/{updates}: mean simulated reward {np.mean(episode_rewards):.3f}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.output)
    print(f"Saved shared actor–critic to {args.output}")
    if args.output.name == "ppo_actor_critic.pt":
        web_actor = args.output.with_name("ppo_actor.npz")
        np.savez(web_actor, **{
            key.replace(".", "__"): value.detach().cpu().numpy()
            for key, value in model.state_dict().items()
            if key.startswith("actor.")
        })
        print(f"Saved web inference actor to {web_actor}")


if __name__ == "__main__":
    main()
