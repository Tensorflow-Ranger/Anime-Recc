"""Hybrid anime recommender with a short, feedback-driven onboarding session."""

from __future__ import annotations

import argparse
import copy
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from ppo_policy import NumpyActor, item_features, load_actor


ROOT = Path(__file__).resolve().parent
MIN_CANDIDATE_RATINGS = 100
ITEM_PRIOR_STRENGTH = 25.0
MIN_SIMILARITY_OVERLAP = 20.0
EXCLUDED_TYPES = {"Special", "Music"}
LATER_SEASON = re.compile(
    r"\b(?:(?:2nd|3rd|4th|5th|6th|7th|8th|9th|\d+(?:st|nd|rd|th)|second|third|fourth|fifth|sixth|"
    r"seventh|eighth|ninth|tenth)\s+season|season\s+(?:[2-9]|\d{2,}))\b",
    re.IGNORECASE,
)
KNOWN_SEQUEL_MARKER = re.compile(
    r"\bzoku\b|\benchousen\b|^Gintama(?:°|&#0*39;|'|’)|"
    r"^Gintama\.: Shirogane no Tamashii-hen\b|"
    r"^Haikyuu!!: Karasuno Koukou VS Shiratorizawa|"
    r"^Hajime no Ippo: (?:New Challenger|Rising)\b|"
    r"^Natsume Yuujinchou (?:San|Shi|Go)\b",
    re.IGNORECASE,
)


def is_later_season(name: str) -> bool:
    """Identify later seasons from explicit season wording and catalog title markers."""
    return bool(LATER_SEASON.search(name) or KNOWN_SEQUEL_MARKER.search(name))


def english_title_has_season(title: str) -> bool:
    """Exclude English titles that label a season by name or trailing number."""
    normalized = str(title).strip()
    return bool(
        re.search(r"\bseason\b", normalized, re.IGNORECASE)
        or re.search(r"(?:2|II)$", normalized, re.IGNORECASE)
    )


@dataclass
class Candidate:
    anime_id: int
    name: str
    genres: tuple[str, ...]
    anime_type: str
    episodes: str
    catalog_rating: float
    popularity: float


class HybridRecommender:
    """Item-based CF + genre profile, with a per-session linear Thompson bandit."""

    def __init__(self, anime_path: Path, ratings_path: Path, build_cf: bool = True):
        anime = pd.read_csv(anime_path)
        # Accept the original 2020 MAL dataset field names as well as this
        # project's normalized anime.csv schema.
        columns = {str(column).casefold(): column for column in anime.columns}
        for target, alternates in {
            "anime_id": ("mal_id", "animeid"), "name": ("name", "title"),
            "genre": ("genre", "genres", "genres_detailed"),
            "english_name": ("english name", "english_name", "title_english"),
            "type": ("type",), "episodes": ("episodes",),
            "rating": ("score",), "members": ("members", "scored_by", "scoredby"),
        }.items():
            if target not in anime.columns:
                source = next((columns[name] for name in alternates if name in columns), None)
                if source is not None:
                    anime = anime.rename(columns={source: target})
        # Remove movies and recognized later seasons before constructing the
        # user–anime matrix so they do not affect similarities or item averages.
        anime = anime.loc[
            (anime["type"].astype(str).str.casefold() != "movie")
            & ~anime["name"].astype(str).map(is_later_season)
            & ~anime.get("english_name", pd.Series("", index=anime.index)).astype(str).map(english_title_has_season)
        ].copy()
        # -1 means watched without a score. It is intentionally not used as a rating.
        rating_columns = pd.read_csv(ratings_path, nrows=0).columns
        rating_lookup = {str(column).casefold().replace("_", ""): column for column in rating_columns}
        source_columns = {
            "user_id": next(rating_lookup[k] for k in ("userid", "user") if k in rating_lookup),
            "anime_id": next(rating_lookup[k] for k in ("animeid", "malid", "anime") if k in rating_lookup),
            "rating": next(rating_lookup[k] for k in ("rating", "score") if k in rating_lookup),
        }
        ratings = pd.read_csv(
            ratings_path,
            usecols=list(source_columns.values()),
            dtype={source_columns["user_id"]: "int32", source_columns["anime_id"]: "int32",
                   source_columns["rating"]: "float32"},
        ).rename(columns={value: key for key, value in source_columns.items()})
        ratings = ratings.loc[(ratings.rating >= 1) & (ratings.rating <= 10)]
        ids = set(anime.anime_id.astype(int))
        ratings = ratings.loc[ratings.anime_id.isin(ids)]
        self.global_mean = float(ratings.rating.mean())

        self.catalog: dict[int, Candidate] = {}
        for row in anime.itertuples(index=False):
            aid = int(row.anime_id)
            genres = () if pd.isna(row.genre) else tuple(
                g.strip() for g in str(row.genre).split(",") if g.strip()
            )
            try:
                yr = float(row.rating)
            except (TypeError, ValueError):
                yr = 6.0
            if not np.isfinite(yr):
                yr = 6.0
            members = 0 if pd.isna(row.members) else int(row.members)
            anime_type = "Unknown" if pd.isna(row.type) else str(row.type)
            episodes = "Unknown" if pd.isna(row.episodes) else str(row.episodes)
            self.catalog[aid] = Candidate(
                aid, str(row.name), genres, anime_type, episodes, yr, math.log1p(members)
            )
        self.genre_by_id = {aid: item.genres for aid, item in self.catalog.items()}

        user_codes, user_ids = pd.factorize(ratings.user_id, sort=True)
        item_codes, item_ids = pd.factorize(ratings.anime_id, sort=True)
        self.item_ids = np.asarray(item_ids, dtype=np.int32)
        self.item_to_col = {int(aid): i for i, aid in enumerate(self.item_ids)}
        self.popular_prompt_ids = sorted(
            (aid for aid in self.catalog if aid in self.item_to_col),
            key=lambda aid: self.catalog[aid].popularity,
            reverse=True,
        )
        self.ratings = csr_matrix(
            (ratings.rating.to_numpy(dtype=np.float32), (user_codes, item_codes)),
            shape=(len(user_ids), len(item_ids)),
            dtype=np.float32,
        )
        del user_codes, item_codes, ratings
        self.rating_presence = None
        if build_cf:
            self.rating_presence = self.ratings.copy()
            self.rating_presence.data[:] = 1.0
            self.item_counts = np.asarray((self.ratings > 0).sum(axis=0)).ravel()
        else:
            self.item_counts = np.bincount(
                self.ratings.indices, minlength=len(self.item_ids)
            ).astype(np.int64)
        self.item_sums = np.asarray(self.ratings.sum(axis=0)).ravel()
        self.item_observed_means = np.divide(
            self.item_sums,
            self.item_counts,
            out=np.full(len(self.item_ids), 6.0, dtype=float),
            where=self.item_counts > 0,
        )
        # Low-support title averages are noisy. Pull them toward the overall
        # average so one isolated 10 cannot make an obscure title look perfect.
        self.item_means = (
            self.item_sums + ITEM_PRIOR_STRENGTH * self.global_mean
        ) / (self.item_counts + ITEM_PRIOR_STRENGTH)

        # Adjusted cosine: remove each user's personal high/low rating tendency
        # before comparing item columns. Missing ratings remain sparse zeros.
        self.centered_ratings = None
        self.centered_item_norms = None
        if build_cf:
            user_counts = np.asarray(self.rating_presence.sum(axis=1)).ravel()
            user_means = np.divide(
                np.asarray(self.ratings.sum(axis=1)).ravel(), user_counts,
                out=np.zeros_like(user_counts, dtype=float), where=user_counts > 0,
            )
            self.centered_ratings = self.ratings.copy()
            self.centered_ratings.data = self.centered_ratings.data - np.repeat(
                user_means, np.diff(self.centered_ratings.indptr)
            )
            self.centered_item_norms = np.sqrt(
                np.asarray(self.centered_ratings.power(2).sum(axis=0)).ravel()
            )
        self.profile: dict[int, int] = {}
        self.bandit_A = np.eye(4, dtype=float) * 1.0
        self.bandit_b = np.zeros(4, dtype=float)
        self.skipped: set[int] = set()
        self.rng = np.random.default_rng()
        self.ppo_model = load_actor(ROOT / "models" / "ppo_actor_critic.pt")

    def _eligible_candidate(self, item: Candidate, min_ratings: int = MIN_CANDIDATE_RATINGS) -> bool:
        col = self._col(item.anime_id)
        if col is None or self.item_counts[col] < min_ratings:
            return False
        if item.anime_type in EXCLUDED_TYPES or "Kids" in item.genres:
            return False
        try:
            episodes = int(float(item.episodes))
        except (TypeError, ValueError):
            episodes = None
        return item.anime_type != "Movie" and (episodes is None or episodes > 2)

    def _col(self, anime_id: int) -> int | None:
        return self.item_to_col.get(int(anime_id))

    def new_session(self) -> "HybridRecommender":
        """Create isolated feedback state while sharing the large read-only model data."""
        session = copy.copy(self)
        session.profile = {}
        session.bandit_A = np.eye(4, dtype=float)
        session.bandit_b = np.zeros(4, dtype=float)
        session.skipped = set()
        # Each onboarding session gets its own Thompson-sampling draws so the
        # same deterministic title is not always the first prompt.
        session.rng = np.random.default_rng()
        return session

    def _ppo_scores(self, anime_ids: list[int]) -> dict[int, float]:
        if self.ppo_model is None:
            return {}
        import torch

        features = np.stack([
            item_features(self.catalog[aid], self.profile,
                          float(self.item_means[self.item_to_col[aid]]), self.global_mean,
                          self.genre_by_id)
            for aid in anime_ids
        ])
        with torch.no_grad():
            logits, _ = self.ppo_model(torch.as_tensor(features))
        return {aid: float(score) for aid, score in zip(anime_ids, logits.tolist())}

    def cf_scores(self) -> dict[int, float]:
        """Predict ratings by item-item cosine similarity around rated titles."""
        if not self.profile:
            return {}
        numerator = np.zeros(len(self.item_ids), dtype=float)
        denominator = np.zeros(len(self.item_ids), dtype=float)
        for aid, score in self.profile.items():
            col = self._col(aid)
            if col is None:
                continue
            item_vector = self.centered_ratings[:, col].T
            dots = (item_vector @ self.centered_ratings).toarray().ravel()
            overlaps = (self.rating_presence[:, col].T @ self.rating_presence).toarray().ravel()
            denom = self.centered_item_norms[col] * self.centered_item_norms
            sims = np.divide(dots, denom, out=np.zeros_like(dots), where=denom > 0)
            sims[col] = 0.0
            # Similarity confidence depends on distinct co-raters, not the
            # product of their rating values (one pair of 10s is still one pair).
            sims *= overlaps / (overlaps + MIN_SIMILARITY_OVERLAP)
            sims = np.maximum(sims, 0.0)
            # Use the user's rating relative to the scale midpoint, not the
            # source anime's historical average. A 9 should be a positive
            # signal for similar titles even when the source anime averages 9.
            preference = score - 5.5
            numerator += sims * preference
            denominator += sims
        adjustment = np.divide(
            numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0
        )
        predictions = np.clip(self.item_means + adjustment, 1.0, 10.0)
        return {int(aid): float(predictions[i]) for i, aid in enumerate(self.item_ids)}

    def _features(self, aid: int, cf: dict[int, float]) -> np.ndarray:
        item = self.catalog[aid]
        col = self._col(aid)
        cf_score = cf.get(aid, self.global_mean)
        prior = self.global_mean if col is None else self.item_means[col]
        # Prompt selection uses collaborative predictions, item prior and
        # popularity only. Genre labels are never model features.
        return np.asarray(
            [1.0, (cf_score - 5.5) / 4.5, (prior - 5.5) / 4.5,
             item.popularity / 15.0],
            dtype=float,
        )

    def _bandit_parameters(self) -> tuple[np.ndarray, np.ndarray]:
        inverse = np.linalg.inv(self.bandit_A)
        theta = inverse @ self.bandit_b
        return theta, inverse

    def _bandit_prediction(self, x: np.ndarray) -> tuple[float, float]:
        theta, inverse = self._bandit_parameters()
        mean = float(x @ theta)
        uncertainty = float(math.sqrt(max(0.0, x @ inverse @ x)))
        return mean, uncertainty

    def next_prompt(self, explore: bool = True) -> Candidate:
        cf = self.cf_scores()
        rated_or_skipped = set(self.profile) | self.skipped
        pool = []
        for tier_size in (100, 500, 2000, len(self.popular_prompt_ids)):
            pool = [
                aid for aid in self.popular_prompt_ids[:tier_size]
                if aid not in rated_or_skipped
                and self._eligible_candidate(self.catalog[aid])
            ]
            if pool:
                break
        if not pool:
            raise RuntimeError("No unrated anime remain in the candidate pool.")
        if not self.profile:
            # With no feedback yet, sample a familiar title instead of asking
            # the exact same popularity leader in every new session.
            return self.catalog[int(self.rng.choice(pool))]
        if self.ppo_model is not None:
            scores = self._ppo_scores(pool)
            return self.catalog[max(pool, key=scores.__getitem__)]
        alpha = 0.65 if explore else 0.0
        theta, inverse = self._bandit_parameters()
        sampled_theta = self.rng.multivariate_normal(
            theta, (alpha**2) * inverse
        ) if alpha else theta
        best_id, best_score = None, -float("inf")
        for aid in pool:
            x = self._features(aid, cf)
            # Weak empirical prior keeps cold-start prompts recognizable and well-liked.
            col = self._col(aid)
            prior = self.global_mean if col is None else self.item_means[col]
            score = float(x @ sampled_theta) + 0.08 * (prior - self.global_mean)
            if score > best_score:
                best_id, best_score = aid, score
        return self.catalog[int(best_id)]

    def add_rating(self, anime_id: int, rating: int) -> None:
        if not 1 <= rating <= 10:
            raise ValueError("Rating must be from 1 to 10.")
        cf = self.cf_scores()
        x = self._features(anime_id, cf)
        # Ratings map to [0, 1], giving the bandit a directly interpretable reward.
        reward = rating / 10.0
        self.bandit_A += np.outer(x, x)
        self.bandit_b += x * reward
        self.profile[anime_id] = rating

    def final_recommendations(self, n: int = 10) -> list[tuple[Candidate, float]]:
        return [(row["item"], row["score"]) for row in self.recommendation_diagnostics(n)]

    def recommendation_diagnostics(self, n: int = 10) -> list[dict]:
        """Return ranked collaborative-filter results for session audit logs."""
        cf = self.cf_scores()
        candidates = []
        eligible_ids = [aid for aid, item in self.catalog.items()
                        if aid not in self.profile and aid not in self.skipped and self._eligible_candidate(item)]
        policy_scores = self._ppo_scores(eligible_ids)
        for aid, item in self.catalog.items():
            if aid in self.profile or aid in self.skipped or not self._eligible_candidate(item):
                continue
            cf_score = cf.get(aid, self.global_mean)
            # A trained shared PPO actor ranks candidates; retain the historical
            # collaborative estimate as the diagnostic score and fallback.
            score = cf_score
            candidates.append({
                "item": item,
                "score": score,
                "rank_score": policy_scores.get(aid, cf_score),
                "cf_score": cf_score,
                "historical_count": int(self.item_counts[self._col(aid)]),
                "historical_raw_mean": float(self.item_observed_means[self._col(aid)]),
            })
        candidates.sort(key=lambda row: row["rank_score"], reverse=True)
        return candidates[:n]


class PPORecommender:
    """Catalog-only PPO recommender for deployments without historical ratings."""

    def __init__(self, anime_path: Path):
        anime = pd.read_csv(anime_path)
        columns = {str(column).casefold(): column for column in anime.columns}
        for target, alternates in {
            "anime_id": ("mal_id", "animeid"), "name": ("name", "title"),
            "genre": ("genre", "genres", "genres_detailed"), "type": ("type",),
            "english_name": ("english name", "english_name", "title_english"),
            "episodes": ("episodes",), "rating": ("score",),
            "members": ("members", "scored_by", "scoredby"),
        }.items():
            if target not in anime.columns:
                source = next((columns[name] for name in alternates if name in columns), None)
                if source is not None:
                    anime = anime.rename(columns={source: target})
        anime = anime.loc[
            (anime["type"].astype(str).str.casefold() != "movie")
            & ~anime["name"].astype(str).map(is_later_season)
            & ~anime.get("english_name", pd.Series("", index=anime.index)).astype(str).map(english_title_has_season)
        ].copy()
        self.catalog: dict[int, Candidate] = {}
        for row in anime.itertuples(index=False):
            genres = () if pd.isna(row.genre) else tuple(
                genre.strip() for genre in str(row.genre).split(",") if genre.strip()
            )
            try:
                rating = float(row.rating)
            except (TypeError, ValueError):
                rating = 6.0
            if not np.isfinite(rating):
                rating = 6.0
            members = 0 if pd.isna(row.members) else int(row.members)
            self.catalog[int(row.anime_id)] = Candidate(
                int(row.anime_id), str(row.name), genres,
                "Unknown" if pd.isna(row.type) else str(row.type),
                "Unknown" if pd.isna(row.episodes) else str(row.episodes),
                rating, math.log1p(members),
            )
        self.global_mean = float(np.mean([item.catalog_rating for item in self.catalog.values()]))
        self.item_means = {aid: item.catalog_rating for aid, item in self.catalog.items()}
        self.genre_by_id = {aid: item.genres for aid, item in self.catalog.items()}
        self.popular_prompt_ids = sorted(
            self.catalog, key=lambda aid: self.catalog[aid].popularity, reverse=True
        )
        actor_path = ROOT / "models" / "ppo_actor_expanded_20k.npz"
        self.ppo_model = NumpyActor(actor_path) if actor_path.exists() else None
        if self.ppo_model is None:
            raise RuntimeError("PPO actor models/ppo_actor.npz is required for the web app.")
        self.profile: dict[int, int] = {}
        self.skipped: set[int] = set()
        self.rng = np.random.default_rng()

    def new_session(self) -> "PPORecommender":
        session = copy.copy(self)
        session.profile = {}
        session.skipped = set()
        session.rng = np.random.default_rng()
        return session

    def _eligible_candidate(self, item: Candidate) -> bool:
        if item.anime_type in EXCLUDED_TYPES or "Kids" in item.genres:
            return False
        try:
            episodes = int(float(item.episodes))
        except (TypeError, ValueError):
            episodes = None
        return item.anime_type != "Movie" and (episodes is None or episodes > 2)

    def _ppo_scores(self, anime_ids: list[int]) -> dict[int, float]:
        features = np.stack([
            item_features(self.catalog[aid], self.profile, self.item_means[aid],
                          self.global_mean, self.genre_by_id)
            for aid in anime_ids
        ])
        scores = self.ppo_model(features)
        return {aid: float(score) for aid, score in zip(anime_ids, scores.tolist())}

    def next_prompt(self) -> Candidate:
        pool = [aid for aid in self.popular_prompt_ids
                if aid not in self.profile and aid not in self.skipped
                and self._eligible_candidate(self.catalog[aid])]
        if not pool:
            raise RuntimeError("No unrated anime remain in the candidate pool.")
        if not self.profile:
            # Begin with a familiar catalog title; PPO ranks subsequent prompts.
            return self.catalog[int(self.rng.choice(pool[:min(100, len(pool))]))]
        scores = self._ppo_scores(pool)
        return self.catalog[max(pool, key=scores.__getitem__)]

    def add_rating(self, anime_id: int, rating: int) -> None:
        if not 1 <= rating <= 10:
            raise ValueError("Rating must be from 1 to 10.")
        self.profile[anime_id] = rating

    def recommendation_diagnostics(self, n: int = 10) -> list[dict]:
        ids = [aid for aid, item in self.catalog.items()
               if aid not in self.profile and aid not in self.skipped
               and self._eligible_candidate(item)]
        scores = self._ppo_scores(ids)
        return [{
            "item": self.catalog[aid], "score": scores[aid],
            "cf_score": scores[aid], "historical_count": 0,
            "historical_raw_mean": self.catalog[aid].catalog_rating,
        } for aid in sorted(ids, key=scores.__getitem__, reverse=True)[:n]]


def interactive(recommender: HybridRecommender, target_ratings: int = 10) -> None:
    print(f"Rate anime from 1–10, or enter 'u' if unseen. We recommend at least {target_ratings} ratings.")
    while True:
        item = recommender.next_prompt()
        response = input(
            f"\nHave you seen {item.name} ({', '.join(item.genres) or 'genre unknown'})? "
            f"Rating 1–10, u for unseen"
            f"{', or done for recommendations' if len(recommender.profile) >= target_ratings else ''}: "
        ).strip().lower()
        if response == "done":
            if len(recommender.profile) >= target_ratings:
                break
            print(f"Please rate at least {target_ratings} anime first.")
            continue
        if response == "u":
            recommender.skipped.add(item.anime_id)
            print(f"Skipped; that doesn't count toward your {target_ratings} recommended ratings.")
            continue
        try:
            rating = int(response)
            recommender.add_rating(item.anime_id, rating)
            print(
                f"Recorded {len(recommender.profile)} rating(s)."
                if len(recommender.profile) >= target_ratings
                else f"Recorded {len(recommender.profile)}/{target_ratings} recommended ratings."
            )
        except (ValueError, TypeError):
            print("Enter a whole number from 1 to 10, or 'u'.")

    print("\nYour 10 recommendations:")
    for rank, (item, score) in enumerate(recommender.final_recommendations(10), start=1):
        genres = ", ".join(item.genres) or "genre unknown"
        print(f"{rank}. {item.name} — predicted {score:.1f}/10 ({genres})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anime", type=Path, default=ROOT / "data" / "anime.csv")
    parser.add_argument("--ratings", type=Path, default=ROOT / "data" / "rating.csv")
    parser.add_argument("--num-ratings", type=int, default=10)
    args = parser.parse_args()
    print("Loading anime catalog and scored ratings…")
    recommender = HybridRecommender(args.anime, args.ratings)
    print(
        f"Loaded {len(recommender.catalog):,} anime and "
        f"{recommender.ratings.nnz:,} scored user–anime ratings."
    )
    interactive(recommender, args.num_ratings)


if __name__ == "__main__":
    main()
