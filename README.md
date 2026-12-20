# Hybrid anime recommender

This is a cold-start anime recommender built from `data/anime.csv` and
`data/rating.csv`. The website presents a popularity-ordered gallery, lets
users rate any titles they know, and returns ten recommendations when they
choose to finish.

## Run it

```sh
python3 -m pip install -r requirements-training.txt
python3 webapp.py
```

## Deploy to Vercel

Vercel detects the Flask application exported as `app` from the root
`app.py`, uses Python 3.12 from `.python-version`, and installs packages from
`requirements.txt`. Import this repository into Vercel and deploy with the
project root set to this directory. `vercel.json` sets the function duration.

The website uses the PPO actor and `data/anime.csv`; it does not load
`data/rating.csv` or build the collaborative filtering matrix. The terminal
recommender continues to use both CSV files. Include
`models/ppo_actor.npz` in the deployment so the website can load its
policy. Keep `data/anime.csv`, `templates/index.html`, and
`models/ppo_actor.npz` in the repository so the deployment can load them.

## Persist submitted ratings

The website appends rating events to the local JSONL log. On Vercel that log
is under `/tmp`, so it is temporary. To keep submitted ratings, connect a
Postgres database through the Vercel Marketplace (for example Neon) and connect
it to the project. The app accepts `DATABASE_URL` / `ANIMERECC_DATABASE_URL`,
the integration's prefixed `ANIMERECC_RATINGS_*_URL` variables, or its prefixed
Postgres host/user/database/password variables. It creates a `user_sessions`
table and keeps one row per session, updating the row as the user rates or
skips titles. Each row contains the full rated profile, skipped titles, and,
after completion, the recommendations shown. Session IDs are random; rows do
not include IP addresses or account details.

You can review or export the collected rows in the database query tool:

```sql
SELECT session_id, created_at, updated_at, completed_at, ratings, skipped,
       recommendations
FROM user_sessions
ORDER BY updated_at DESC;
```

Without a database URL, ratings still appear in the local JSONL log, but Vercel
may discard that file. A database keeps rating events even if a function
instance restarts; the interactive session itself can still expire because
session state currently lives in function memory.

Vercel instances are temporary: browser sessions live in function memory and
can expire between requests or instance restarts. Logs are written under
`/tmp` and may be discarded. This is suitable for a prototype deployment; use
persistent storage for reliable session continuity.

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000). Port 8000 avoids the
macOS service using port 5000. You can choose another port with `PORT=8080
python3 webapp.py`. To use the original
terminal flow instead, run `python3 recommender.py`.

For a different number of ratings or alternate CSV locations:

```sh
python3 recommender.py --num-ratings 10 --anime data/anime.csv --ratings data/rating.csv
```

At each prompt, enter a whole-number rating from 1 to 10, `u` if you have not
seen the title, or `done` after at least 10 ratings. Unseen titles do not count
toward the recommended minimum. The web interface shows a finish button after
10 ratings and lets the user continue rating for a stronger profile.

## How it works

### Offline shared PPO policy

Install training dependencies and train a shared actor and critic from the
MAL ratings file:

```sh
python3 -m pip install -r requirements-training.txt
python3 train_ppo.py --episodes 4000
```

Each simulated episode samples one MAL user, reveals a small warm-start set of
their ratings, and uses later held-out ratings as feedback for recommendations.
PPO trains one policy across all sampled users. Candidate features contain the
catalog's support-shrunk average, popularity, current profile's mean score, and
genre preference computed from ratings already revealed to the simulated user.
The held-out reward score is never included in those candidate features. The
trained shared checkpoint is saved at `models/ppo_actor_critic.pt`. The website
runs a catalog-only PPO recommender: it uses catalog rating and popularity as
priors, asks an initial familiar title, then ranks subsequent prompts and final
picks with the PPO actor. It needs no historical ratings matrix at runtime.
The terminal hybrid recommender still uses its actor alongside collaborative
filtering. This is a ratings-driven simulated user environment rather than
interactive online training.

### Larger-data PPO run

For a larger MAL-only run, `data/expanded/` contains the 2020 MAL `anime.csv`
and `rating_complete.csv` snapshot. The ratings CSV came from the public
[Hugging Face mirror](https://huggingface.co/datasets/profoz/anime_rating_complete)
of [Hernan4444's MAL dataset](https://github.com/Hernan4444/MyAnimeList-Database).
It has 57,633,278 ratings, 310,059 users, and 16,872 anime IDs, compared with
7,813,737 ratings, 73,515 users, and 11,200 anime IDs in this repository's
ratings CSV. The larger experiment had 261,877 users with enough eligible
ratings after applying the recommender's title filters.

The rating CSV is not committed to Git. Re-fetch both source files with:

```sh
mkdir -p data/expanded
curl -L --fail -o data/expanded/rating_complete.csv \
  https://huggingface.co/datasets/profoz/anime_rating_complete/resolve/main/rating_complete.csv
curl -L --fail -o data/expanded/anime.csv \
  https://raw.githubusercontent.com/Hernan4444/MyAnimeList-Database/master/data/anime.csv
```

The initial expanded-data run used 4,000 episodes. After increasing the
training budget, the 20,000-episode run used the same seed and dataset:

```sh
python3 train_ppo.py \
  --anime data/expanded/anime.csv \
  --ratings data/expanded/rating_complete.csv \
  --episodes 20000 --seed 17 \
  --output models/ppo_actor_critic_expanded_20k.pt
```

The 20,000-episode run completed with mean simulated reward 0.757 at its final
update (rewards are centered and scaled held-out ratings). This is a training
rollout metric, not an independent test-set result. The expanded checkpoints
are kept separate from the default app checkpoint.

Compare both actors and a random choice on the same 1,000 simulated profiles
from the expanded dataset:

```sh
python3 evaluate_ppo.py \
  --anime data/expanded/anime.csv \
  --ratings data/expanded/rating_complete.csv \
  --users 1000 --seed 701
```

The 4,000-episode expanded-data actor averaged 9.123/10 on this comparison,
versus 9.060/10 for the original-data actor and 7.818/10 for random. Comparing
the two expanded-data checkpoints on the same seed and profiles, the 20,000-
episode actor averaged 9.129/10 versus 9.123/10 for the 4,000-episode actor.
Each score is the first pick's known rating from that user's held-out candidate
set. This simulated offline comparison can include users seen in training; it
is not user-disjoint.

- **Collaborative filtering:** user-centered item-to-item cosine similarity
  over scored historical ratings adjusts a support-shrunk title average. A
  user's rating contributes relative to the fixed 5.5 midpoint of the 1–10
  scale, so a high rating is positive even when the source anime's historical
  average is equally high. Final recommendations are ranked only by this
  estimate; genre tags are display metadata, not scoring features.
- **Prompt selection:** a per-session linear Thompson sampling model uses the
  collaborative estimate, historical average, and popularity to choose the
  next title to ask about. The user's 1–10 rating is the reward; `u` is a skip
  and gives no reward. Genre tags do not affect prompt or final selection.
- **Familiar onboarding prompts:** prompts start from the 100 anime with the
  most members in the catalog, then expand to the top 500 and 2,000 if those
  have all been rated or skipped.
- **Candidate quality floor:** final candidates need at least 100 scored
  historical ratings. Low-support averages are shrunk toward the global mean;
  negative item similarities are ignored and similarity confidence is reduced
  when few people rated both titles. Kids, Music, Special, and non-movie titles
  with at most two episodes are excluded. Movies and recognized later-season
  titles are removed before building the ratings matrix. Detection uses season
  wording and known catalog title markers. Titles rated or skipped during
  onboarding are also excluded from the final list.
- **Web experience:** the browser presents one title at a time, accepts ratings
  or an unseen response, shows progress, and presents the ten recommendations.
  Each browser tab has an independent in-memory feedback session.
- **Title display:** English titles appear first, with the romanized Japanese
  title below when available. Names are looked up by MAL ID from AniList, with
  Jikan as a fallback; this needs an internet connection. If both services are
  unavailable, the interface reports that the English title could not be loaded.

The terminal hybrid recommender uses an in-memory sparse user–anime matrix, so
it loads the full ratings file at startup. The website does not. This is a
prototype: web sessions and feedback are kept in memory and reset when the
server restarts. Offline validation,
persistent user profiles, and production serving have not been added yet.

## Session investigation logs

The web app appends structured JSON Lines events to
`logs/recommendation_sessions.jsonl`. Each session records its start, each title
shown and answer (rating or unseen), and the final recommendations with their
collaborative scores and historical rating counts. The log also includes anime IDs, genres, type, and episode
count so unexpected picks can be traced to the catalog and ranking inputs. It
does not record IP addresses or other request details. Logs are local and are
not removed when the server restarts. Set `ANIMERECC_LOG_PATH` to write them to
another path.
