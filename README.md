# Hybrid anime recommender

This is a first working version of a cold-start anime recommender built from
`data/anime.csv` and `data/rating.csv`. It gathers ratings until the user is
ready to finish, recommends at least 10 ratings, skips titles they have not
seen, then returns the 5 unrated titles with the highest estimated ratings.

## Run it

```sh
python3 -m pip install -r requirements.txt
python3 webapp.py
```

## Deploy to Vercel

Vercel detects the Flask application exported as `app` from the root
`app.py`, and installs the packages in `requirements.txt`. Import this
repository into Vercel and deploy with the project root set to this directory.

The two catalog files are required at `data/anime.csv` and
`data/rating.csv`. Both CSVs are tracked with Git LFS; `.gitignore` continues
to exclude other files under `data/`. Push the LFS objects as well as the Git
commit before deploying (for example, `git lfs push origin master`). Vercel
supports Git LFS for connected Git deployments. Check your Git host's LFS
storage and bandwidth quotas because `rating.csv` is about 106 MB.

Vercel instances are temporary: browser sessions live in function memory and
can expire between requests, and logs are written under `/tmp` and may be
discarded. Use persistent storage if sessions or logs need to survive instance
restarts.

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

The model uses an in-memory sparse user–anime matrix, so the full ratings file
is loaded at startup. This is a prototype: web sessions and bandit feedback are
kept in memory and reset when the server restarts. Offline validation,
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
