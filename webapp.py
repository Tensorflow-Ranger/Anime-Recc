"""Local web interface for the hybrid anime recommender."""

from __future__ import annotations

import os
import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from recommender import PPORecommender


ROOT = Path(__file__).resolve().parent
app = Flask(__name__)
print("Loading anime catalog and PPO policy…")
model = PPORecommender(ROOT / "data" / "anime.csv")
sessions: dict[str, dict] = {}
sessions_lock = threading.RLock()
TARGET_RATINGS = 10
# Vercel's project bundle is read-only. /tmp is writable but ephemeral there;
# local runs keep the existing logs/ default.
DEFAULT_LOG_PATH = Path("/tmp/recommendation_sessions.jsonl") if os.environ.get("VERCEL") else ROOT / "logs" / "recommendation_sessions.jsonl"
LOG_PATH = Path(os.environ.get("ANIMERECC_LOG_PATH", DEFAULT_LOG_PATH))
log_lock = threading.Lock()


def persist_user_session(state: dict) -> None:
    """Persist the current anonymous session as one aggregated database row."""
    env = os.environ
    database_url = next((env[key] for key in (
        "ANIMERECC_RATINGS_DATABASE_URL",
        "ANIMERECC_RATINGS_POSTGRES_URL",
        "ANIMERECC_RATINGS_POSTGRES_PRISMA_URL",
        "ANIMERECC_RATINGS_POSTGRES_URL_NON_POOLING",
        "ANIMERECC_DATABASE_URL", "DATABASE_URL", "POSTGRES_URL",
    ) if env.get(key)), None)
    pg_host = env.get("ANIMERECC_RATINGS_PGHOST") or env.get("ANIMERECC_RATINGS_POSTGRES_HOST")
    pg_database = env.get("ANIMERECC_RATINGS_PGDATABASE") or env.get("ANIMERECC_RATINGS_POSTGRES_DATABASE")
    pg_user = env.get("ANIMERECC_RATINGS_PGUSER") or env.get("ANIMERECC_RATINGS_POSTGRES_USER")
    pg_password = env.get("ANIMERECC_RATINGS_PGPASSWORD") or env.get("ANIMERECC_RATINGS_POSTGRES_PASSWORD")
    pg_port = env.get("ANIMERECC_RATINGS_PGPORT") or env.get("ANIMERECC_RATINGS_POSTGRES_PORT") or "5432"
    if not database_url and not all((pg_host, pg_database, pg_user, pg_password)):
        return
    import psycopg

    if database_url:
        connection_context = psycopg.connect(database_url, connect_timeout=5)
    else:
        connection_context = psycopg.connect(
            host=pg_host, dbname=pg_database, user=pg_user, password=pg_password,
            port=int(pg_port), sslmode="require", connect_timeout=5,
        )
    recommender = state["recommender"]
    ratings = [
        {**item_json(recommender.catalog[aid]), "user_rating": score}
        for aid, score in recommender.profile.items()
    ]
    skipped = [item_json(recommender.catalog[aid]) for aid in recommender.skipped]
    recommendations = []
    if state.get("done"):
        recommendations = [
            {
                **item_json(row["item"]), "predicted_rating": round(row["score"], 4),
                "cf_score": round(row["cf_score"], 4),
                "historical_rating_count": row["historical_count"],
                "historical_raw_mean": round(row["historical_raw_mean"], 4),
            }
            for row in state.get("recommendations", [])
        ]
    with connection_context as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """CREATE TABLE IF NOT EXISTS user_sessions (
                    session_id TEXT PRIMARY KEY,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    completed_at TIMESTAMPTZ,
                    ratings JSONB NOT NULL DEFAULT '[]'::jsonb,
                    skipped JSONB NOT NULL DEFAULT '[]'::jsonb,
                    recommendations JSONB NOT NULL DEFAULT '[]'::jsonb
                )"""
            )
            cursor.execute(
                """INSERT INTO user_sessions
                       (session_id, ratings, skipped, recommendations, completed_at, updated_at)
                   VALUES (%s, %s::jsonb, %s::jsonb, %s::jsonb,
                           CASE WHEN %s THEN NOW() ELSE NULL END, NOW())
                   ON CONFLICT (session_id) DO UPDATE SET
                       ratings = EXCLUDED.ratings,
                       skipped = EXCLUDED.skipped,
                       recommendations = EXCLUDED.recommendations,
                       completed_at = CASE WHEN %s THEN NOW() ELSE user_sessions.completed_at END,
                       updated_at = NOW()""",
                (state["session_id"], json.dumps(ratings), json.dumps(skipped),
                 json.dumps(recommendations), state.get("done", False), state.get("done", False)),
            )


def log_event(session_id: str, event: str, **details) -> None:
    """Append one structured, non-identifying session event to JSONL."""
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "session_id": session_id,
        "event": event,
        **details,
    }
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with log_lock:
        with LOG_PATH.open("a", encoding="utf-8") as log_file:
            log_file.write(json.dumps(entry, ensure_ascii=False) + "\n")
            log_file.flush()


def item_json(item) -> dict:
    return {
        "anime_id": item.anime_id,
        "name": item.name,
        "genres": list(item.genres),
        "type": item.anime_type,
        "episodes": item.episodes,
        "rating": item.catalog_rating,
    }


def state_json(state: dict) -> dict:
    recommender = state["recommender"]
    done = state.get("done", False)
    result = {
        "rated": len(recommender.profile),
        "target": TARGET_RATINGS,
        "done": done,
        "can_finish": bool(recommender.profile) and not done,
        "skipped": len(recommender.skipped),
    }
    if done:
        if "recommendations" not in state:
            state["recommendations"] = recommender.recommendation_diagnostics(10)
        result["recommendations"] = [
            {**item_json(row["item"]), "predicted_rating": round(row["score"], 1)}
            for row in state["recommendations"]
        ]
        result["prompt"] = None
    else:
        item = state.get("pending")
        if item is None:
            item = recommender.next_prompt()
            state["pending"] = item
            log_event(
                state["session_id"], "prompt_shown", prompt=item_json(item),
                rated_count=len(recommender.profile), skipped_count=len(recommender.skipped),
                ratings=[
                    {**item_json(recommender.catalog[aid]), "user_rating": score}
                    for aid, score in recommender.profile.items()
                ],
            )
        result["prompt"] = item_json(item)
    return result


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/session")
def create_session():
    session_id = uuid.uuid4().hex
    with sessions_lock:
        sessions[session_id] = {
            "session_id": session_id, "recommender": model.new_session(),
            "pending": None, "done": False,
        }
        state = sessions[session_id]
        log_event(session_id, "session_started", target_ratings=TARGET_RATINGS)
        try:
            persist_user_session(state)
        except Exception:
            app.logger.exception("Could not create database session record")
        response = state_json(state)
    response["session_id"] = session_id
    return jsonify(response)


@app.get("/api/session/<session_id>")
def get_session(session_id: str):
    with sessions_lock:
        state = sessions.get(session_id)
        if state is None:
            return jsonify({"error": "This session has expired. Start a new one."}), 404
        return jsonify(state_json(state))


@app.get("/api/session/<session_id>/gallery")
def gallery(session_id: str):
    offset = max(0, request.args.get("offset", default=0, type=int))
    limit = min(48, max(1, request.args.get("limit", default=24, type=int)))
    with sessions_lock:
        state = sessions.get(session_id)
        if state is None:
            return jsonify({"error": "This session has expired. Start a new one."}), 404
        recommender = state["recommender"]
        pool = [aid for aid in recommender.popular_prompt_ids
                if aid not in recommender.skipped and recommender._eligible_candidate(recommender.catalog[aid])]
        items = [{**item_json(recommender.catalog[aid]),
                  "user_rating": recommender.profile.get(aid)} for aid in pool[offset:offset + limit]]
        return jsonify({"items": items, "next_offset": offset + len(items), "has_more": offset + len(items) < len(pool)})


@app.post("/api/session/<session_id>/rate")
def rate_gallery_item(session_id: str):
    payload = request.get_json(silent=True) or {}
    anime_id, rating = payload.get("anime_id"), payload.get("rating")
    if not isinstance(anime_id, int) or isinstance(anime_id, bool) or not isinstance(rating, int) or isinstance(rating, bool) or not 1 <= rating <= 10:
        return jsonify({"error": "Choose a rating from 1 to 10."}), 400
    with sessions_lock:
        state = sessions.get(session_id)
        if state is None:
            return jsonify({"error": "This session has expired. Start a new one."}), 404
        recommender = state["recommender"]
        if anime_id not in recommender.catalog or not recommender._eligible_candidate(recommender.catalog[anime_id]):
            return jsonify({"error": "This anime is unavailable."}), 404
        item = recommender.catalog[anime_id]
        recommender.add_rating(anime_id, rating)
        try:
            persist_user_session(state)
        except Exception:
            app.logger.exception("Could not persist submitted anime rating")
            return jsonify({"error": "Your rating could not be saved. Please try again."}), 503
        log_event(session_id, "answer_recorded", prompt=item_json(item),
                  answer={"kind": "rating", "rating": rating}, rated_count=len(recommender.profile),
                  skipped_count=len(recommender.skipped))
        return jsonify({"rated": len(recommender.profile), "target": TARGET_RATINGS,
                        "can_finish": len(recommender.profile) >= TARGET_RATINGS})


@app.post("/api/session/<session_id>/answer")
def answer(session_id: str):
    payload = request.get_json(silent=True) or {}
    response = payload.get("response")
    with sessions_lock:
        state = sessions.get(session_id)
        if state is None:
            return jsonify({"error": "This session has expired. Start a new one."}), 404
        recommender = state["recommender"]
        item = state.get("pending")
        if state.get("done") or item is None:
            return jsonify({"error": "This session is already complete."}), 409

        if response == "unseen":
            recommender.skipped.add(item.anime_id)
            answer = {"kind": "unseen"}
        elif isinstance(response, int) and not isinstance(response, bool) and 1 <= response <= 10:
            recommender.add_rating(item.anime_id, response)
            answer = {"kind": "rating", "rating": response}
        else:
            return jsonify({"error": "Choose a rating from 1 to 10, or mark it unseen."}), 400
        try:
            persist_user_session(state)
        except Exception:
            app.logger.exception("Could not persist session response")
            return jsonify({"error": "Your response could not be saved. Please try again."}), 503
        log_event(
            session_id, "answer_recorded", prompt=item_json(item), answer=answer,
            rated_count=len(recommender.profile), skipped_count=len(recommender.skipped),
        )
        state["pending"] = None
        try:
            return jsonify(state_json(state))
        except RuntimeError as error:
            return jsonify({"error": str(error)}), 409


@app.post("/api/session/<session_id>/finish")
def finish_session(session_id: str):
    with sessions_lock:
        state = sessions.get(session_id)
        if state is None:
            return jsonify({"error": "This session has expired. Start a new one."}), 404
        state["done"] = True
        state["pending"] = None
        result = state_json(state)
        recommender = state["recommender"]
        try:
            persist_user_session(state)
        except Exception:
            app.logger.exception("Could not persist completed session")
            return jsonify({"error": "Your session could not be saved. Please try again."}), 503
        log_event(
            session_id, "recommendations_shown",
            ratings=[
                {**item_json(recommender.catalog[aid]), "user_rating": score}
                for aid, score in recommender.profile.items()
            ],
            skipped=[item_json(recommender.catalog[aid]) for aid in recommender.skipped],
            recommendations=[
                {
                    **item_json(row["item"]), "predicted_rating": round(row["score"], 4),
                    "cf_score": round(row["cf_score"], 4),
                    "historical_rating_count": row["historical_count"],
                    "historical_raw_mean": round(row["historical_raw_mean"], 4),
                }
                for row in state["recommendations"]
            ],
        )
        return jsonify(result)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    print(f"Open http://127.0.0.1:{port} in your browser.")
    app.run(host="127.0.0.1", port=port, threaded=True, debug=False)
