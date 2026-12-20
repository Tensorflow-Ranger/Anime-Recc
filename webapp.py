"""Local web interface for the hybrid anime recommender."""

from __future__ import annotations

import os
import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, jsonify, render_template, request, session
import pandas as pd
from werkzeug.security import check_password_hash, generate_password_hash

from recommender import PPORecommender


ROOT = Path(__file__).resolve().parent
app = Flask(__name__)
app.secret_key = os.environ.get("ANIMERECC_SECRET_KEY", "local-development-key-change-before-deploy")
print("Loading anime catalog and PPO policy…")
model = PPORecommender(ROOT / "data" / "expanded" / "anime.csv")
english_names: dict[int, str] = {}
english_catalog_path = ROOT / "data" / "expanded" / "anime.csv"
if english_catalog_path.exists():
    english_catalog = pd.read_csv(english_catalog_path, usecols=["MAL_ID", "English name"])
    english_names = {
        int(row.MAL_ID): str(row["English name"])
        for _, row in english_catalog.iterrows()
        if pd.notna(row["English name"]) and str(row["English name"]).strip()
    }
    del english_catalog
sessions: dict[str, dict] = {}
sessions_lock = threading.RLock()
TARGET_RATINGS = 10
# Vercel's project bundle is read-only. /tmp is writable but ephemeral there;
# local runs keep the existing logs/ default.
DEFAULT_LOG_PATH = Path("/tmp/recommendation_sessions.jsonl") if os.environ.get("VERCEL") else ROOT / "logs" / "recommendation_sessions.jsonl"
LOG_PATH = Path(os.environ.get("ANIMERECC_LOG_PATH", DEFAULT_LOG_PATH))
log_lock = threading.Lock()


def database_connection():
    env = os.environ
    url_keys = (
        "ANIMERECC_RATINGS_DATABASE_URL", "ANIMERECC_RATINGS_POSTGRES_URL",
        "ANIMERECC_RATINGS_POSTGRES_PRISMA_URL", "ANIMERECC_RATINGS_POSTGRES_URL_NON_POOLING",
        "ANIMERECC_DATABASE_URL", "DATABASE_URL", "DATABASE_URL_UNPOOLED",
        "POSTGRES_URL", "POSTGRES_PRISMA_URL", "POSTGRES_URL_NON_POOLING",
        "NEON_DATABASE_URL", "NEON_DATABASE_URL_UNPOOLED",
    )
    url = next((env[key] for key in url_keys if env.get(key)), None)
    host = env.get("ANIMERECC_RATINGS_PGHOST") or env.get("ANIMERECC_RATINGS_POSTGRES_HOST") or env.get("PGHOST") or env.get("POSTGRES_HOST")
    database = env.get("ANIMERECC_RATINGS_PGDATABASE") or env.get("ANIMERECC_RATINGS_POSTGRES_DATABASE") or env.get("PGDATABASE") or env.get("POSTGRES_DATABASE")
    user = env.get("ANIMERECC_RATINGS_PGUSER") or env.get("ANIMERECC_RATINGS_POSTGRES_USER") or env.get("PGUSER") or env.get("POSTGRES_USER")
    password = env.get("ANIMERECC_RATINGS_PGPASSWORD") or env.get("ANIMERECC_RATINGS_POSTGRES_PASSWORD") or env.get("PGPASSWORD") or env.get("POSTGRES_PASSWORD")
    port = env.get("ANIMERECC_RATINGS_PGPORT") or env.get("ANIMERECC_RATINGS_POSTGRES_PORT") or env.get("PGPORT") or env.get("POSTGRES_PORT") or "5432"
    if not url and not all((host, database, user, password)):
        raise RuntimeError("Account storage needs a Postgres database URL")
    import psycopg
    return psycopg.connect(url, connect_timeout=5) if url else psycopg.connect(host=host, dbname=database, user=user, password=password, port=int(port), sslmode="require", connect_timeout=5)


def ensure_accounts_table(connection):
    with connection.cursor() as cursor:
        cursor.execute("CREATE TABLE IF NOT EXISTS app_users (id BIGSERIAL PRIMARY KEY, email TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL, ratings JSONB NOT NULL DEFAULT '{}'::jsonb, updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW())")
    connection.commit()


def persist_user_session(state: dict) -> None:
    """Persist the current session with the same connection settings used by accounts."""
    connection_context = database_connection()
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
            if state.get("user_id"):
                cursor.execute("UPDATE app_users SET ratings = %s::jsonb, updated_at = NOW() WHERE id = %s", (json.dumps({str(k): v for k, v in recommender.profile.items()}), state["user_id"]))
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


@app.post("/api/auth")
def authenticate():
    payload = request.get_json(silent=True) or {}
    email = str(payload.get("email", "")).strip().lower()
    password = payload.get("password", "")
    action = payload.get("action")
    if len(email) > 254 or "@" not in email or not isinstance(password, str) or len(password) < 8 or len(password) > 200:
        return jsonify({"error": "Enter a valid email and a password of at least 8 characters."}), 400
    try:
        with database_connection() as connection:
            ensure_accounts_table(connection)
            with connection.cursor() as cursor:
                cursor.execute("SELECT id, password_hash, ratings FROM app_users WHERE email = %s", (email,))
                row = cursor.fetchone()
                if action == "signup":
                    if row:
                        return jsonify({"error": "An account with that email already exists."}), 409
                    cursor.execute("INSERT INTO app_users (email, password_hash) VALUES (%s, %s) RETURNING id", (email, generate_password_hash(password)))
                    user_id = cursor.fetchone()[0]
                    ratings = {}
                elif action == "login":
                    if not row or not check_password_hash(row[1], password):
                        return jsonify({"error": "Email or password is incorrect."}), 401
                    user_id, ratings = row[0], row[2] or {}
                else:
                    return jsonify({"error": "Choose sign up or log in."}), 400
        session.clear()
        session["user_id"] = int(user_id)
        session["email"] = email
        session_id = uuid.uuid4().hex
        recommender = model.new_session()
        for aid, rating in ratings.items():
            if int(aid) in recommender.catalog and isinstance(rating, int) and 1 <= rating <= 10:
                recommender.add_rating(int(aid), rating)
        state = {"session_id": session_id, "recommender": recommender, "pending": None, "done": False, "user_id": int(user_id)}
        with sessions_lock:
            sessions[session_id] = state
            persist_user_session(state)
            result = state_json(state)
        result["session_id"] = session_id
        result["email"] = email
        return jsonify(result)
    except Exception:
        app.logger.exception("Account authentication failed")
        return jsonify({"error": "Account storage is unavailable. Connect a Postgres database and try again."}), 503


@app.post("/api/logout")
def logout():
    session.clear()
    return jsonify({"ok": True})


@app.get("/api/account/session")
def account_session():
    user_id = session.get("user_id")
    if not user_id:
        return jsonify({"authenticated": False})
    try:
        with database_connection() as connection:
            ensure_accounts_table(connection)
            with connection.cursor() as cursor:
                cursor.execute("SELECT email, ratings FROM app_users WHERE id = %s", (user_id,))
                row = cursor.fetchone()
        if not row:
            session.clear()
            return jsonify({"authenticated": False})
        recommender = model.new_session()
        for aid, rating in (row[1] or {}).items():
            if int(aid) in recommender.catalog and isinstance(rating, int) and 1 <= rating <= 10:
                recommender.add_rating(int(aid), rating)
        session_id = uuid.uuid4().hex
        state = {"session_id": session_id, "recommender": recommender, "pending": None, "done": False, "user_id": int(user_id)}
        with sessions_lock:
            sessions[session_id] = state
            result = state_json(state)
        result.update(session_id=session_id, email=row[0])
        return jsonify(result)
    except Exception:
        app.logger.exception("Could not restore account profile")
        return jsonify({"error": "Account storage is unavailable."}), 503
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
    query = request.args.get("q", "").strip().casefold()
    with sessions_lock:
        state = sessions.get(session_id)
        if state is None:
            return jsonify({"error": "This session has expired. Start a new one."}), 404
        recommender = state["recommender"]
        pool = [aid for aid in recommender.popular_prompt_ids
                if aid not in recommender.skipped
                and recommender._eligible_candidate(recommender.catalog[aid])
                and (not query
                     or query in recommender.catalog[aid].name.casefold()
                     or query in english_names.get(aid, "").casefold())]
        items = [{**item_json(recommender.catalog[aid]),
                  "user_rating": recommender.profile.get(aid)} for aid in pool[offset:offset + limit]]
        return jsonify({"items": items, "next_offset": offset + len(items), "has_more": offset + len(items) < len(pool)})


@app.post("/api/session/<session_id>/rate")
def rate_gallery_item(session_id: str):
    payload = request.get_json(silent=True) or {}
    anime_id, rating = payload.get("anime_id"), payload.get("rating")
    if (not isinstance(anime_id, int) or isinstance(anime_id, bool)
            or (rating is not None and (not isinstance(rating, int) or isinstance(rating, bool) or not 1 <= rating <= 10))):
        return jsonify({"error": "Choose a rating from 1 to 10, or clear the current rating."}), 400
    with sessions_lock:
        state = sessions.get(session_id)
        if state is None:
            return jsonify({"error": "This session has expired. Start a new one."}), 404
        recommender = state["recommender"]
        if anime_id not in recommender.catalog or not recommender._eligible_candidate(recommender.catalog[anime_id]):
            return jsonify({"error": "This anime is unavailable."}), 404
        item = recommender.catalog[anime_id]
        if rating is None:
            recommender.profile.pop(anime_id, None)
        else:
            recommender.add_rating(anime_id, rating)
        try:
            persist_user_session(state)
        except Exception:
            app.logger.exception("Could not persist submitted anime rating")
            return jsonify({"error": "Your rating could not be saved. Please try again."}), 503
        log_event(session_id, "answer_recorded", prompt=item_json(item),
                  answer={"kind": "rating" if rating is not None else "rating_cleared", "rating": rating}, rated_count=len(recommender.profile),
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
