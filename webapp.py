"""Local web interface for the hybrid anime recommender."""

from __future__ import annotations

import os
import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from recommender import HybridRecommender


ROOT = Path(__file__).resolve().parent
app = Flask(__name__)
print("Loading anime catalog and historical ratings…")
model = HybridRecommender(ROOT / "data" / "anime.csv", ROOT / "data" / "rating.csv")
sessions: dict[str, dict] = {}
sessions_lock = threading.RLock()
TARGET_RATINGS = 10
# Vercel's project bundle is read-only. /tmp is writable but ephemeral there;
# local runs keep the existing logs/ default.
DEFAULT_LOG_PATH = Path("/tmp/recommendation_sessions.jsonl") if os.environ.get("VERCEL") else ROOT / "logs" / "recommendation_sessions.jsonl"
LOG_PATH = Path(os.environ.get("ANIMERECC_LOG_PATH", DEFAULT_LOG_PATH))
log_lock = threading.Lock()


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
        "can_finish": len(recommender.profile) >= TARGET_RATINGS and not done,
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
        if len(state["recommender"].profile) < TARGET_RATINGS:
            return jsonify({"error": f"Rate at least {TARGET_RATINGS} anime before finishing."}), 400
        state["done"] = True
        state["pending"] = None
        result = state_json(state)
        recommender = state["recommender"]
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
