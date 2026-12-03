import json
import os
import re
import sqlite3

from flask import Flask, jsonify, request, send_from_directory, session
from flask_cors import CORS

import db
from disease_info import DISEASE_INFO, get_disease_info
from model.leaf_validator import validate_leaf_image
from model.preprocess import preprocess_image

MODEL_PATH = "model/plant_disease_model.h5"
CLASS_INDEX_PATH = "model/class_indices.json"

FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "..", "frontend")

app = Flask(__name__, static_folder=FRONTEND_DIR, static_url_path="")
CORS(app, supports_credentials=True)

# NOTE: this is a fixed dev key so sessions survive server restarts during
# development. For a real deployment, set this from an environment variable
# instead of hardcoding it: app.secret_key = os.environ["SECRET_KEY"]
app.secret_key = "dev-only-secret-change-before-deploying"

db.init_db()

_model = None
_class_indices = None


def load_model_and_classes():
    """Lazy-loads the trained model on first request instead of at import
    time, so the server can still start (and return a clear error) even if
    training hasn't been run yet."""
    global _model, _class_indices

    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"No trained model found at {MODEL_PATH}. "
                "Run train_model.py first to produce it."
            )
        import tensorflow as tf
        _model = tf.keras.models.load_model(MODEL_PATH)

    if _class_indices is None:
        if not os.path.exists(CLASS_INDEX_PATH):
            raise FileNotFoundError(
                f"No class_indices.json found at {CLASS_INDEX_PATH}. "
                "It's produced by train_model.py alongside the model file."
            )
        with open(CLASS_INDEX_PATH) as f:
            _class_indices = json.load(f)

    return _model, _class_indices


def require_login():
    """Returns the current user's id, or None if not logged in."""
    return session.get("user_id")


# ---------------------------------------------------------------- pages ----

@app.route("/")
def index():
    return send_from_directory(app.static_folder, "phytoscan.html")


# ----------------------------------------------------------------- auth ----

@app.route("/api/signup", methods=["POST"])
def signup():
    data = request.get_json(silent=True) or {}
    username = (data.get("username") or "").strip()
    password = data.get("password") or ""

    if len(username) < 3:
        return jsonify({"error": "Username must be at least 3 characters."}), 400
    if len(password) < 6:
        return jsonify({"error": "Password must be at least 6 characters."}), 400

    try:
        user_id = db.create_user(username, password)
    except sqlite3.IntegrityError:
        return jsonify({"error": "That username is already taken."}), 409

    session["user_id"] = user_id
    session["username"] = username
    return jsonify({"id": user_id, "username": username})


@app.route("/api/login", methods=["POST"])
def login():
    data = request.get_json(silent=True) or {}
    username = (data.get("username") or "").strip()
    password = data.get("password") or ""

    user = db.verify_user(username, password)
    if not user:
        return jsonify({"error": "Incorrect username or password."}), 401

    session["user_id"] = user["id"]
    session["username"] = user["username"]
    return jsonify({"id": user["id"], "username": user["username"]})


@app.route("/api/logout", methods=["POST"])
def logout():
    session.clear()
    return jsonify({"status": "logged out"})


@app.route("/api/me", methods=["GET"])
def me():
    user_id = require_login()
    if not user_id:
        return jsonify({"error": "Not logged in"}), 401
    return jsonify({"id": user_id, "username": session.get("username")})


# ------------------------------------------------------------- pipeline ----

@app.route("/predict", methods=["POST"])
def predict():
    user_id = require_login()
    if not user_id:
        return jsonify({"error": "Please log in to analyze a specimen."}), 401

    if "image" not in request.files:
        return jsonify({"error": "No image file provided under field name 'image'"}), 400

    # The Live Camera tab sends one frame every 1-4 seconds; logging every
    # single frame to history/dashboard would flood both. It sets
    # save=false for its background frames and save=true only when the
    # user explicitly hits "Capture & save". The regular Scan tab never
    # sends this field, so it defaults to true and keeps saving as before.
    save_scan = (request.form.get("save", "true") or "true").strip().lower() not in ("false", "0", "no")

    image_file = request.files["image"]
    image_bytes = image_file.read()

    # Leaf validation -- runs BEFORE the CNN (and before it's even loaded)
    # so a photo of a wall, hand, floor, or an unusable (dark/blurry) frame
    # never gets a disease name guessed for it. See model/leaf_validator.py.
    is_leaf, reject_reason, _metrics = validate_leaf_image(image_bytes)
    if not is_leaf:
        return jsonify({"error": reject_reason, "leaf_detected": False}), 422

    try:
        model, class_indices = load_model_and_classes()
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 503

    # Image Preprocessing
    tensor = preprocess_image(image_bytes)

    # CNN Model -> Disease Prediction
    predictions = model.predict(tensor)[0]
    top_idx = int(predictions.argmax())
    confidence = float(predictions[top_idx])
    class_label = class_indices[str(top_idx)] if isinstance(list(class_indices.keys())[0], str) else class_indices[top_idx]

    # Display Disease Name and Suggested Treatment
    info = get_disease_info(class_label)

    result = {
        "name": info["name"],
        "species": info["species"],
        "severity": info["severity"],
        "confidence": confidence,
        "rec": info["rec"],
    }

    if save_scan:
        result["id"] = db.save_scan(user_id, result, image_bytes)
    else:
        result["id"] = None

    return jsonify(result)


@app.route("/api/history", methods=["GET"])
def history():
    user_id = require_login()
    if not user_id:
        return jsonify({"error": "Please log in."}), 401
    limit = request.args.get("limit", default=50, type=int)
    return jsonify(db.get_history(user_id, limit=limit))


@app.route("/api/history/<int:scan_id>", methods=["DELETE"])
def delete_one(scan_id):
    user_id = require_login()
    if not user_id:
        return jsonify({"error": "Please log in."}), 401
    deleted = db.delete_scan(user_id, scan_id)
    if not deleted:
        return jsonify({"error": "Scan not found."}), 404
    return jsonify({"status": "deleted"})


@app.route("/api/history", methods=["DELETE"])
def clear_all_history():
    user_id = require_login()
    if not user_id:
        return jsonify({"error": "Please log in."}), 401
    db.clear_history(user_id)
    return jsonify({"status": "cleared"})


@app.route("/api/stats", methods=["GET"])
def stats():
    user_id = require_login()
    if not user_id:
        return jsonify({"error": "Please log in."}), 401
    return jsonify(db.get_stats(user_id))


@app.route("/api/diseases", methods=["GET"])
def diseases():
    return jsonify(DISEASE_INFO)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
