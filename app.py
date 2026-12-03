"""
Plant Disease Prediction - Flask web app
Author: Yogesh Saini (Reg. No. 12529474)

Run:
    python app.py
Then open http://127.0.0.1:5000 in your browser.
"""
import json
import os
import re

import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError

from advice import get_advice

IMG_SIZE = (224, 224)
MODEL_PATH = os.path.join("model", "plant_model.keras")
CLASSES_PATH = os.path.join("model", "class_names.json")
ALLOWED = {"png", "jpg", "jpeg", "webp", "bmp"}
LOW_CONFIDENCE = 0.60

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB upload limit

_model = None
_class_names = None


def load_model():
    """Load the trained model once, on first use."""
    global _model, _class_names
    if _model is None:
        if not (os.path.exists(MODEL_PATH) and os.path.exists(CLASSES_PATH)):
            raise FileNotFoundError(
                "Trained model not found. Run train.py first (see README.md)."
            )
        import tensorflow as tf  # imported here so the page loads fast

        _model = tf.keras.models.load_model(MODEL_PATH)
        with open(CLASSES_PATH) as f:
            _class_names = json.load(f)
    return _model, _class_names


def pretty(class_name):
    """'Tomato___Late_blight' -> ('Tomato', 'Late blight')"""
    parts = class_name.split("___")
    crop = parts[0]
    disease = parts[1] if len(parts) > 1 else class_name
    clean = lambda s: re.sub(r"\s+", " ", s.replace("_", " ")).strip()
    return clean(crop), clean(disease)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    file = request.files.get("image")
    if file is None or file.filename == "":
        return jsonify(error="Please choose a leaf image."), 400
    ext = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if ext not in ALLOWED:
        return jsonify(error="Unsupported file type. Use JPG, PNG or WEBP."), 400

    try:
        image = Image.open(file.stream).convert("RGB").resize(IMG_SIZE)
    except (UnidentifiedImageError, OSError):
        return jsonify(error="Could not read this image. Try another file."), 400

    try:
        model, class_names = load_model()
    except FileNotFoundError as e:
        return jsonify(error=str(e)), 503

    batch = np.expand_dims(np.array(image, dtype="float32"), axis=0)
    probs = model.predict(batch, verbose=0)[0]
    top = np.argsort(probs)[::-1][:3]

    best = class_names[int(top[0])]
    crop, disease = pretty(best)
    confidence = float(probs[top[0]])
    healthy = "healthy" in best.lower()

    return jsonify(
        crop=crop,
        disease="Healthy" if healthy else disease,
        healthy=healthy,
        confidence=round(confidence * 100, 1),
        low_confidence=confidence < LOW_CONFIDENCE,
        advice=get_advice(best),
        top3=[
            {
                "label": " - ".join(pretty(class_names[int(i)])),
                "confidence": round(float(probs[i]) * 100, 1),
            }
            for i in top
        ],
    )


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="Image is too large (max 8 MB)."), 413


if __name__ == "__main__":
    app.run(debug=True)
