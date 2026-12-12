
from flask import Flask, request, jsonify
from pathlib import Path
from PIL import Image, UnidentifiedImageError
import json

from model import predict_image


app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
METRICS_PATH = BASE_DIR / "metrics.json"


def load_metrics():
    if not METRICS_PATH.exists():
        raise FileNotFoundError("metrics.json not found")

    with open(METRICS_PATH, "r") as f:
        return json.load(f)


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "Food-101 Classification API",
        "student_id": "FA23-BCS-007",
        "endpoints": [
            "GET /accuracy",
            "POST /predict"
        ]
    })


@app.route("/accuracy", methods=["GET"])
def accuracy():

    try:
        metrics = load_metrics()

        return jsonify({
            "accuracy": metrics["accuracy"],
            "model_version": metrics["model_version"],
            "trained_on_batch": metrics["trained_on_batch"],
            "gpus": metrics["gpus"],
            "train_minutes": metrics["train_minutes"],
            "student_id": metrics["student_id"]
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500


@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return jsonify({
            "error": "Please upload an image using the image field"
        }), 400

    uploaded_file = request.files["image"]

    if uploaded_file.filename == "":
        return jsonify({
            "error": "No image selected"
        }), 400

    try:
        image = Image.open(uploaded_file.stream)

        result = predict_image(image)

        return jsonify(result)

    except (UnidentifiedImageError, OSError):
        return jsonify({
            "error": "Invalid or unsupported image file"
        }), 400

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False
    )
