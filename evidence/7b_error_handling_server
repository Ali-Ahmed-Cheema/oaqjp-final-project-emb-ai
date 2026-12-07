"""Flask web application for IBM Watson emotion detection."""

from typing import Optional

import requests
from flask import Flask, render_template, request

from EmotionDetection import emotion_detector

app = Flask(__name__)
INVALID_TEXT = "Invalid text! Please try again!"


@app.route("/", methods=["GET"])
def index() -> str:
    """Render the emotion detection form."""
    return render_template("index.html")


@app.route("/emotionDetector", methods=["GET", "POST"])
def detect_emotion() -> str:
    """Analyze submitted text and render all emotion scores."""
    text_to_analyze: Optional[str] = request.values.get("textToAnalyze")
    if text_to_analyze is None:
        text_to_analyze = request.values.get("text")
    if text_to_analyze is None or not text_to_analyze.strip():
        return render_template(
            "index.html",
            error=INVALID_TEXT,
            text_to_analyze=text_to_analyze or "",
        ), 400

    try:
        result = emotion_detector(text_to_analyze)
    except (requests.RequestException, ValueError) as error:
        return render_template(
            "index.html",
            error=f"Emotion detection failed: {error}",
            text_to_analyze=text_to_analyze,
        ), 502

    return render_template(
        "index.html",
        result=result,
        text_to_analyze=text_to_analyze,
    )


if __name__ == "__main__":
    app.run(debug=False)
