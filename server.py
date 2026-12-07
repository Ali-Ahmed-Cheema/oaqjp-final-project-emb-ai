"""Flask web application for IBM Watson emotion detection."""

from typing import Optional

import requests
from flask import Flask, Response, make_response, render_template, request

from EmotionDetection import emotion_detector

app = Flask(__name__)
INVALID_TEXT = "Invalid text! Please try again!"


@app.route("/", methods=["GET"])
def index() -> str:
    """Render the emotion detection form."""
    return render_template("index.html")


@app.route("/emotionDetector", methods=["GET", "POST"])
def detect_emotion() -> Response:
    """Analyze submitted text and return a formatted plain-text result."""
    text_to_analyze: Optional[str] = request.values.get("textToAnalyze")
    if text_to_analyze is None:
        text_to_analyze = request.values.get("text")
    if text_to_analyze is None or not text_to_analyze.strip():
        return make_response(INVALID_TEXT, 400)

    try:
        result = emotion_detector(text_to_analyze)
    except (requests.RequestException, ValueError) as error:
        return make_response(f"Emotion detection failed: {error}", 502)

    if result["dominant_emotion"] is None:
        return make_response(INVALID_TEXT, 400)

    formatted_response = (
        "For the given statement, the system response is "
        f"'anger': {result['anger']}, "
        f"'disgust': {result['disgust']}, "
        f"'fear': {result['fear']}, "
        f"'joy': {result['joy']} and "
        f"'sadness': {result['sadness']}. "
        f"The dominant emotion is {result['dominant_emotion']}."
    )
    return make_response(formatted_response)


if __name__ == "__main__":
    app.run(debug=False)
