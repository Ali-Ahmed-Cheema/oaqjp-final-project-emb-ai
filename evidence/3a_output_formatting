"""Emotion detection using the IBM Watson NLP Emotion Prediction API."""

from typing import Optional, TypedDict

import requests

EMOTIONS = ("anger", "disgust", "fear", "joy", "sadness")
API_URL = (
    "https://sn-watson-emotion.labs.skills.network/"
    "v1/watson.runtime.nlp.v1/NlpService/EmotionPredict"
)
MODEL_ID = "emotion_aggregated-workflow_lang_en_stock"
REQUEST_TIMEOUT = 30


class EmotionResult(TypedDict):
    """The five prediction scores and their dominant label."""

    anger: Optional[float]
    disgust: Optional[float]
    fear: Optional[float]
    joy: Optional[float]
    sadness: Optional[float]
    dominant_emotion: Optional[str]


def _empty_result() -> EmotionResult:
    """Return a result with every emotion unset."""
    return {
        "anger": None,
        "disgust": None,
        "fear": None,
        "joy": None,
        "sadness": None,
        "dominant_emotion": None,
    }


def emotion_detector(text_to_analyze: str) -> EmotionResult:
    """Return Watson emotion scores and the dominant emotion for text.

    An HTTP 400 response or invalid text produces a complete result with
    ``None`` values. Other HTTP and transport failures are raised to callers.
    """
    if not isinstance(text_to_analyze, str) or not text_to_analyze.strip():
        return _empty_result()

    response = requests.post(
        API_URL,
        headers={"grpc-metadata-mm-model-id": MODEL_ID},
        json={"raw_document": {"text": text_to_analyze}},
        timeout=REQUEST_TIMEOUT,
    )
    if response.status_code == 400:
        return _empty_result()
    response.raise_for_status()

    payload = response.json()
    try:
        scores = payload["emotionPredictions"][0]["emotion"]
        result: EmotionResult = {
            "anger": scores["anger"],
            "disgust": scores["disgust"],
            "fear": scores["fear"],
            "joy": scores["joy"],
            "sadness": scores["sadness"],
            "dominant_emotion": None,
        }
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError("Watson returned an invalid emotion response.") from error

    if any(not isinstance(result[emotion], (int, float)) for emotion in EMOTIONS):
        raise ValueError("Watson returned non-numeric emotion scores.")

    result["dominant_emotion"] = max(EMOTIONS, key=result.__getitem__)
    return result
