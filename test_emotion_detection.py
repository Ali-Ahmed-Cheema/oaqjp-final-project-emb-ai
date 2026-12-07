"""Unit tests for the Watson emotion detector."""

import unittest
from unittest.mock import Mock, patch

import requests

from EmotionDetection import emotion_detector
from server import app


class EmotionDetectorTests(unittest.TestCase):
    """Verify dominant-emotion results using deterministic API responses."""

    def test_five_assignment_sentences(self):
        test_cases = (
            ("I am glad this happened", "joy"),
            ("I am really mad about this", "anger"),
            ("I feel disgusted just hearing about this", "disgust"),
            ("I am so sad about this", "sadness"),
            ("I am really afraid that this will happen", "fear"),
        )
        for sentence, expected_emotion in test_cases:
            scores = {
                emotion: 0.1
                for emotion in ("anger", "disgust", "fear", "joy", "sadness")
            }
            scores[expected_emotion] = 0.9
            api_response = Mock(
                status_code=200,
                json=Mock(return_value={
                    "emotionPredictions": [{"emotion": scores}],
                }),
            )
            with self.subTest(sentence=sentence):
                with patch("emotion_detection.requests.post",
                           return_value=api_response):
                    result = emotion_detector(sentence)
                self.assertEqual(result["dominant_emotion"], expected_emotion)
                self.assertEqual(set(result), {
                    "anger", "disgust", "fear", "joy", "sadness",
                    "dominant_emotion",
                })

    def test_http_400_returns_complete_empty_result(self):
        api_response = Mock(status_code=400)
        with patch("emotion_detection.requests.post", return_value=api_response):
            result = emotion_detector("unrecognized input")
        self.assertEqual(result, {
            "anger": None,
            "disgust": None,
            "fear": None,
            "joy": None,
            "sadness": None,
            "dominant_emotion": None,
        })

    def test_blank_text_does_not_call_api(self):
        with patch("emotion_detection.requests.post") as post:
            result = emotion_detector("   ")
        post.assert_not_called()
        self.assertIsNone(result["dominant_emotion"])

    def test_non_400_http_errors_are_raised(self):
        api_response = Mock(status_code=500)
        api_response.raise_for_status.side_effect = requests.HTTPError(
            "Watson API request failed."
        )
        with patch("emotion_detection.requests.post", return_value=api_response):
            with self.assertRaises(requests.HTTPError):
                emotion_detector("input with API failure")

    def test_non_numeric_api_scores_are_rejected(self):
        api_response = Mock(
            status_code=200,
            json=Mock(return_value={
                "emotionPredictions": [{
                    "emotion": {
                        "anger": 0.1,
                        "disgust": 0.1,
                        "fear": 0.1,
                        "joy": "unknown",
                        "sadness": 0.1,
                    },
                }],
            }),
        )
        with patch("emotion_detection.requests.post", return_value=api_response):
            with self.assertRaisesRegex(ValueError, "non-numeric"):
                emotion_detector("input with invalid scores")


class EmotionDetectorRouteTests(unittest.TestCase):
    """Verify the Flask route's formatted response and blank-input message."""

    def setUp(self):
        self.client = app.test_client()

    def test_valid_input_returns_all_scores_and_dominant_emotion(self):
        scores = {
            "anger": 0.1,
            "disgust": 0.2,
            "fear": 0.3,
            "joy": 0.4,
            "sadness": 0.5,
            "dominant_emotion": "sadness",
        }
        with patch("server.emotion_detector", return_value=scores):
            response = self.client.post(
                "/emotionDetector",
                data={"textToAnalyze": "sample text"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.get_data(as_text=True),
            "For the given statement, the system response is "
            "'anger': 0.1, 'disgust': 0.2, 'fear': 0.3, "
            "'joy': 0.4 and 'sadness': 0.5. "
            "The dominant emotion is sadness.",
        )

    def test_blank_input_returns_exact_error_message(self):
        with patch("server.emotion_detector") as detector:
            response = self.client.post(
                "/emotionDetector",
                data={"textToAnalyze": "  "},
            )

        detector.assert_not_called()
        self.assertEqual(response.status_code, 400)
        self.assertEqual(
            response.get_data(as_text=True),
            "Invalid text! Please try again!",
        )


if __name__ == "__main__":
    unittest.main()
