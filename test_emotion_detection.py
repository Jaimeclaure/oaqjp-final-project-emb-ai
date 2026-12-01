import unittest
from unittest.mock import Mock, patch

import requests

from EmotionDetection.emotion_detection import emotion_detector
from server import app


class TestEmotionDetector(unittest.TestCase):
    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_returns_emotion_scores_and_dominant_emotion(self, post):
        response = Mock()
        response.status_code = 200
        response.json.return_value = {
            "emotionPredictions": [
                {
                    "emotion": {
                        "anger": 0.01,
                        "disgust": 0.02,
                        "fear": 0.03,
                        "joy": 0.9,
                        "sadness": 0.04,
                    }
                }
            ]
        }
        post.return_value = response

        result = emotion_detector("I love this new technology.")

        self.assertEqual(result["dominant_emotion"], "joy")
        self.assertEqual(result["joy"], 0.9)
        post.assert_called_once_with(
            "https://sn-watson-emotion.labs.skills.network/v1/watson.runtime.nlp.v1/NlpService/EmotionPredict",
            json={"raw_document": {"text": "I love this new technology."}},
            headers={
                "grpc-metadata-mm-model-id": "emotion_aggregated-workflow_lang_en_stock"
            },
        )

    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_returns_none_scores_for_bad_request(self, post):
        response = Mock(status_code=400)
        post.return_value = response

        result = emotion_detector("invalid request")

        self.assertEqual(
            result,
            {
                "anger": None,
                "disgust": None,
                "fear": None,
                "joy": None,
                "sadness": None,
                "dominant_emotion": None,
            },
        )
        response.raise_for_status.assert_not_called()

    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_returns_none_scores_for_blank_text_without_request(self, post):
        result = emotion_detector("   ")

        self.assertEqual(
            result,
            {
                "anger": None,
                "disgust": None,
                "fear": None,
                "joy": None,
                "sadness": None,
                "dominant_emotion": None,
            },
        )
        post.assert_not_called()

    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_raises_for_other_http_errors(self, post):
        response = Mock(status_code=503)
        response.raise_for_status.side_effect = requests.HTTPError("Service unavailable")
        post.return_value = response

        with self.assertRaises(requests.HTTPError):
            emotion_detector("I love this new technology.")


class TestEmotionDetectorRoute(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_returns_invalid_text_message_for_blank_input(self):
        response = self.client.get(
            "/emotionDetector", query_string={"textToAnalyze": ""}
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_data(as_text=True), "Invalid text! Please try again!")

    @patch("server.emotion_detector")
    def test_returns_formatted_emotion_scores(self, detector):
        detector.return_value = {
            "anger": 0.01,
            "disgust": 0.02,
            "fear": 0.03,
            "joy": 0.9,
            "sadness": 0.04,
            "dominant_emotion": "joy",
        }

        response = self.client.get(
            "/emotionDetector",
            query_string={"textToAnalyze": "I love this new technology."},
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn("The dominant emotion is joy.", response.get_data(as_text=True))


if __name__ == "__main__":
    unittest.main()
