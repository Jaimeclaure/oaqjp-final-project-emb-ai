import requests


def emotion_detector(text_to_analyse):
    if not text_to_analyse or not text_to_analyse.strip():
        return {
            "anger": None,
            "disgust": None,
            "fear": None,
            "joy": None,
            "sadness": None,
            "dominant_emotion": None,
        }

    url = "https://sn-watson-emotion.labs.skills.network/v1/watson.runtime.nlp.v1/NlpService/EmotionPredict"
    payload = {"raw_document": {"text": text_to_analyse}}
    headers = {"grpc-metadata-mm-model-id": "emotion_aggregated-workflow_lang_en_stock"}
    response = requests.post(url, json=payload, headers=headers)

    if response.status_code == 400:
        return {
            "anger": None,
            "disgust": None,
            "fear": None,
            "joy": None,
            "sadness": None,
            "dominant_emotion": None,
        }

    response.raise_for_status()
    emotions = response.json()["emotionPredictions"][0]["emotion"]
    emotion_names = ("anger", "disgust", "fear", "joy", "sadness")
    scores = {name: emotions[name] for name in emotion_names}
    scores["dominant_emotion"] = max(emotion_names, key=scores.get)
    return scores
