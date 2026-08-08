"""
Downloads the hand_landmarker.task model file required by mediapipe's
Tasks API (mp.tasks.vision.HandLandmarker), used by the mediapipe 1.0.0
API this project targets (the old mp.solutions.hands API was removed).

Run: python download_model.py
"""

import os
import urllib.request

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "hand_landmarker.task")


def main():
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    print(f"Downloading {MODEL_URL} -> {MODEL_PATH}")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Done.")


if __name__ == "__main__":
    main()
