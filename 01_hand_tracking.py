"""
Step 1: Webcam + dual-hand tracking.

Confirms MediaPipe can see both hands and correctly labels them
Left/Right, and draws the landmarks so you can visually verify
tracking quality before building the chord/strum logic on top.

NOTE: mediapipe 1.0.0 dropped the old `mp.solutions.hands` API in favor
of the newer Tasks API (`mp.tasks.vision.HandLandmarker`), which is what
this script uses. It requires a downloaded model file at
models/hand_landmarker.task (see download_model.py if it's missing).

Run: python 01_hand_tracking.py
Press 'q' to quit.
"""

import os
import time

import cv2
import mediapipe as mp

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode
drawing_utils = mp.tasks.vision.drawing_utils
drawing_styles = mp.tasks.vision.drawing_styles
HAND_CONNECTIONS = mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "hand_landmarker.task")


def main():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. Run download_model.py first."
        )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (index 0). Try a different index if you have multiple cameras.")

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )

    start_time = time.time()

    with HandLandmarker.create_from_options(options) as landmarker:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                print("Failed to read frame from webcam.")
                break

            # Selfie-view mirror so movement feels natural on screen
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            timestamp_ms = int((time.time() - start_time) * 1000)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            if result.hand_landmarks:
                for landmarks, handedness in zip(result.hand_landmarks, result.handedness):
                    # NOTE: because we flip the frame for mirror view, the
                    # handedness label is also mirrored relative to the
                    # flipped image. What the model calls "Left" here is
                    # actually the viewer's left hand on screen post-flip.
                    # We verify this visually in step 2 rather than trust it blindly.
                    label = handedness[0].category_name
                    score = handedness[0].score

                    drawing_utils.draw_landmarks(
                        frame,
                        landmarks,
                        HAND_CONNECTIONS,
                        drawing_styles.get_default_hand_landmarks_style(),
                        drawing_styles.get_default_hand_connections_style(),
                    )

                    # Wrist landmark (index 0) for label placement
                    h, w, _ = frame.shape
                    wrist = landmarks[0]
                    cx, cy = int(wrist.x * w), int(wrist.y * h)
                    cv2.putText(
                        frame,
                        f"{label} ({score:.2f})",
                        (cx - 40, cy - 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2,
                    )

            cv2.imshow("Air Guitar - Hand Tracking Check", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
