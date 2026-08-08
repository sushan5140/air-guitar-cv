"""
Step 2: Chord zones (left hand) + strum detection (right hand).

Chord hand = whichever tracked hand is on the LEFT side of the frame.
Strum hand = whichever tracked hand is on the RIGHT side of the frame.
We identify hands by screen position rather than the model's Left/Right
label, since that avoids any mirror-flip confusion and matches how a
real guitar is held (fretting hand on the neck/left, strumming hand
over the body/right, for a right-handed player).

If you play "left-handed style", just swap CHORD_SIDE / STRUM_SIDE below.

Uses mediapipe's Tasks API (mp.tasks.vision.HandLandmarker) — the older
mp.solutions.hands API was removed in mediapipe 1.0.0. Requires
models/hand_landmarker.task (run download_model.py if missing).

Hand-position signals are smoothed with a One Euro Filter (see filters.py)
to cut jitter-driven false strums / flickering chord zones while still
reacting quickly to a real swipe.

Chord zones are calibrated to YOUR comfortable arm-sweep range rather than
a fixed fraction of the frame: a hardcoded "left half of the frame" range
puts the leftmost zone right at the frame edge (easy to lose tracking
reaching for it) and the rightmost zone right at the midline (an awkward
reach toward center), and that mapping doesn't match everyone's camera
distance/seating position. Press 'c', then sweep your chord hand fully
left-to-right within a comfortable range for 3 seconds, to recalibrate.

Run: python 02_chord_and_strum.py
Press 'c' to calibrate chord-hand range, 'q' to quit.
"""

import os
import time
import cv2
import mediapipe as mp

from filters import OneEuroFilter
from audio import SoundBank, init_mixer

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode
drawing_utils = mp.tasks.vision.drawing_utils
drawing_styles = mp.tasks.vision.drawing_styles
HAND_CONNECTIONS = mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "hand_landmarker.task")

# ---- Config ----
CHORDS = ["G", "C", "D", "Em"]  # left to right zones
NUM_ZONES = len(CHORDS)

STRUM_VELOCITY_THRESHOLD = 0.6  # normalized y-units PER SECOND (see filters.OneEuroFilter.velocity); tune on your machine
STRUM_COOLDOWN_SEC = 0.20       # debounce so one swipe = one strum

CHORD_SIDE = "left"   # which side of frame controls chord selection
STRUM_SIDE = "right"  # which side of frame triggers strums

# One Euro Filter tuning: low min_cutoff = heavy smoothing at rest (kills
# jitter); beta > 0 lets the filter open up and track fast motion (a real
# strum) with less lag. These are reasonable starting points, not tuned.
STRUM_Y_FILTER = dict(min_cutoff=0.8, beta=0.4, d_cutoff=1.0)
CHORD_X_FILTER = dict(min_cutoff=1.0, beta=0.3, d_cutoff=1.0)

# Default chord-hand x range (normalized), used until you calibrate with
# 'c'. Inset a bit from [0, 0.5] so the default doesn't require reaching
# to the literal frame edge or all the way to the midline.
DEFAULT_CHORD_RANGE = (0.05, 0.45)
CALIBRATION_DURATION_SEC = 3.0
MIN_CALIBRATION_SPAN = 0.08  # reject a calibration sweep this narrow (probably a fumble, not a real sweep)


def zone_for_x(x_norm: float, num_zones: int) -> int:
    """Map a normalized x (0-1) to a zone index (0 to num_zones-1)."""
    idx = int(x_norm * num_zones)
    return max(0, min(num_zones - 1, idx))


def hand_center(landmarks):
    """Average of wrist (0) and middle-finger MCP (9): a more stable
    'hand position' than the wrist alone, since it damps rotation-driven
    wrist jitter that doesn't reflect real strumming/chord motion."""
    wrist = landmarks[0]
    middle_mcp = landmarks[9]
    return (wrist.x + middle_mcp.x) / 2.0, (wrist.y + middle_mcp.y) / 2.0


def main():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. Run download_model.py first."
        )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    init_mixer()
    sound_bank = SoundBank(CHORDS)

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )

    last_strum_time = 0.0
    current_chord_idx = 0

    strum_y_filter = OneEuroFilter(**STRUM_Y_FILTER)
    chord_x_filter = OneEuroFilter(**CHORD_X_FILTER)

    calib_min_x, calib_max_x = DEFAULT_CHORD_RANGE
    calibrating = False
    calib_start_time = None
    calib_observed_min = None
    calib_observed_max = None

    start_time = time.time()

    with HandLandmarker.create_from_options(options) as landmarker:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            now = time.time()
            timestamp_ms = int((now - start_time) * 1000)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            # Draw zone overlay for the chord side, sized to the calibrated range
            zone_px_lo = int(calib_min_x * w)
            zone_px_hi = int(calib_max_x * w)
            zone_span_px = max(zone_px_hi - zone_px_lo, NUM_ZONES)
            for i, chord in enumerate(CHORDS):
                x0 = zone_px_lo + i * zone_span_px // NUM_ZONES
                x1 = zone_px_lo + (i + 1) * zone_span_px // NUM_ZONES
                color = (0, 200, 0) if i == current_chord_idx else (80, 80, 80)
                cv2.rectangle(frame, (x0, 0), (x1, h), color, 2)
                cv2.putText(
                    frame, chord, (x0 + 10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2,
                )

            cv2.line(frame, (w // 2, 0), (w // 2, h), (255, 255, 255), 1)
            cv2.putText(frame, "STRUM ZONE", (w // 2 + 20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

            if calibrating:
                remaining = max(0.0, CALIBRATION_DURATION_SEC - (now - calib_start_time))
                cv2.putText(frame, f"CALIBRATING - sweep hand L/R ({remaining:.1f}s)", (10, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            else:
                cv2.putText(frame, "Press 'c' to calibrate chord range", (10, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)

            strum_hand_seen = False

            if result.hand_landmarks:
                for landmarks in result.hand_landmarks:
                    cx_norm, cy_norm = hand_center(landmarks)
                    cx, cy = int(cx_norm * w), int(cy_norm * h)

                    on_left = cx_norm < 0.5

                    drawing_utils.draw_landmarks(
                        frame, landmarks, HAND_CONNECTIONS,
                        drawing_styles.get_default_hand_landmarks_style(),
                        drawing_styles.get_default_hand_connections_style(),
                    )

                    if on_left and CHORD_SIDE == "left":
                        if calibrating:
                            calib_observed_min = cx_norm if calib_observed_min is None else min(calib_observed_min, cx_norm)
                            calib_observed_max = cx_norm if calib_observed_max is None else max(calib_observed_max, cx_norm)

                        smoothed_x = chord_x_filter.filter(cx_norm, now)
                        # x within the calibrated chord range, scaled 0-1 across it
                        span = max(calib_max_x - calib_min_x, 1e-6)
                        x_in_range = (smoothed_x - calib_min_x) / span
                        x_in_range = max(0.0, min(0.999999, x_in_range))
                        current_chord_idx = zone_for_x(x_in_range, NUM_ZONES)
                        cv2.circle(frame, (cx, cy), 12, (0, 255, 0), -1)

                    elif (not on_left) and STRUM_SIDE == "right":
                        strum_hand_seen = True
                        strum_y_filter.filter(cy_norm, now)
                        cv2.circle(frame, (cx, cy), 12, (0, 100, 255), -1)

            if calibrating and (now - calib_start_time) >= CALIBRATION_DURATION_SEC:
                calibrating = False
                if calib_observed_min is not None and (calib_observed_max - calib_observed_min) >= MIN_CALIBRATION_SPAN:
                    calib_min_x, calib_max_x = calib_observed_min, calib_observed_max
                    chord_x_filter.reset()
                    print(f"Calibrated chord range: [{calib_min_x:.3f}, {calib_max_x:.3f}]")
                else:
                    print("Calibration sweep too small - keeping previous chord range.")

            if not strum_hand_seen:
                # Hand occluded/left frame: don't let the filter's internal
                # state produce a false velocity spike when it reappears.
                strum_y_filter.reset()
            else:
                # Use the filter's own internal velocity estimate rather than
                # re-differencing consecutive filtered outputs: the filter
                # already computes this to decide how much to smooth, and
                # manually re-diffing its (smoothed) output double-dampens
                # real fast motion, understating genuine strums.
                velocity = strum_y_filter.velocity
                if abs(velocity) > STRUM_VELOCITY_THRESHOLD and (now - last_strum_time) > STRUM_COOLDOWN_SEC:
                    direction = "DOWN" if velocity > 0 else "UP"
                    chord = CHORDS[current_chord_idx]
                    print(f"STRUM {direction} -> {chord} (velocity={velocity:.2f}/s)")
                    sound_bank.play(chord, direction)
                    last_strum_time = now

            cv2.putText(frame, f"Chord: {CHORDS[current_chord_idx]}", (10, h - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

            cv2.imshow("Air Guitar", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("c") and not calibrating:
                calibrating = True
                calib_start_time = now
                calib_observed_min = None
                calib_observed_max = None
                print("Calibrating chord range - sweep your chord hand fully left-right for 3 seconds...")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
