# Air Guitar CV

A webcam-based computer-vision experiment that lets a user **play an air guitar with hand motion**.

One hand selects a chord by moving through calibrated screen zones; the other hand triggers a strum through fast vertical motion. The project combines real-time hand tracking, motion smoothing, per-user calibration and low-latency audio feedback.

## How it works

1. A webcam frame is processed with MediaPipe Hand Landmarker.
2. The hand on the chord side selects one of four chord zones: **G, C, D, Em**.
3. The chord range can be calibrated to the user's comfortable arm sweep.
4. A One Euro Filter smooths noisy hand landmarks without making fast movements feel sluggish.
5. Vertical velocity from the strum hand triggers an up/down strum.
6. pygame plays either provided guitar samples or synthesized fallback plucks.

## Features

- Dual-hand webcam tracking
- MediaPipe Tasks API
- Position-based hand roles to avoid mirror/handedness confusion
- Per-user chord-zone calibration
- One Euro Filter smoothing
- Velocity-based strum detection
- Debouncing/cooldown to avoid duplicate strums
- Up/down strum direction
- Low-latency preloaded audio
- Real sample override with synthesized audio fallback

## Project files

- `01_hand_tracking.py` — webcam + two-hand tracking sanity check
- `02_chord_and_strum.py` — chord selection, calibration and strum detection
- `filters.py` — One Euro Filter implementation
- `audio.py` — audio loading/synthesis and playback
- `download_model.py` — downloads the MediaPipe hand-landmarker model
- `test_audio.py` — standalone audio check
- `PROJECT.md` — detailed implementation notes and debugging history

## Setup

```bash
pip install -r requirements.txt
python download_model.py
python 02_chord_and_strum.py
```

Controls:

- `c` — calibrate the chord-hand sweep range
- `q` — quit

## What I learned

The interesting part of this project was not simply detecting hands. Real interaction required dealing with jitter, camera mirroring, calibration differences between users and the tradeoff between smoothing and responsiveness.

An early implementation became too insensitive after smoothing because velocity was calculated again from already-smoothed positions. The final version uses the One Euro Filter's own velocity estimate instead, which keeps jitter low without suppressing real strums.

## Stack

- Python
- OpenCV
- MediaPipe
- pygame
- NumPy

## Status

Working prototype tested with a real webcam. Real guitar samples can be dropped into `sounds/`; otherwise the project generates placeholder plucked-chord audio automatically.
