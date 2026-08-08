# Air Guitar CV Project

## 1. What This Is

A computer-vision "air guitar" project inspired by viral Instagram reels (CV-controlled car steering, CV-triggered Naruto hand-sign VFX). The goal: use a real webcam, MediaPipe hand tracking, and pygame audio to let someone mime playing guitar in the air — one hand selects a chord by its position, the other hand's swipe motion triggers a strum sound. Intended as a short-form video demo (novelty/shareability matters as much as functionality).

This was scoped in a prior Claude.ai chat conversation (planning + initial code, no live webcam available there to test/tune). Handed off to Claude Code specifically because it can run locally against the real webcam and iterate live — the prior conversation could only write code blind, not test it.

This lives as its own independent project, separate from any other codebase on this machine.

## 2. Key Decisions Made (and why)

- **Trigger mechanism: "zone = chord, strum = trigger" (both, not either/or).** Mirrors how a real guitar works: fretting hand picks the chord shape, strumming hand picks the timing.
- **Two-hand identification by screen position, not MediaPipe's Left/Right label.** Avoids mirror-flip confusion. Confirmed working on real hardware.
- **Stack: MediaPipe HandLandmarker (Tasks API) + OpenCV + pygame.mixer.** See "mediapipe 1.0.0" note below — the API differs from what was originally planned against.
- **Chord set: G, C, D, Em, left-to-right across 4 zones.**
- **Strum detection via y-velocity of the strum-hand**, using a One Euro Filter's own internal velocity estimate (see Bugs Found and Fixed) rather than raw frame-to-frame delta.
- **Chord-hand x-range is calibrated per-user** (press 'c'), not hardcoded to half the frame — see Bugs Found and Fixed.
- **Rejected project alternatives (for context, not to be re-proposed):** invisibility cloak, basic air-drum, hand-tracked drawing/spellcasting canvas, punch-triggered VFX, face-tracked anime VTuber avatar, air-drawing AI guessing game, pose-controlled ragdoll puppet, DIY webcam motion-capture for 3D character, gesture-controlled archery game.

## 3. What's Been Built So Far

### `01_hand_tracking.py`
Webcam capture + MediaPipe HandLandmarker sanity check. Draws landmarks + handedness label + confidence. Confirmed working on real hardware. Quit with 'q'.

### `02_chord_and_strum.py`
- Chord hand (left of frame midline) selects one of 4 zones (G/C/D/Em) by x-position, calibrated to the user's own comfortable sweep range (press 'c', sweep hand for 3s).
- Strum hand (right of frame midline) triggers a strum on a fast enough y-velocity swipe (via One Euro Filter velocity estimate), debounced with a cooldown.
- On trigger, plays a chord/direction-specific sound via `audio.SoundBank` and prints `STRUM <dir> -> <chord>`.
- Confirmed working end-to-end: 40+ strums across all 4 chords and both directions registered correctly in live testing.
- Quit with 'q'.

### `filters.py`
One Euro Filter implementation (Casiez et al., CHI 2012) — smooths noisy landmark position while staying responsive to fast motion. Exposes `.velocity` (units/sec), which strum detection uses directly.

### `audio.py`
Preloads one `pygame.mixer.Sound` per (chord, direction) at startup — no synthesis/disk I/O in the strum hot path (latency-critical). Loads a real sample from `sounds/<chord>_<direction>.wav` if present, else synthesizes a placeholder pluck (decaying sine partials + harmonics, with a per-string stagger to approximate a strum sweep).

### `download_model.py`
Downloads `models/hand_landmarker.task`, required by mediapipe's Tasks API. Not committed to git (binary, easily re-fetched).

## 4. Bugs Found and Fixed

- **mediapipe 1.0.0 dropped the `mp.solutions.hands` API entirely**, replaced by `mp.tasks.vision.HandLandmarker` (the Tasks API). This project was originally written against the old API (never run) and crashed immediately (`AttributeError: module 'mediapipe' has no attribute 'solutions'`) the first time it touched real hardware/a real install. Both scripts were ported to the Tasks API, which requires a downloaded `.task` model file (`download_model.py`) instead of being bundled. **Lesson: this is the same class of issue flagged in AGENTS.md for Next.js 16 — pinned/recent major-version dependencies can differ from training-data assumptions; verify actual installed APIs rather than assuming.**
- **Strum detection barely triggered (~4 of ~45 real strums) after adding jitter smoothing.** Root cause: strum velocity was computed by re-differencing two already-smoothed (One Euro Filter) y-values, which double-dampens the signal — the filter already computes an internal velocity estimate (`dx_hat`) to decide how much to smooth, and manually re-diffing its output understates real fast motion. Fixed by exposing that internal estimate as `OneEuroFilter.velocity` and using it directly for strum detection, with the threshold recalibrated to velocity units (per second) instead of raw per-frame delta.
- **Chord-zone switching felt "hectic"/arm had to leave the frame.** Root cause: chord zones were hardcoded to `x ∈ [0, 0.5]` of the frame — the G zone sat right at the literal left edge (hand tracking lost when reaching for it) and the Em zone sat right at the frame midline (an awkward reach toward center). This fixed range assumed everyone's comfortable arm-sweep matches exactly half the camera frame, which doesn't hold across different camera distances/seating positions. Fixed with a calibration step: press 'c', sweep the chord hand across its actual comfortable range for 3 seconds, and zones map to that observed range instead. Confirmed this fixed the issue in live testing.
- **Killing the OpenCV window process via a hard process kill (rather than pressing 'q') can leave the webcam device in a bad state on Windows** — the next `cv2.VideoCapture(0)` opens successfully but frame reads fail almost immediately, causing the read loop to exit cleanly (exit code 0, no traceback) within a couple seconds. Symptom looked like "the script isn't working" but was actually a stale device handle. Fix: close the window with 'q' from inside the script when possible; if it must be killed externally, check for and kill any orphaned `python.exe` processes and give the OS a moment before reopening the camera.

## 5. What's Left / Open Items

1. **Real audio samples (optional).** Currently uses synthesized placeholder plucks (confirmed audible and correctly triggered). Drop real recordings into `sounds/<chord>_<direction>.wav` (see `sounds/README.md`) to replace them — no code changes needed, `audio.py` picks them up automatically.
2. **Visual polish.** Flash effect on the active zone at the moment of a strum hit (not implemented yet).
3. **Latency feel check.** Works and sounds correct; hasn't been explicitly stress-tested for perceived audio latency during fast strumming.
4. **Record the final demo video.**

## 6. Practical Notes

- Python venv lives in `venv/` in this directory. Activate with `venv\Scripts\activate` (PowerShell: `venv\Scripts\Activate.ps1`).
- Dependencies: `mediapipe`, `opencv-python`, `pygame` — see `requirements.txt`. Run `python download_model.py` once after a fresh clone/install to fetch `models/hand_landmarker.task` (gitignored).
- Both scripts are `cv2.imshow()` desktop-window apps needing a real display and webcam. Always quit with 'q' from inside the app rather than killing the process externally (see Bugs Found and Fixed).
- `test_audio.py` is a scratch script used during debugging to isolate audio playback from the webcam loop; kept around as a quick standalone audio sanity check.
