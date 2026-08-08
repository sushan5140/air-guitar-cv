"""
Step 3: audio playback.

Preloads one pygame.mixer.Sound per (chord, direction) at startup so a
strum only ever triggers a .play() call — no disk I/O or synthesis in
the hot path, since latency is the single biggest factor in whether this
feels "real" or "laggy" (see PROJECT.md).

Sourcing real samples, in priority order:
1. sounds/shared_strum.wav, if present -- used for every chord/direction
   (same sound on every strum). Simplest way to test "does this sound
   right" with a single real clip before recording/sourcing a full set.
2. sounds/<chord>_<direction>.wav (lowercase direction), e.g.
   sounds/G_down.wav, sounds/G_up.wav, sounds/C_down.wav ...
3. Otherwise a synthesized placeholder pluck (sum of decaying sine
   partials with a per-string stagger to approximate a strum sweep), so
   the pipeline is testable end-to-end without needing real recordings.
"""

import os

import numpy as np
import pygame

SOUNDS_DIR = os.path.join(os.path.dirname(__file__), "sounds")
SHARED_SAMPLE_PATH = os.path.join(SOUNDS_DIR, "shared_strum.wav")
SAMPLE_RATE = 44100

# Approximate open-position guitar chord frequencies (Hz), low string to
# high string, standard tuning. Good enough for a placeholder pluck --
# swap in real samples for anything more authentic.
CHORD_FREQUENCIES = {
    "G":  [98.00, 123.47, 146.83, 196.00, 246.94, 392.00],
    "C":  [130.81, 164.81, 196.00, 261.63, 329.63],
    "D":  [146.83, 220.00, 293.66, 369.99],
    "Em": [82.41, 123.47, 164.81, 196.00, 246.94, 329.63],
}

STRUM_STAGGER_SEC = 0.012   # per-string onset delay, approximates a real strum sweep
PLUCK_DURATION_SEC = 0.9
PLUCK_DECAY = 5.5           # higher = faster decay


def init_mixer():
    # Small buffer trades a little audio robustness for lower output latency.
    pygame.mixer.init(frequency=SAMPLE_RATE, size=-16, channels=2, buffer=256)
    pygame.mixer.set_num_channels(16)  # allow overlapping strums without cutoff


def _synthesize_pluck(freqs, direction: str) -> np.ndarray:
    ordered = list(freqs) if direction == "DOWN" else list(reversed(freqs))
    n_samples = int(SAMPLE_RATE * (PLUCK_DURATION_SEC + STRUM_STAGGER_SEC * len(ordered)))
    mix = np.zeros(n_samples, dtype=np.float64)

    t_note = np.linspace(0, PLUCK_DURATION_SEC, int(SAMPLE_RATE * PLUCK_DURATION_SEC), endpoint=False)
    attack_samples = max(1, int(SAMPLE_RATE * 0.003))  # 3ms attack to avoid a click

    for i, freq in enumerate(ordered):
        envelope = np.exp(-PLUCK_DECAY * t_note)
        envelope[:attack_samples] *= np.linspace(0, 1, attack_samples)

        tone = np.sin(2 * np.pi * freq * t_note)
        tone += 0.3 * np.sin(2 * np.pi * 2 * freq * t_note)  # 2nd harmonic for a brighter pluck
        tone += 0.15 * np.sin(2 * np.pi * 3 * freq * t_note)

        note = tone * envelope

        start = int(SAMPLE_RATE * STRUM_STAGGER_SEC * i)
        end = start + len(note)
        mix[start:end] += note

    mix /= len(ordered)
    peak = np.max(np.abs(mix)) or 1.0
    mix = (mix / peak) * 0.9  # headroom to avoid clipping

    stereo = np.repeat((mix * 32767).astype(np.int16).reshape(-1, 1), 2, axis=1)
    return np.ascontiguousarray(stereo)


class SoundBank:
    def __init__(self, chords):
        self._sounds = {}

        if os.path.exists(SHARED_SAMPLE_PATH):
            shared = pygame.mixer.Sound(SHARED_SAMPLE_PATH)
            for chord in chords:
                for direction in ("DOWN", "UP"):
                    self._sounds[(chord, direction)] = shared
            return

        for chord in chords:
            for direction in ("DOWN", "UP"):
                self._sounds[(chord, direction)] = self._load_or_synthesize(chord, direction)

    def _load_or_synthesize(self, chord: str, direction: str) -> pygame.mixer.Sound:
        sample_path = os.path.join(SOUNDS_DIR, f"{chord}_{direction.lower()}.wav")
        if os.path.exists(sample_path):
            return pygame.mixer.Sound(sample_path)

        freqs = CHORD_FREQUENCIES[chord]
        array = _synthesize_pluck(freqs, direction)
        return pygame.sndarray.make_sound(array)

    def play(self, chord: str, direction: str):
        self._sounds[(chord, direction)].play()
