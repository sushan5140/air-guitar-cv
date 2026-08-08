Drop real recorded/sampled wav files here to override the synthesized
placeholder plucks.

**Quickest option:** `shared_strum.wav` — one clip used for every chord
and direction (same sound on every strum).

**Per-chord option:** name files `<chord>_<direction>.wav` (lowercase direction):

```
G_down.wav   G_up.wav
C_down.wav   C_up.wav
D_down.wav   D_up.wav
Em_down.wav  Em_up.wav
```

Any chord/direction without a matching file here falls back to the
synthesized pluck in audio.py automatically.
