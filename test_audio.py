import time
from audio import init_mixer, SoundBank, CHORD_FREQUENCIES

init_mixer()
bank = SoundBank(list(CHORD_FREQUENCIES.keys()))

for chord in ["G", "C", "D", "Em"]:
    print(f"Playing {chord} DOWN...")
    bank.play(chord, "DOWN")
    time.sleep(1.2)

print("Done.")
