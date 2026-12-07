# record_clips.py -- records the mic for a while and cuts it into one second
# clips, same length the models use. for recording the real drone, room tone,
# anything that needs to be on the same mic as the spoof recordings.
#
#   python record_clips.py real_drone 120
#   python record_clips.py room 60
#
# args are a label (becomes the folder name) and how many seconds to record.
# clips land in data/live/<label>/, a new take never overwrites an old one.

import sys
from pathlib import Path

import librosa
import numpy as np
import sounddevice as sd
import soundfile as sf

from features import SR

OUT_ROOT = Path("data/live")


def find_mic(name):
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0 and name.lower() in d["name"].lower():
            return i, int(d["default_samplerate"])
    sys.exit(f"no mic matching {name!r}")


def main(label, seconds, mic_name):
    mic, mic_sr = find_mic(mic_name)
    out_dir = OUT_ROOT / label
    out_dir.mkdir(parents=True, exist_ok=True)
    take = len({p.name.split("_")[0] for p in out_dir.glob("*.wav")}) + 1  # take1, take2... per session

    print(f"recording {seconds}s of '{label}' in 3...")
    sd.sleep(3000)
    print("go")
    audio = sd.rec(int(seconds * mic_sr), samplerate=mic_sr, channels=1, dtype="float32", device=mic)
    sd.wait()
    audio = librosa.resample(audio[:, 0], orig_sr=mic_sr, target_sr=SR)

    n = len(audio) // SR
    for i in range(n):
        sf.write(out_dir / f"take{take}_{i:04d}.wav", audio[i * SR:(i + 1) * SR], SR)
    print(f"saved {n} clips to {out_dir}/ (take {take}), peak level {np.abs(audio).max():.3f}")


if __name__ == "__main__":
    label = sys.argv[1]
    seconds = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    mic_name = sys.argv[3] if len(sys.argv) > 3 else "MacBook Pro"
    main(label, seconds, mic_name)
