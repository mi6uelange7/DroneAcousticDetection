# replay_record.py -- the spoofing attack, recorded. plays drone clips out of a
# speaker and records them back on the mic, so theres a "replayed" copy of the
# exact same clip to compare against the original. this is what someone faking
# a drone with a speaker would sound like to the detector.
#
#   python replay_record.py JBL "MacBook Pro" 300
#   python replay_record.py JBL "MacBook Pro" 300 data/live/real_drone
#
# args are part of the speaker name, part of the mic name, how many clips, and
# optionally a folder of clips to replay instead of the dataset. pointing it at
# your own real drone recordings is the fairest spoof test, same drone sound,
# same mic, the only difference is whether it came out of a speaker.
# put the speaker a foot or two from the mic, keep the room quiet, let it run.
# copies land in data/replayed/ under the same filename as the original.

import sys
from pathlib import Path

import librosa
import numpy as np
import sounddevice as sd
import soundfile as sf

from features import SR
from manifest_io import load_manifest

DATA_ROOT = Path("data/DroneAudioDataset/Binary_Drone_Audio")
OUT_ROOT = Path("data/replayed")
TAIL = 0.6  # extra seconds recorded after the clip ends, bluetooth speakers lag a bit


def find_device(name, kind):
    for i, d in enumerate(sd.query_devices()):
        if d[f"max_{kind}_channels"] > 0 and name.lower() in d["name"].lower():
            return i, int(d["default_samplerate"])
    sys.exit(f"no {kind} device matching {name!r}, is it connected?")


# play the dry clip out the speaker, record whatever the mic hears while it plays
def play_and_record(dry, speaker, speaker_sr, mic, mic_sr):
    chunks = []
    with sd.InputStream(device=mic, samplerate=mic_sr, channels=1, callback=lambda indata, *_: chunks.append(indata.copy())):
        sd.play(librosa.resample(dry, orig_sr=SR, target_sr=speaker_sr), speaker_sr, device=speaker, blocking=True)
        sd.sleep(int(TAIL * 1000))
    take = np.concatenate(chunks)[:, 0]
    return librosa.resample(take, orig_sr=mic_sr, target_sr=SR)


# the take is longer than the clip and starts late cause of speaker lag,
# so keep whichever one second stretch has the most sound in it
def loudest_second(take):
    if len(take) <= SR:
        return take
    energy = np.concatenate([[0.0], np.cumsum(take ** 2)])  # leading 0 so window k starts exactly at sample k
    window = energy[SR:] - energy[:-SR]
    start = int(np.argmax(window))
    return take[start:start + SR]


def main(speaker_name, mic_name, count, source):
    speaker, speaker_sr = find_device(speaker_name, "output")
    mic, mic_sr = find_device(mic_name, "input")

    if source:
        # your own recordings, saved under data/replayed/<folder name>/
        src = Path(source)
        files = sorted(src.glob("*.wav"))
        picks = [(f, OUT_ROOT / src.name / f.name) for f in files[::max(1, len(files) // count)][:count]]
    else:
        # spread the picks across the whole manifest so every drone recording gets
        # replayed a few times, not just the first couple recordings over and over
        drones = [r for r in load_manifest("manifest.csv") if r["label"] == "1" and r["silent"] == "0"]
        picks = [(DATA_ROOT / r["path"], OUT_ROOT / r["path"]) for r in drones[::max(1, len(drones) // count)][:count]]
    print(f"replaying {len(picks)} clips, about {len(picks) * 2 // 60 + 1} min, ctrl-c to stop early")

    for i, (src_path, out_path) in enumerate(picks):
        if out_path.exists():
            continue  # already recorded, so a stopped run can pick up where it left off
        dry, _ = librosa.load(src_path, sr=SR)
        wet = loudest_second(play_and_record(dry, speaker, speaker_sr, mic, mic_sr))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(out_path, wet, SR)
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(picks)}  last take peak {np.abs(wet).max():.3f}")

    print(f"done, replayed copies in {OUT_ROOT}/")


if __name__ == "__main__":
    speaker_name = sys.argv[1] if len(sys.argv) > 1 else "JBL"
    mic_name = sys.argv[2] if len(sys.argv) > 2 else "MacBook Pro"
    count = int(sys.argv[3]) if len(sys.argv) > 3 else 300
    source = sys.argv[4] if len(sys.argv) > 4 else None
    main(speaker_name, mic_name, count, source)
