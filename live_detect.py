# live_detect.py -- drone/no-drone on a live mic feed. keeps a rolling one
# second window (same length the model was trained on) and re-checks it every
# HOP seconds, so a drone that starts mid-second still fully fills a window at
# some point. non-overlapping chunks used to cut sounds in half, and a half
# filled window scores like a coin flip. the call is made on the average of the
# last SMOOTH scores, so one weird second cant flip it on its own.

import sys
from collections import deque

import librosa
import numpy as np
import sounddevice as sd
import torch

from features import SR, spectrogram_from_array
from train import DroneCNN

HOP = 0.25    # seconds between checks, 4 looks per second
SMOOTH = 4    # average this many checks before calling it, 4 x 0.25 = the last second
RED, DIM, RESET = "\033[1;31m", "\033[2m", "\033[0m"   # so a drone jumps out from across the room


def load_checkpoint(path):
    ckpt = torch.load(path, weights_only=False)
    model = DroneCNN()
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt["mean"], ckpt["std"], ckpt["calib_coef"], ckpt["calib_intercept"]


# same correction recalibrate.py fits with sklearn, written out by hand so
# this file doesnt need sklearn installed just to run a live demo
def calibrate(raw_prob, coef, intercept):
    logit = coef * raw_prob + intercept
    return 1 / (1 + np.exp(-logit))


@torch.no_grad()
def predict(model, chunk, mean, std):
    spec = spectrogram_from_array(chunk)
    spec = (spec.astype(np.float32) - mean) / std
    spec = torch.from_numpy(spec).unsqueeze(0).unsqueeze(0)  # batch dim, channel dim
    return torch.sigmoid(model(spec)).item()


# usb device indices arent stable between runs, portaudio can re-number them
# depending on whats plugged in that moment. name matching doesnt have that
# problem, "snowball" always means the snowball
# the rolling window part, kept separate from the mic so it can be tested
# with fake audio. push one hop of 16khz audio in, get (raw, smoothed) back,
# or None until the window has a full second in it
class Listener:
    def __init__(self, model, mean, std, coef, intercept):
        self.model, self.mean, self.std = model, mean, std
        self.coef, self.intercept = coef, intercept
        self.window = np.zeros(0, dtype=np.float32)
        self.recent = deque(maxlen=SMOOTH)

    def push(self, hop_audio):
        self.window = np.concatenate([self.window, hop_audio])[-SR:]  # keep only the newest second
        if len(self.window) < SR:
            return None
        prob = calibrate(predict(self.model, self.window, self.mean, self.std), self.coef, self.intercept)
        self.recent.append(prob)
        return prob, float(np.mean(self.recent))


def find_device(name_substring):
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0 and name_substring.lower() in d["name"].lower():
            return i
    sys.exit(f"no input device matching {name_substring!r}, run sd.query_devices() to see whats available")


def main(checkpoint_path, threshold, device):
    listener = Listener(*load_checkpoint(checkpoint_path))
    device_info = sd.query_devices(device)
    # capture at whatever rate the device actually natively runs, not a
    # hardcoded guess. a usb mic over raw alsa is often 44100, the same mic
    # routed through the system audio layer is often 48000, found that out
    # the hard way testing this on a few different devices
    capture_sr = int(device_info["default_samplerate"])
    hop_samples = int(capture_sr * HOP)
    print(f"listening on {device_info['name']} at {capture_sr}hz, checking every {HOP}s, ctrl-c to stop")

    try:
        with sd.InputStream(device=device, samplerate=capture_sr, channels=1, dtype="float32", blocksize=hop_samples) as stream:
            while True:
                # a transient audio-subsystem hiccup shouldnt kill a live demo
                # over one bad hop, log it and keep going instead
                try:
                    block, _ = stream.read(hop_samples)
                except sd.PortAudioError as e:
                    print(f"  (mic hiccup, skipping: {e})")
                    continue

                hop_audio = librosa.resample(block[:, 0], orig_sr=capture_sr, target_sr=SR)
                result = listener.push(hop_audio)
                if result is None:
                    continue
                _, smooth = result
                heard = smooth >= threshold
                meter = "#" * round(smooth * 40)
                line = f"  {'DRONE' if heard else 'no drone':10s} {smooth:6.1%}  [{meter:40s}]"
                print(f"{RED if heard else DIM}{line}{RESET}")
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    checkpoint_path = sys.argv[1] if len(sys.argv) > 1 else "model.pt"
    threshold = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
    # a bare number still works as a raw index, anything else is a name to
    # search for, e.g. "snowball"
    device_arg = sys.argv[3] if len(sys.argv) > 3 else None
    if device_arg is None:
        device = sd.default.device[0]
    elif device_arg.isdigit():
        device = int(device_arg)
    else:
        device = find_device(device_arg)
    main(checkpoint_path, threshold, device)
