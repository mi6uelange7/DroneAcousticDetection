# predict.py -- give it audio clips, it says drone or no drone with a score.
# reads the checkpoint save_model.py writes (model.pt) and makes the call the
# same way live_detect.py does, recalibrated score against the 0.8 line, so a
# clip gets the same answer here as it would live. add --play to hear each
# clip first, good for demos
#
#   python predict.py clip1.wav clip2.wav
#   python predict.py --play clip1.wav clip2.wav

import subprocess
import sys

import numpy as np
import torch

from features import spectrogram
from train import DEVICE, DroneCNN

MODEL_PATH = "model.pt"
THRESHOLD = 0.8  # same line live_detect.py runs at, cuts engine type false alarms


def load_model(path):
    saved = torch.load(path, map_location=DEVICE, weights_only=False)
    model = DroneCNN().to(DEVICE)
    model.load_state_dict(saved["model_state"])
    model.eval()
    return model, saved["mean"], saved["std"], saved["calib_coef"], saved["calib_intercept"]


@torch.no_grad()
def score(model, mean, std, coef, intercept, wav_path):
    # same steps as training: spectrogram, scale with the training mean/std, add the channel dim
    spec = (spectrogram(wav_path).astype(np.float32) - mean) / std
    x = torch.from_numpy(spec)[None, None].to(DEVICE)
    raw = torch.sigmoid(model(x)).item()
    return 1 / (1 + np.exp(-(coef * raw + intercept)))  # same correction recalibrate.py fits


def main(paths, play):
    model, mean, std, coef, intercept = load_model(MODEL_PATH)
    for path in paths:
        if play:
            subprocess.run(["afplay", path])  # macos only, plays the clip out loud
        prob = score(model, mean, std, coef, intercept, path)
        verdict = "DRONE" if prob >= THRESHOLD else "no drone"
        meter = "#" * round(prob * 30)
        print(f"{path.split('/')[-1]:28s} {prob:6.1%}  [{meter:30s}]  {verdict}")


if __name__ == "__main__":
    args = sys.argv[1:]
    play = "--play" in args
    main([a for a in args if a != "--play"], play)
