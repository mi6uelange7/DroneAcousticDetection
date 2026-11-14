# human_detect.py -- is there a person under the drone noise? search and rescue angle.
# builds its own examples by layering sounds on top of drone clips:
#   drone only            -> 0
#   drone + non-human     -> 0  (dog, rain, engine...) so it cant just learn "something got mixed in"
#   drone + human         -> 1  (speech, crying, coughing, laughing, sneezing, breathing)
# speech comes from mini librispeech, train and test use different speakers entirely
# reuses the honest split from splits.csv, test mixes only use drones AND sounds from
# the test side, so its graded on recordings it never heard either way.

import csv
import sys
from pathlib import Path

import librosa
import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn

from features import SR, spectrogram_from_array
from manifest_io import load_manifest
from train import DEVICE, DroneCNN, SEED, train_model

DATA_ROOT = "data/DroneAudioDataset/Binary_Drone_Audio"
HUMAN = {20: "crying baby", 21: "sneezing", 23: "breathing", 24: "coughing", 26: "laughing"}
# human level vs drone level in db, -20 = barely audible, +5 = clearly on top.
# test range stays fixed so every model gets graded on the same hard cases
SNR_RANGE = {"train": (-30, 5), "test": (-30, 5)}
# knobs, test side stays fixed so runs are comparable, only train side gets tuned
PER_KIND = {"train": 5000, "test": 800}  # examples per kind (drone only / +nonhuman / +human)
OTHER_CLIPS = {"train": 10000, "test": 1500}  # non-human esc50 clips to layer in
SPEECH_DIRS = {
    "train": Path("data/speech/LibriSpeech/train-clean-5"),
    "test": Path("data/speech/LibriSpeech/dev-clean-2"),
}
SPEECH_FILES = {"train": 10000, "test": 600}  # recordings to cut speech chunks from
NONHUMAN_MULT = 2  # extra "drone + non-human" examples in training, those are what it confuses for people
MODEL = "small"    # "small" = same DroneCNN as drone detection, "wide" = HumanCNN below


def esc50_class(path):
    # esc50 filenames end in class number + one digit segment index, e.g. ...-A-241.wav = class 24
    return int(path.split("-")[-1][:-4][:-1] or 0)


def load_audio(rows):
    return [librosa.load(f"{DATA_ROOT}/{r['path']}", sr=SR)[0][:SR] for r in rows]


# cut 1 second chunks out of speech recordings, skipping the quiet gaps between words
def load_speech(split_name, rng):
    files = sorted(SPEECH_DIRS[split_name].rglob("*.flac"))
    files = [files[i] for i in rng.choice(len(files), min(SPEECH_FILES[split_name], len(files)), replace=False)]
    chunks = []
    for f in files:
        y, _ = librosa.load(f, sr=SR)
        pieces = [y[i:i + SR] for i in range(0, len(y) - SR + 1, SR)]
        if not pieces:
            continue
        loud = np.array([np.sqrt(np.mean(c ** 2)) for c in pieces])
        keep = [c for c, l in zip(pieces, loud) if l >= 0.5 * loud.max()]
        for i in rng.choice(len(keep), min(2, len(keep)), replace=False):
            chunks.append(keep[i])
    return chunks


def pad(y):
    return np.pad(y, (0, max(0, SR - len(y))))[:SR]


# same thing as riding a fader in a daw. dry is the drone bed, wet is whatever gets
# layered on top, gain gets set so (wet power / dry power) lands on the target snr.
# then bounce it down, pulled back a little if the sum would clip
def mix(dry, wet, snr_db):
    dry, wet = pad(dry), pad(wet)
    p_dry = np.mean(dry ** 2) + 1e-12
    p_wet = np.mean(wet ** 2) + 1e-12
    gain = np.sqrt(p_dry / p_wet * 10 ** (snr_db / 10))
    bounce = dry + gain * wet
    peak = np.abs(bounce).max()
    return bounce / peak * 0.9 if peak > 0.9 else bounce


def build(split_name, entries, split_map, rng):
    rows = [r for r in entries if split_map[r["path"]] == split_name and r["silent"] == "0"]
    drones = load_audio([r for r in rows if r["label"] == "1"])
    esc = [r for r in rows if r["family"] == "esc50"]
    human_rows = [r for r in esc if esc50_class(r["path"]) in HUMAN]
    other_rows = [r for r in esc if esc50_class(r["path"]) not in HUMAN]
    other_rows = [other_rows[i] for i in rng.choice(len(other_rows), min(OTHER_CLIPS[split_name], len(other_rows)), replace=False)]
    humans, others = load_audio(human_rows), load_audio(other_rows)
    human_tags = [HUMAN[esc50_class(r["path"])] for r in human_rows]
    speech = load_speech(split_name, rng)
    # half the human examples are speech, half are the esc50 human sounds
    humans += speech
    human_tags += ["speech"] * len(speech)
    weights = np.array([0.5 / len(speech) if t == "speech" else 0.5 / (len(human_tags) - len(speech)) for t in human_tags])

    specs, labels, meta = [], [], []
    n = PER_KIND[split_name]
    for kind in ("drone only", "drone + non-human", "drone + human"):
        count = n * NONHUMAN_MULT if (kind == "drone + non-human" and split_name == "train") else n
        for _ in range(count):
            d = drones[rng.integers(len(drones))]
            snr = rng.uniform(*SNR_RANGE[split_name])
            if kind == "drone only":
                y, tag = pad(d), "-"
            elif kind == "drone + non-human":
                y, tag = mix(d, others[rng.integers(len(others))], snr), "non-human"
            else:
                i = rng.choice(len(humans), p=weights)
                y, tag = mix(d, humans[i], snr), human_tags[i]
            specs.append(spectrogram_from_array(y))
            labels.append(int(kind == "drone + human"))
            meta.append((kind, tag, snr))
    print(f"{split_name}: {len(specs)} examples from {len(drones)} drone clips, {len(humans)} human clips ({len(speech)} speech), {len(others)} other clips")
    return np.stack(specs).astype(np.float32), np.array(labels, dtype=np.float32), meta


# bigger than DroneCNN on purpose. hearing "drone or not" is easy, telling a person
# from a hen under rotor noise is harder, so more filters per layer, one more block,
# and dropout so the extra capacity doesnt just memorize the training clips
class HumanCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, 1))

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1)).squeeze(1)


MODELS = {"small": DroneCNN, "wide": HumanCNN}


class MixDataset(torch.utils.data.Dataset):
    def __init__(self, specs, labels, mean, std):
        self.specs = (specs - mean) / std
        self.labels = labels  # train_model reads this for the class weighting

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.specs[i][None, :, :], self.labels[i]


@torch.no_grad()
def score(model, ds):
    model.eval()
    x = torch.from_numpy(ds.specs[:, None]).to(DEVICE)
    return torch.cat([torch.sigmoid(model(b)) for b in x.split(256)]).cpu().numpy()


def report(probs, labels, meta, threshold=0.5):
    print(f"\nPR-AUC {average_precision_score(labels, probs):.4f}")
    preds = probs >= threshold
    kinds = np.array([m[0] for m in meta])
    tags = np.array([m[1] for m in meta])
    snrs = np.array([m[2] for m in meta])

    print(f"\nat the {threshold:.0%} line:")
    for k in ("drone only", "drone + non-human"):
        print(f"  {k:20s} false alarms {preds[kinds == k].mean():6.1%}")
    hum = kinds == "drone + human"
    print(f"  {'drone + human':20s} caught       {preds[hum].mean():6.1%}")

    print("\nhumans caught, by sound:")
    for t in ["speech", *HUMAN.values()]:
        m = hum & (tags == t)
        if m.any():
            print(f"  {t:12s} {preds[m].mean():6.1%}  ({m.sum()} examples)")

    print("\nhumans caught, by how buried under the drone:")
    for lo, hi in ((-30, -25), (-25, -20), (-20, -15), (-15, -10), (-10, -5), (-5, 0), (0, 5)):
        m = hum & (snrs >= lo) & (snrs < hi)
        if m.any():
            print(f"  {lo:>3} to {hi:>3} db  {preds[m].mean():6.1%}")

    # same idea as the drone threshold sweep, trade humans caught vs false alarms
    print(f"\n{'line':>5}  {'humans caught':>13}  {'non-human false alarms':>22}  {'drone-only false alarms':>23}")
    for th in (0.5, 0.6, 0.7, 0.8, 0.9):
        p = probs >= th
        print(f"{th:5.0%}  {p[hum].mean():13.0%}  {p[kinds == 'drone + non-human'].mean():22.0%}  {p[kinds == 'drone only'].mean():23.0%}")


def main(manifest_path, splits_path, epochs, out_path):
    entries = load_manifest(manifest_path)
    with open(splits_path, newline="") as f:
        split_map = {r["path"]: r["split"] for r in csv.DictReader(f)}

    # separate random streams, so changing train knobs never changes the test set
    train_specs, train_labels, _ = build("train", entries, split_map, np.random.default_rng(SEED))
    test_specs, test_labels, test_meta = build("test", entries, split_map, np.random.default_rng(SEED + 1))

    mean, std = float(train_specs.mean()), float(train_specs.std())  # train side only, no peeking
    train_ds = MixDataset(train_specs, train_labels, mean, std)
    test_ds = MixDataset(test_specs, test_labels, mean, std)

    print(f"\ntraining human detector on {DEVICE}, {len(train_ds)} examples, {epochs} epochs...")
    model = train_model(train_ds, epochs, model_cls=MODELS[MODEL])
    report(score(model, test_ds), test_labels, test_meta)

    torch.save({"model_state": model.state_dict(), "mean": mean, "std": std, "arch": MODEL}, out_path)
    print(f"\nsaved {out_path}")


if __name__ == "__main__":
    manifest_path = sys.argv[1] if len(sys.argv) > 1 else "manifest.csv"
    splits_path = sys.argv[2] if len(sys.argv) > 2 else "splits.csv"
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 30
    out_path = sys.argv[4] if len(sys.argv) > 4 else "human_model.pt"
    main(manifest_path, splits_path, epochs, out_path)
