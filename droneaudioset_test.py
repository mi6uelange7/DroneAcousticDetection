# droneaudioset_test.py -- real world test for the human detector. DroneAudioSet (neurips 2025)
# has real drones flying while a speaker plays labeled sounds nearby, different team,
# rooms, drones and mics than anything the model trained on. nothing here is trained on,
# its only ever scored.
#
# each recording plays one source file, the annotations say what plays when:
#   male / female / crying / humansounds -> human (1)
#   nonhumansounds                       -> no human (0)
#   "silence" recordings                 -> drone only (0)

import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from sklearn.metrics import average_precision_score

from features import SR, spectrogram_from_array
from human_detect import MODELS
from train import DEVICE

HUMAN_LABELS = {"male", "female", "crying", "humansounds"}
MARGIN = 1.0  # seconds trimmed off each side of a labeled segment, the annotations arent sample exact


def load_annotations(folder):
    ann = {}
    for f in sorted(Path(folder).glob("File*.txt")):
        ann[f.stem] = [(float(a), float(b), lab) for a, b, lab in (l.split("\t") for l in f.read_text().split("\n") if l.strip())]
    return ann


def load_model(path):
    ck = torch.load(path, weights_only=False)
    model = MODELS[ck.get("arch", "small")]().to(DEVICE)
    model.load_state_dict(ck["model_state"])
    model.eval()
    return model, ck["mean"], ck["std"]


@torch.no_grad()
def score(model, mean, std, windows):
    x = np.stack([(spectrogram_from_array(w) - mean) / std for w in windows]).astype(np.float32)
    x = torch.from_numpy(x[:, None]).to(DEVICE)
    return torch.cat([torch.sigmoid(model(b)) for b in x.split(256)]).cpu().numpy()


# pull the conditions out of the folder path, e.g. speaker-loudness-60db, speaker-dist-9m
def conditions(path):
    get = lambda pat: (re.search(pat, path) or [None, "?"])[1]
    return {
        "loudness": get(r"speaker-loudness-([^/]+)"),
        "speaker dist": get(r"speaker-dist-([^/]+)"),
        "drone": get(r"/(drone\d+)/"),
        "mic": get(r"/mic\d+_([^-]+)"),
        "throttle": get(r"throttle-([^/]+)"),
        "room": get(r"/(room\d+)/"),
    }


def windows_for(row, ann):
    audio = np.asarray(row["audio"]["array"], dtype=np.float32)[:, 0]  # first channel only
    if row["audio"]["sampling_rate"] != SR:
        raise ValueError("expected 16khz")
    name = Path(row["file_path"]).stem.split("-")[-1]  # File1..File6 or silence
    out = []
    if name == "silence":
        segs = [(0.0, len(audio) / SR, "drone only")]
    elif name in ann:
        segs = ann[name]
    else:
        return out
    for start, end, lab in segs:
        t = start + MARGIN
        while t + 1 <= end - MARGIN and int((t + 1) * SR) <= len(audio):
            out.append((audio[int(t * SR):int(t * SR) + SR], lab))
            t += 1
    return out


def main(folder, model_path, threshold):
    ann = load_annotations(folder)
    model, mean, std = load_model(model_path)
    probs, labs, conds = [], [], []
    for shard in sorted(Path(folder).glob("*.parquet")):
        for row in pq.read_table(shard).to_pylist():
            if row["data_type"] != "drone-with-source":
                continue
            w = windows_for(row, ann)
            if not w:
                continue
            probs.extend(score(model, mean, std, [a for a, _ in w]))
            labs.extend(l for _, l in w)
            conds.extend([conditions(row["file_path"])] * len(w))
        print(f"  scored {shard.name}, {len(probs)} windows so far", flush=True)

    probs, labs = np.array(probs), np.array(labs)
    y = np.array([l in HUMAN_LABELS for l in labs])
    pred = probs >= threshold
    print(f"\n{len(probs)} one-second windows, {y.sum()} with a human, PR-AUC {average_precision_score(y, probs):.4f}")
    print(f"\nat the {threshold:.0%} line:")
    for lab in ("male", "female", "crying", "humansounds"):
        m = labs == lab
        if m.any():
            print(f"  {lab:16s} caught       {pred[m].mean():6.1%}  ({m.sum()} windows)")
    for lab in ("nonhumansounds", "drone only"):
        m = labs == lab
        if m.any():
            print(f"  {lab:16s} false alarm  {pred[m].mean():6.1%}  ({m.sum()} windows)")

    for key in ("loudness", "speaker dist", "throttle", "drone", "mic"):
        groups = defaultdict(list)
        for c, p, h in zip(conds, pred, y):
            if h:
                groups[c[key]].append(p)
        print(f"\nhumans caught by {key}: " + ", ".join(f"{k} {np.mean(v):.0%} ({len(v)})" for k, v in sorted(groups.items())))

    # the slide: humans caught for every loudness x speaker distance combo
    dists = sorted({c["speaker dist"] for c in conds}, key=lambda d: float(d.rstrip("m")))
    print(f"\nhumans caught, loudness x speaker distance:\n{'':8s}" + "".join(f"{d:>7s}" for d in dists))
    for loud in sorted({c["loudness"] for c in conds}):
        cells = []
        for d in dists:
            m = np.array([c["loudness"] == loud and c["speaker dist"] == d for c in conds]) & y
            cells.append(f"{pred[m].mean():6.0%} " if m.any() else "     - ")
        print(f"{loud:8s}" + "".join(cells))

    is_neg = ~y
    print(f"\n{'line':>5}  {'humans caught':>13}  {'false alarms':>12}")
    for th in (0.05, 0.1, 0.2, 0.3, 0.5):
        q = probs >= th
        print(f"{th:5.0%}  {q[y].mean():13.0%}  {q[is_neg].mean():12.0%}")


if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else "data/droneaudioset"
    model_path = sys.argv[2] if len(sys.argv) > 2 else "human_model.pt"
    threshold = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
    main(folder, model_path, threshold)
