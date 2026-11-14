# droneaudioset_adapt.py -- can real recordings close the gap the synthetic mixes left?
# holds out one whole recording setup (default: room2) and trains on the rest, so the
# test is a room it never heard. same idea as the group split, split by recording
# setup not by random window. room2 has both speaker loudness levels, drone2 only has 60db.
# compares three models on the exact same held out windows:
#   no adaptation -> human_model.pt as is
#   fine-tuned    -> human_model.pt trained a bit more on real drone1 recordings
#   from scratch  -> fresh model trained only on real drone1 recordings

import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn
from sklearn.metrics import average_precision_score

from droneaudioset_test import HUMAN_LABELS, conditions, load_annotations, load_model, windows_for
from features import spectrogram_from_array
from human_detect import MixDataset
from train import DEVICE, DroneCNN, SEED, train_model

TEST_KEY, TEST_VALUE = "room", "room2"
FINETUNE_EPOCHS = 10
FINETUNE_LR = 1e-4  # smaller nudges than normal training, so it adjusts instead of forgetting


def collect(folder):
    ann = load_annotations(folder)
    specs, labels, conds = [], [], []
    for shard in sorted(Path(folder).glob("*.parquet")):
        for row in pq.read_table(shard).to_pylist():
            for w, lab in windows_for(row, ann):
                specs.append(spectrogram_from_array(w))
                labels.append(lab)
                conds.append(conditions(row["file_path"]))
    return np.stack(specs).astype(np.float32), np.array(labels), conds


@torch.no_grad()
def score(model, ds):
    model.eval()
    x = torch.from_numpy(ds.specs[:, None]).to(DEVICE)
    return torch.cat([torch.sigmoid(model(b)) for b in x.split(256)]).cpu().numpy()


def finetune(model, ds, epochs):
    torch.manual_seed(SEED)
    opt = torch.optim.Adam(model.parameters(), lr=FINETUNE_LR)
    pos_weight = torch.tensor((ds.labels == 0).sum() / (ds.labels == 1).sum(), dtype=torch.float32, device=DEVICE)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    loader = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=True)
    model.train()
    for _ in range(epochs):
        for x, y in loader:
            opt.zero_grad()
            loss_fn(model(x.to(DEVICE)), y.to(DEVICE)).backward()
            opt.step()
    return model


def report(name, probs, y, labs, conds):
    pred = probs >= 0.5
    print(f"\n=================== {name} ===================")
    print(f"PR-AUC {average_precision_score(y, probs):.4f}  (chance {y.mean():.4f})")
    print(f"at 50%: humans caught {pred[y].mean():.1%}, false alarms {pred[~y].mean():.1%}")
    for lab in ("male", "female", "crying", "humansounds"):
        m = labs == lab
        print(f"  {lab:12s} {pred[m].mean():6.1%}")
    dists = sorted({c["speaker dist"] for c in conds}, key=lambda d: float(d.rstrip("m")))
    print(f"humans caught, loudness x distance:\n{'':8s}" + "".join(f"{d:>7s}" for d in dists))
    for loud in sorted({c["loudness"] for c in conds}):
        cells = []
        for d in dists:
            m = np.array([c["loudness"] == loud and c["speaker dist"] == d for c in conds]) & y
            cells.append(f"{pred[m].mean():6.0%} " if m.any() else "     - ")
        print(f"{loud:8s}" + "".join(cells))


def main(folder, base_model_path):
    specs, labs, conds = collect(folder)
    y = np.isin(labs, list(HUMAN_LABELS))
    test = np.array([c[TEST_KEY] == TEST_VALUE for c in conds])
    test_conds = [c for c, t in zip(conds, test) if t]
    print(f"{len(y)} windows. train: {(~test).sum()} (not {TEST_VALUE}), test: {test.sum()} ({TEST_VALUE}, never trained on)")

    base, mean, std = load_model(base_model_path)
    yt, labs_t = y[test], labs[test]
    test_ds = MixDataset(specs[test], yt.astype(np.float32), mean, std)
    train_ds = MixDataset(specs[~test], y[~test].astype(np.float32), mean, std)

    report("no adaptation", score(base, test_ds), yt, labs_t, test_conds)

    tuned = finetune(base, train_ds, FINETUNE_EPOCHS)
    report(f"fine-tuned on real recordings (not {TEST_VALUE})", score(tuned, test_ds), yt, labs_t, test_conds)
    torch.save({"model_state": tuned.state_dict(), "mean": mean, "std": std, "arch": "small"}, "human_model_finetuned.pt")

    # from scratch gets its own scaling, measured on its own training windows only
    s_mean, s_std = float(specs[~test].mean()), float(specs[~test].std())
    scratch_train = MixDataset(specs[~test], y[~test].astype(np.float32), s_mean, s_std)
    scratch_test = MixDataset(specs[test], yt.astype(np.float32), s_mean, s_std)
    scratch = train_model(scratch_train, 15, model_cls=DroneCNN)
    report(f"from scratch on real recordings (not {TEST_VALUE})", score(scratch, scratch_test), yt, labs_t, test_conds)


if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else "data/droneaudioset"
    base_model_path = sys.argv[2] if len(sys.argv) > 2 else "human_model.pt"
    main(folder, base_model_path)
