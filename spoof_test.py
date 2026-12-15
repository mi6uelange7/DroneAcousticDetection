# spoof_test.py -- the cybersecurity part. can a speaker playing drone audio
# fool the detector, and can a second model tell a real drone from a replay?
#
#   python spoof_test.py
#
# needs, all on the same laptop mic (spoof_session.sh records all three):
#   data/live/real_drone/        the real drone, from record_clips.py
#   data/live/room/              room tone with no drone, from record_clips.py
#   data/replayed/real_drone/    those same real drone clips played back through
#                                a speaker, from replay_record.py
#
# real and replayed clips share filenames, so a clip and its replay always land
# on the same side of the train/test split. whole 10s blocks go to one side so
# neighboring seconds dont leak either. same no-leak rule as everything else.
#
# steps, all graded on the held-out blocks:
#   1. bass rule      can one number (share of energy in the deep bass) catch replays
#   2. spoof check    CNN trained on real vs replayed, line picked on train data only
#   3. the attack     drone detector tuned to this drone, then fed the speaker
#   4. both together  alarm only if the detector says drone AND the spoof check says real

from pathlib import Path

import librosa
import matplotlib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from features import HOP_LENGTH, N_FFT, SR, fixed_length, spectrogram_from_array
from human_detect import MixDataset
from predict import MODEL_PATH, load_model
from train import DEVICE, DroneCNN, train_model

LIVE = Path("data/live")
REPLAYED = Path("data/replayed")
BLOCK = 10        # seconds per block, whole blocks go to train or test so neighbors dont leak
TEST_FRAC = 0.3
ALARM = 0.8       # detector line, same one live_detect.py runs at
SPOOF_EPOCHS = 25
TUNE_EPOCHS = 10
TUNE_LR = 1e-4    # small nudges so the detector adjusts to this drone instead of forgetting the rest


def load_dir(folder):
    files = sorted(Path(folder).glob("*.wav"))
    return files, [librosa.load(f, sr=SR)[0][:SR] for f in files]


# (name, real clip, replayed clip) for every clip recorded both ways, plus which ones are held out
def pairs_and_split():
    real_files, real = load_dir(LIVE / "real_drone")
    fake_files, fake = load_dir(REPLAYED / "real_drone")
    fake_by_name = dict(zip([f.name for f in fake_files], fake))
    pairs = [(f.name, r, fake_by_name[f.name]) for f, r in zip(real_files, real) if f.name in fake_by_name]
    block = lambda n: (n.split("_")[0], int(n.split("_")[1][:4]) // BLOCK)  # take1_0042 -> (take1, 4)
    blocks = sorted({block(n) for n, _, _ in pairs})
    rng = np.random.default_rng(42)
    test_blocks = {tuple(b) for b in rng.permutation(np.array(blocks, dtype=object))[: int(len(blocks) * TEST_FRAC)]}
    is_test = np.array([block(n) in test_blocks for n, _, _ in pairs])
    return pairs, is_test


# share of energy below the cutoff, in db. plain power, not peak normalized,
# since the whole idea is that a small speaker cant push the deepest bass
def bass_share(clip, cutoff):
    power = np.abs(librosa.stft(fixed_length(clip), n_fft=N_FFT, hop_length=HOP_LENGTH)) ** 2
    freqs = librosa.fft_frequencies(sr=SR, n_fft=N_FFT)
    return 10 * np.log10(power[freqs < cutoff].sum() / (power.sum() + 1e-12) + 1e-12)


def bass_rule(pairs, is_test, cutoff=80):
    real = np.array([bass_share(r, cutoff) for _, r, _ in pairs])
    fake = np.array([bass_share(f, cutoff) for _, _, f in pairs])
    x = np.concatenate([real, fake])[:, None]
    y = np.r_[np.zeros(len(real)), np.ones(len(fake))]
    test = np.r_[is_test, is_test]
    p = LogisticRegression().fit(x[~test], y[~test]).predict_proba(x[test])[:, 1]
    print(f"\n1. BASS RULE (energy below {cutoff} Hz)")
    print(f"  real avg {real.mean():.1f} dB, speaker avg {fake.mean():.1f} dB")
    print(f"  test AUC {roc_auc_score(y[test], p):.3f}, replays caught {np.mean(p[y[test] == 1] >= 0.5):.0%}, "
          f"real flagged {np.mean(p[y[test] == 0] >= 0.5):.0%}")


@torch.no_grad()
def scores(model, specs):
    return torch.sigmoid(model(torch.from_numpy(specs[:, None]).to(DEVICE))).cpu().numpy()


# real (0) vs replayed (1). the line comes from training data only, picked to
# balance catching replays against flagging real drones
# extra_real / extra_fake: more real drone and speaker clips that only ever go in
# training (spoof_demo.py uses them for new recordings). left empty here so the
# poster numbers dont move
def train_spoof_check(pairs, is_test, extra_real=(), extra_fake=()):
    clips = [c for _, r, f in pairs for c in (r, f)] + list(extra_real) + list(extra_fake)
    specs = np.stack([spectrogram_from_array(c) for c in clips]).astype(np.float32)
    labels = np.array([lab for _ in pairs for lab in (0.0, 1.0)] + [0.0] * len(extra_real) + [1.0] * len(extra_fake), dtype=np.float32)
    held = np.r_[np.repeat(is_test, 2), np.zeros(len(extra_real) + len(extra_fake), dtype=bool)]
    mean, std = float(specs[~held].mean()), float(specs[~held].std())
    train_ds = MixDataset(specs[~held], labels[~held], mean, std)
    model = train_model(train_ds, SPOOF_EPOCHS, model_cls=DroneCNN)
    model.eval()
    p = scores(model, train_ds.specs)
    lines = np.linspace(0.05, 0.95, 91)
    line = max(lines, key=lambda t: (np.mean(p[train_ds.labels == 1] >= t) + np.mean(p[train_ds.labels == 0] < t)) / 2)
    return model, mean, std, float(line)


# the saved detector never heard this drone, so tune it on the train blocks
# plus room tone first. otherwise the attack test is against a strawman.
# extra_pos / extra_neg: more drone and not-drone clips (spoof_demo.py adds new drone
# recordings and the main dataset's not-drone clips, so it doesnt learn "anything louder
# than my room = drone"). empty here so the poster numbers dont move
def tune_detector(pairs, is_test, room, extra_pos=(), extra_neg=()):
    model, mean, std, _, _ = load_model(MODEL_PATH)
    room_train = np.arange(len(room)) < int(len(room) * (1 - TEST_FRAC))
    clips = ([r for (_, r, _), t in zip(pairs, is_test) if not t] + list(extra_pos)
             + [c for c, t in zip(room, room_train) if t] + list(extra_neg))
    labels = [1.0] * (int((~is_test).sum()) + len(extra_pos)) + [0.0] * (int(room_train.sum()) + len(extra_neg))
    specs = np.stack([spectrogram_from_array(c) for c in clips]).astype(np.float32)
    ds = MixDataset(specs, np.array(labels, dtype=np.float32), mean, std)
    opt = torch.optim.Adam(model.parameters(), lr=TUNE_LR)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    torch.manual_seed(42)
    model.train()
    for _ in range(TUNE_EPOCHS):
        for x, y in torch.utils.data.DataLoader(ds, batch_size=32, shuffle=True):
            opt.zero_grad()
            loss_fn(model(x.to(DEVICE)), y.to(DEVICE)).backward()
            opt.step()
    model.eval()
    return model, float(mean), float(std), ~room_train


def spec_batch(clips, mean, std):
    return np.stack([(spectrogram_from_array(c) - mean) / std for c in clips]).astype(np.float32)


# poster figure: average loudness per pitch band, real vs replayed vs room
def spectrum_figure(groups, out):
    plt.rcParams.update({"font.family": "Arial", "font.size": 13})
    colors = {"real drone": "#9D2235", "replayed through speaker": "#043446", "room, no drone": "#9A9A9A"}
    plt.figure(figsize=(8, 4.5))
    for name, clips in groups.items():
        if clips:
            mel = np.mean([spectrogram_from_array(c).mean(axis=1) for c in clips], axis=0)
            plt.plot(mel, label=f"{name} ({len(clips)} clips)", color=colors[name], linewidth=2.5)
    plt.xlabel("pitch band (low to high, 64 mel bands)")
    plt.ylabel("average level (dB, vs. clip peak)")
    plt.title("What a speaker does to a drone's sound", weight="bold")
    plt.legend(frameon=False)
    plt.gca().spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(out, dpi=200, facecolor="white")
    print(f"\nsaved figure {out}")


def main():
    pairs, is_test = pairs_and_split()
    _, room = load_dir(LIVE / "room")
    print(f"{len(pairs)} real/replay pairs, {(~is_test).sum()} train / {is_test.sum()} test (split by {BLOCK}s blocks)")

    bass_rule(pairs, is_test)

    spoof, s_mean, s_std, line = train_spoof_check(pairs, is_test)
    real_test = [r for (_, r, _), t in zip(pairs, is_test) if t]
    fake_test = [f for (_, _, f), t in zip(pairs, is_test) if t]
    s_real, s_fake = scores(spoof, spec_batch(real_test, s_mean, s_std)), scores(spoof, spec_batch(fake_test, s_mean, s_std))
    y = np.r_[np.zeros(len(s_real)), np.ones(len(s_fake))]
    print("\n2. SPOOF CHECK (CNN, real vs speaker)")
    print(f"  test AUC {roc_auc_score(y, np.r_[s_real, s_fake]):.3f}, line {line:.2f} from train data")
    print(f"  replays caught {np.mean(s_fake >= line):.0%}, real flagged as fake {np.mean(s_real >= line):.0%}")

    det, d_mean, d_std, room_test = tune_detector(pairs, is_test, room)
    room_held = [c for c, t in zip(room, room_test) if t]
    d_real, d_fake = scores(det, spec_batch(real_test, d_mean, d_std)), scores(det, spec_batch(fake_test, d_mean, d_std))
    d_room = scores(det, spec_batch(room_held, d_mean, d_std))
    print(f"\n3. THE ATTACK (detector tuned to this drone, {ALARM:.0%} line)")
    print(f"  real drone caught {np.mean(d_real >= ALARM):.0%}, speaker fools it {np.mean(d_fake >= ALARM):.0%}, "
          f"room false alarms {np.mean(d_room >= ALARM):.0%}")

    print("\n4. BOTH TOGETHER (alarm = detector says drone AND spoof check says real)")
    print(f"  real drone alarms {np.mean((d_real >= ALARM) & (s_real < line)):.0%}, "
          f"spoofs getting through {np.mean((d_fake >= ALARM) & (s_fake < line)):.0%} "
          f"(detector alone let {np.mean(d_fake >= ALARM):.0%} through)")

    groups = {"real drone": [r for _, r, _ in pairs], "replayed through speaker": [f for _, _, f in pairs], "room, no drone": room}
    spectrum_figure(groups, "docs/spoof_spectrum.png")


if __name__ == "__main__":
    main()
