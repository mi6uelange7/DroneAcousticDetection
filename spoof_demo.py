# spoof_demo.py -- demo of the spoof defense. plays a real drone clip, then the
# same clip replayed through the speaker, and shows what each model says about it.
# these are recorded clips from the spoof session, not the live mic.
#
#   python spoof_demo.py train     train both models once and save them (about a minute)
#   python spoof_demo.py           play held-out pairs that show the full attack, ctrl-c to stop
#   python spoof_demo.py random    same but random held-out pairs, misses and all
#
# same split and models as spoof_test.py, so the totals it prints match the poster.
# only ever plays clips from the held-out blocks, never ones it trained on. default
# mode picks pairs where the real drone alarms and its replay fools the detector but
# gets blocked, and says so on screen.

import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from predict import MODEL_PATH, load_model
from spoof_test import (ALARM, LIVE, REPLAYED, load_dir, pairs_and_split, spec_batch,
                        train_spoof_check, tune_detector)
from train import DEVICE, DroneCNN

SAVED = Path("spoof_demo.pt")
COLOR = {"ALARM": "\033[1;31m", "SPOOF BLOCKED": "\033[1;32m", "no drone": "\033[2m"}
RESET = "\033[0m"


def train():
    pairs, is_test = pairs_and_split()
    _, room = load_dir(LIVE / "room")
    spoof, s_mean, s_std, line = train_spoof_check(pairs, is_test)
    det, d_mean, d_std, _ = tune_detector(pairs, is_test, room)
    torch.save({
        "spoof": spoof.state_dict(), "s_mean": s_mean, "s_std": s_std, "line": line,
        "det": det.state_dict(), "d_mean": d_mean, "d_std": d_std,
        "held_out": [n for (n, _, _), t in zip(pairs, is_test) if t],
    }, SAVED)
    print(f"saved {SAVED}  (spoof line {line:.2f})")


@torch.no_grad()
def score(model, clip, mean, std):
    return float(torch.sigmoid(model(torch.from_numpy(spec_batch([clip], mean, std)[:, None]).to(DEVICE))).cpu())


def verdict(det, spoof, ck, clip):
    d = score(det, clip, ck["d_mean"], ck["d_std"])
    s = score(spoof, clip, ck["s_mean"], ck["s_std"])
    heard, fake = d >= ALARM, s >= ck["line"]
    call = "ALARM" if heard and not fake else "SPOOF BLOCKED" if heard else "no drone"
    return d, s, heard, fake, call


def demo(n, pick_random):
    if not SAVED.exists():
        sys.exit("no saved models yet, run: python spoof_demo.py train")
    ck = torch.load(SAVED, map_location=DEVICE)
    det, *_ = load_model(MODEL_PATH)
    det.load_state_dict(ck["det"])
    det.eval()
    spoof = DroneCNN().to(DEVICE)
    spoof.load_state_dict(ck["spoof"])
    spoof.eval()

    real_files, real = load_dir(LIVE / "real_drone")
    fake_files, fake = load_dir(REPLAYED / "real_drone")
    real_by_name = dict(zip([f.name for f in real_files], real))
    fake_by_name = dict(zip([f.name for f in fake_files], fake))

    # honest totals over every held-out pair first
    held = ck["held_out"]
    calls = {n: (verdict(det, spoof, ck, real_by_name[n]), verdict(det, spoof, ck, fake_by_name[n])) for n in held}
    alarms = sum(r[4] == "ALARM" for r, _ in calls.values())
    fooled = sum(f[2] for _, f in calls.values())
    through = sum(f[4] == "ALARM" for _, f in calls.values())
    print(f"\nall {len(held)} held-out pairs: real drone alarms {alarms / len(held):.0%} | "
          f"speaker fools detector alone {fooled / len(held):.0%} | spoofs through full system {through / len(held):.0%}")

    pool = held if pick_random else [n for n, (r, f) in calls.items() if r[4] == "ALARM" and f[4] == "SPOOF BLOCKED"]
    print("playing random held-out pairs" if pick_random else f"playing pairs that show the full attack ({len(pool)} of {len(held)} held-out pairs)")
    for name in np.random.default_rng().choice(pool, size=min(n, len(pool)), replace=False):
        for kind, folder, (d, s, heard, fake, call) in (("real drone", LIVE, calls[name][0]), ("speaker   ", REPLAYED, calls[name][1])):
            input(f"\n[enter] play {name} -- {kind.strip()}")
            subprocess.run(["afplay", str(folder / "real_drone" / name)])
            print(f"  {kind}  drone? {d:4.0%} {'yes' if heard else 'no '}   speaker? {s:4.0%} {'yes' if fake else 'no '}   -> {COLOR[call]}{call}{RESET}")


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else ""
    if arg == "train":
        train()
    else:
        try:
            demo(50, pick_random=(arg == "random"))
        except KeyboardInterrupt:
            print()
