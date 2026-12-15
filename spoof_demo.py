# spoof_demo.py -- demo of the spoof defense. plays a real drone clip, then the
# same clip replayed through the speaker, and shows what each model says about it.
# these are recorded clips from the spoof session, not the live mic.
#
#   python spoof_demo.py train     train both models once and save them (about a minute)
#                                  if data/live/phone_spoof/ exists (record_clips.py phone_spoof 120
#                                  while a phone plays drone videos), 70% of it goes into the spoof
#                                  check's training as more fakes, the other 30% checks it.
#                                  same for data/live/drone_now/ as more real drone (record it
#                                  where the demo will be, so it knows the drone in that room).
#                                  and data/live/not_drone/ (phone reels, house noise, anything
#                                  with no drone) goes to the detector as more not-drone
#   python spoof_demo.py           play held-out pairs that show the full attack, ctrl-c to stop
#   python spoof_demo.py random    same but random held-out pairs, misses and all
#   python spoof_demo.py live      both models on the live mic, same rolling window as live_detect.py
#
# same split and models as spoof_test.py, so the totals it prints match the poster.
# only ever plays clips from the held-out blocks, never ones it trained on. default
# mode picks pairs where the real drone alarms and its replay fools the detector but
# gets blocked, and says so on screen.

import subprocess
import sys
from collections import deque
from pathlib import Path

import librosa
import numpy as np
import sounddevice as sd
import torch

from features import SR
from live_detect import HOP, SMOOTH
from predict import MODEL_PATH, load_model
from spoof_test import (ALARM, LIVE, REPLAYED, load_dir, pairs_and_split, spec_batch,
                        train_spoof_check, tune_detector)
from train import DEVICE, DroneCNN

SAVED = Path("spoof_demo.pt")
PHONE = LIVE / "phone_spoof"
# live drone line. the drone a meter or two away scores 60-70%, under the 80% the recorded
# test uses, and at 60% it hears it 60% of the time instead of 3%. false alarms on reels and
# songs stay around 3-8%, and the spoof check still lets only 8% of phone videos through
LIVE_ALARM = 0.6
# the volume fix (ref=np.max) throws loudness away, so quiet steady noise like ocean
# ambience gets scaled up to look as strong as a drone. this puts one loudness check
# back: on this laptop mic a running drone within ~2 m is never under 0.0057 rms,
# ocean ambience from a phone tops out around 0.0025. halfway between
QUIET = 0.004
NOW = LIVE / "drone_now"
NOT_DRONE = Path("data/DroneAudioDataset/Binary_Drone_Audio/unknown")
MINE = LIVE / "not_drone"
COLOR = {"ALARM": "\033[1;31m", "SPOOF BLOCKED": "\033[1;32m", "no drone": "\033[2m"}
RESET = "\033[0m"


def train():
    pairs, is_test = pairs_and_split()
    _, room = load_dir(LIVE / "room")
    # clips come in recording order, so the last 30% is held out whole, no neighbors leak
    _, phone = load_dir(PHONE) if PHONE.exists() else ([], [])
    now_files, now = load_dir(NOW) if NOW.exists() else ([], [])
    # the drone cuts out sometimes, drop the near-silent seconds (room tone sits around 0.002).
    # then hold out the last 30% of each take, not of everything, or a whole new take (like
    # a new distance) ends up only in the test and never gets trained on
    takes = {}
    for f, c in zip(now_files, now):
        if np.sqrt(np.mean(c ** 2)) >= 0.005:
            takes.setdefault(f.name.split("_")[0], []).append(c)
    now_train = [c for t in takes.values() for c in t[:int(len(t) * 0.7)]]
    now_test = [c for t in takes.values() for c in t[int(len(t) * 0.7):]]
    now = now_train + now_test
    p_cut, n_cut = int(len(phone) * 0.7), len(now_train)
    # 300 random not-drone clips from the main dataset (talking, traffic, music...) go in
    # with the room tone, 200 more check it. with only room tone as not-drone it called
    # anything that wasnt silence a drone, a cat video included
    others = np.random.default_rng(42).permutation(sorted(NOT_DRONE.glob("*.wav")))[:500] if NOT_DRONE.exists() else []
    others = [librosa.load(f, sr=SR)[0] for f in others]
    # my own not-drone recordings, last 30% of each take held out like the drone takes
    mine_files, mine = load_dir(MINE) if MINE.exists() else ([], [])
    m_takes = {}
    for f, c in zip(mine_files, mine):
        m_takes.setdefault(f.name.split("_")[0], []).append(c)
    mine = [c for t in m_takes.values() for c in t[:int(len(t) * 0.7)]] + [c for t in m_takes.values() for c in t[int(len(t) * 0.7):]]
    m_cut = sum(int(len(t) * 0.7) for t in m_takes.values())
    # keep not-drone from outweighing drone by more than about 2 to 1, past that it got
    # so careful it stopped calling the real drone a drone
    n_pos = int((~is_test).sum()) + n_cut
    n_dataset = max(50, 2 * n_pos - m_cut - 42)
    det, d_mean, d_std, _ = tune_detector(pairs, is_test, room, extra_pos=now[:n_cut], extra_neg=others[:min(300, n_dataset)] + mine[:m_cut])
    if others[300:]:
        fa = np.mean([score(det, c, d_mean, d_std) >= ALARM for c in others[300:]])
        print(f"not-drone clips held out: {len(others) - 300}, false drone alarms {fa:.0%}")
    if mine[m_cut:]:
        fa = np.mean([score(det, c, d_mean, d_std) >= ALARM for c in mine[m_cut:]])
        print(f"my not-drone recordings held out: {len(mine) - m_cut}, false drone alarms {fa:.0%}")
    if now[n_cut:]:
        heard = np.mean([score(det, c, d_mean, d_std) >= ALARM for c in now[n_cut:]])
        print(f"drone_now clips held out: {len(now) - n_cut}, detector hears drone {heard:.0%}")
    # same number of new fakes as new real. with more phone than drone from the same night
    # it learned "sounds like tonight = speaker" and called the real drone fake 89% of the time
    step = max(1, p_cut // max(1, n_cut))
    spoof, s_mean, s_std, line = train_spoof_check(pairs, is_test, extra_real=now[:n_cut], extra_fake=phone[:p_cut:step][:n_cut])
    if phone[p_cut:]:
        caught = np.mean([score(spoof, c, s_mean, s_std) >= line for c in phone[p_cut:]])
        print(f"phone clips held out: {len(phone) - p_cut}, caught as speaker {caught:.0%}")
    if now[n_cut:]:
        flagged = np.mean([score(spoof, c, s_mean, s_std) >= line for c in now[n_cut:]])
        print(f"drone_now clips held out: {len(now) - n_cut}, wrongly called speaker {flagged:.0%}")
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


def load_both():
    if not SAVED.exists():
        sys.exit("no saved models yet, run: python spoof_demo.py train")
    ck = torch.load(SAVED, map_location=DEVICE)
    det, *_ = load_model(MODEL_PATH)
    det.load_state_dict(ck["det"])
    det.eval()
    spoof = DroneCNN().to(DEVICE)
    spoof.load_state_dict(ck["spoof"])
    spoof.eval()
    return det, spoof, ck


# a 0-1 score as a bar, with a tick where the line is
def meter(x, line, width=20):
    cells = ["#" if i < round(x * width) else "-" for i in range(width)]
    cells[min(width - 1, round(line * width))] = "|"
    return "[" + "".join(cells) + "]"


VERDICT = {
    "no drone": ("\033[2m", "listening... no drone"),
    "ALARM": ("\033[1;37;41m", "  REAL DRONE - ALARM  "),
    "SPOOF BLOCKED": ("\033[1;30;42m", "  FAKE DRONE (speaker) - BLOCKED  "),
}


# both models on the mic. keeps the newest second, checks it every HOP, and
# calls it on the average of the last SMOOTH checks, same as live_detect.py.
# redraws one panel from the top of the screen instead of scrolling, so its readable
# from across a room. from the top, not n lines up, so a wrapped line cant break it
def live():
    det, spoof, ck = load_both()
    info = sd.query_devices(sd.default.device[0])
    rate = int(info["default_samplerate"])
    hop = int(rate * HOP)
    window = np.zeros(0, dtype=np.float32)
    d_recent, s_recent = deque(maxlen=SMOOTH), deque(maxlen=SMOOTH)
    head = f"listening on {info['name']}, ctrl-c to stop"
    print("\033[2J", end="")  # clear the screen once, then every frame redraws from the top
    with sd.InputStream(samplerate=rate, channels=1, dtype="float32", blocksize=hop) as stream:
        while True:
            block, _ = stream.read(hop)
            window = np.concatenate([window, librosa.resample(block[:, 0], orig_sr=rate, target_sr=SR)])[-SR:]
            if len(window) < SR:
                continue
            quiet = np.sqrt(np.mean(window ** 2)) < QUIET
            d_recent.append(0.0 if quiet else score(det, window, ck["d_mean"], ck["d_std"]))
            s_recent.append(score(spoof, window, ck["s_mean"], ck["s_std"]))
            d, s = np.mean(d_recent), np.mean(s_recent)
            heard, fake = d >= LIVE_ALARM, s >= ck["line"]
            call = "ALARM" if heard and not fake else "SPOOF BLOCKED" if heard else "no drone"
            # step 2 only ever learned real drone vs played back drone, so it only
            # gets asked once step 1 hears a drone
            if heard:
                step2 = f"{meter(s, ck['line'])} {s:4.0%}  {'fake' if fake else 'real'}"
            else:
                step2 = "\033[2m(only asked if 1 says yes)\033[0m"
            color, text = VERDICT[call]
            rows = [
                f"  1. drone?           {meter(d, LIVE_ALARM)} {d:4.0%}  {'yes' if heard else 'no, too quiet' if quiet else 'no'}",
                f"  2. real or fake?    {step2}",
                "",
                f"  {color}{text}{RESET}",
                "",
            ]
            print("\033[H" + "".join(f"\033[K{r}\n" for r in [head, ""] + rows) + "\033[J", end="", flush=True)


def demo(n, pick_random):
    det, spoof, ck = load_both()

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
            print(f"  {kind}  drone? {d:4.0%} {'yes' if heard else 'no '}   fake? {f"{s:4.0%}" if heard else "  --"} {('yes' if fake else 'no ') if heard else '   '}   -> {COLOR[call]}{call}{RESET}")


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else ""
    if arg == "train":
        train()
    elif arg == "live":
        try:
            live()
        except KeyboardInterrupt:
            print()
    else:
        try:
            demo(50, pick_random=(arg == "random"))
        except KeyboardInterrupt:
            print()
