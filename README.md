# Drone Acoustic Detection
[Supporting Doc](https://docs.google.com/document/d/1spNegbq3fJYjnkqIqJ_GkmG4IBpcOqkOcpvHhn9j29M/edit?usp=sharing)

A model that listens to a one second audio clip and says whether there's a drone in it. It's a CNN trained on spectrograms (pictures of sound), plus a simpler baseline model to compare it against.

The big thing I care about is testing it honestly. The main dataset has 11,704 clips, but they're all chopped from only about 122 real drone recordings. If one second of a recording ends up in training and the next second ends up in testing, the model has basically already heard the answer. So every clip gets tagged with the recording it came from, and the honest split keeps a whole recording on one side. I also make a leaky split on purpose, so I can show the difference.

## How it all fits together

![one pipeline, two uses](docs/chain_diagram.png)

Same recipe every time: one second of sound, turned into a spectrogram, into a small CNN. On the ground it listens for drones and checks whether it's a real drone or a speaker faking one. Mounted on a drone it listens for people under the drone noise. Each stage is tested on its own so far.

![data pipeline](docs/pipeline.svg)

The data side in more detail. Blue is the data pipeline and the baseline model, orange is the CNN. The editable version is `docs/pipeline.drawio` (open it at [app.diagrams.net](https://app.diagrams.net)).

## Results

Final numbers, everything rerun on the current code. Every result is on data the model never trained on.

| | Baseline (logistic regression) | CNN |
|---|---|---|
| Honest split PR-AUC | 0.949 | 0.979 |
| Leaky split PR-AUC | 0.892 | 0.930 |
| Mixed clips, honest split (drone with noise on top) | 82% (82/100) | 97% (97/100) |

PR-AUC is how well it ranks drones above non drones, 1.0 is perfect. I use it instead of accuracy because 88% of the clips have no drone, so a model that just says "no" every time would get 88% and learn nothing.

| | Before | After | What fixed it |
|---|---|---|---|
| New mic, drones caught (avg of 8 seeds) | 77% | 91% | Recalibration |
| Same drone, any volume | 33–99% | 99.7% | Volume independent spectrograms |
| People found in real rooms | 4% | 60% | Training on real recordings |
| Speaker spoofs getting through | 60% | 2% | Spoof check |

## Setup

I built and tested it on Python 3.14.

```bash
git clone https://github.com/mi6uelange7/DroneAcousticDetection
cd DroneAcousticDetection
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If you have an NVIDIA GPU and want training to go faster, install the CUDA version of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/). It runs fine on a regular CPU too, just slower.

## Quick start (no data needed)

The trained model (`model.pt`) is in the repo, so right after setup you can listen for drones on your mic:

```bash
python live_detect.py model.pt 0.8
```

It uses your default mic. Pass part of a mic's name as a third argument to pick a different one. Ctrl+C stops it. To score a wav file instead: `python predict.py some_clip.wav`. Everything below is for retraining and rerunning the tests, which needs the datasets.

## Getting the data

The audio isn't in this repo, it's too big. Everything goes in a `data/` folder, which git ignores.

**1st dataset** ([saraalemadi/DroneAudioDataset](https://github.com/saraalemadi/DroneAudioDataset)). You only need the `Binary_Drone_Audio` folder, about 400 MB:

```bash
mkdir -p data && cd data
git clone --depth 1 --filter=blob:none --sparse https://github.com/saraalemadi/DroneAudioDataset
git -C DroneAudioDataset sparse-checkout set Binary_Drone_Audio
cd ..
```

**2nd dataset** ([pcasabianca/Acoustic-UAV-Identification](https://github.com/pcasabianca/Acoustic-UAV-Identification)). The audio is on Dropbox, linked from their README. Download `Recorded Audios.zip` (about 455 MB) into `data/`, then only pull out the `Real World Testing` folder:

```bash
mkdir -p data/domain_corpus
unzip "data/Recorded Audios.zip" 'Real World Testing/*' -d data/domain_corpus/extracted
```

When you're done it should look like this:

```
data/
  DroneAudioDataset/Binary_Drone_Audio/
    yes_drone/        1,332 clips
    unknown/         10,372 clips
  domain_corpus/extracted/Real World Testing/
    drone/              273 clips
    no drone/           273 clips
```

## Running it

`manifest.csv`, `splits.csv`, `splits_naive.csv` and `domain_manifest.csv` are already in the repo, so you can skip straight to step 2. Step 1 is only if you want to rebuild them from scratch.

**1. Rebuild the manifest and splits (optional)**

```bash
python build_manifest.py data/DroneAudioDataset/Binary_Drone_Audio
python detect_silence.py data/DroneAudioDataset/Binary_Drone_Audio
python splits.py manifest.csv
python domain_manifest.py data/domain_corpus/extracted
```

**2. Check the honest split doesn't leak**

```bash
python -m pytest tests -v
```

All 4 should pass. The last one checks that the leaky split still leaks, because if it ever stopped, the comparison would be meaningless.

**3. Baseline model**

```bash
python baseline.py data/DroneAudioDataset/Binary_Drone_Audio
python domain_test.py data/DroneAudioDataset/Binary_Drone_Audio manifest.csv data/domain_corpus/extracted domain_manifest.csv
```

A few minutes each, most of it is loading audio.

**4. CNN**

```bash
python features.py data/DroneAudioDataset/Binary_Drone_Audio
python train.py
python cnn_domain_test.py
```

`features.py` turns every clip into a spectrogram and saves them to `data/spectrograms/`, so it only has to happen once. Then `train.py` trains one model on the honest split and a separate one on the leaky split. `cnn_domain_test.py` trains on all of the 1st dataset and tests on the 2nd. Each training run is 15 epochs (15 passes through the data). On an NVIDIA GPU it's under a minute, on my M1 MacBook it's about 2.5 minutes for train.py and 1.5 for cnn_domain_test.py, on plain CPU around 6.

**5. Live mic and single clips**

```bash
python save_model.py
python live_detect.py model.pt 0.8 "MacBook Pro"
python predict.py --play some_clip.wav
```

`save_model.py` trains once and saves the model plus the recalibration as `model.pt`. `live_detect.py` listens on the mic (the last argument is part of the mic's name), keeps a rolling one second window, checks it every quarter second and averages the last four checks before calling it. `predict.py` scores wav files one at a time.

**6. Finding people under drone noise**

```bash
python human_detect.py
python droneaudioset_test.py
python droneaudioset_adapt.py
```

`human_detect.py` layers voices and other sounds on top of drone clips and trains a second model to say if there's a person under the drone noise. It needs [Mini LibriSpeech](https://www.openslr.org/31/) (`train-clean-5` and `dev-clean-2`) unpacked in `data/speech/`. The other two test it on [DroneAudioSet](https://huggingface.co/datasets/ahlab-drone-project/DroneAudioSet), real drones with real rooms and a speaker playing people sounds. Put a few of its `drone-with-source` parquet files plus the `ground-truth-annotations` txt files in `data/droneaudioset/`.

About 78% of speech caught on my own mixes, only 4% on the real recordings, and about 60% after training on real recordings and testing in a room it never heard (81–83% for shouting within 3–6 m). The mixes were too clean compared to real life.

**7. Spoofing (a speaker faking a drone)**

```bash
./spoof_session.sh
python spoof_test.py
python spoof_demo.py train
python spoof_demo.py
```

`spoof_session.sh` walks through the whole recording session and waits for enter between steps: 60 s of empty room, the real drone hovering close and then farther away, then it plays every one of those drone clips through a Bluetooth speaker and records them again on the same mic. So each real clip has a replayed copy of the exact same second, and the only difference between them is whether it came out of a speaker.

`spoof_test.py` splits the pairs by 10 second blocks (a clip and its replay always stay on the same side), tunes the drone detector to this drone, and then attacks it with the speaker. Then it trains a second model on real vs speaker, and only sounds the alarm if the detector says drone and the spoof check says real:

| | Real drone sets off alarm | Speaker spoof gets through |
|---|---|---|
| Detector alone | 84% | 60% |
| Detector + spoof check | 84% | 2% |

The spoof check catches 98% of replays and wrongly flags 10% of real drones (AUC 0.93). It works because a small speaker can't push the deepest bass, including the air the propellers push onto the mic (`docs/spoof_spectrum.png`). A simple rule that just measures the bass was too weak (AUC 0.68), so it needed the CNN.

`spoof_demo.py` plays a real clip and its replay from the held-out blocks and shows what both models say. `python spoof_demo.py live` runs both models on the live mic together, so a real drone sets off the alarm and a speaker gets blocked.

## What each file does

| File | What it does |
|---|---|
| `build_manifest.py` | Goes through the audio and tags every clip with the recording it was cut from. Writes `manifest.csv`. |
| `detect_silence.py` | Flags clips that are pure silence. Adds a `silent` column instead of deleting them, so results can be run with and without. |
| `splits.py` | Makes the honest split (`splits.csv`) and the leaky one (`splits_naive.csv`). |
| `tests/test_no_leakage.py` | Proves no recording lands on both sides of the honest split. |
| `baseline.py` | Simple model. Squashes each clip into 40 numbers (MFCCs) and draws a line between drone and not drone with logistic regression. |
| `domain_manifest.py` | Lists the 2nd dataset's clips in the same format. |
| `domain_test.py` | Baseline trained on the 1st dataset, tested on the 2nd. |
| `features.py` | Turns each clip into a 64x65 mel spectrogram and caches it. |
| `train.py` | The CNN. 3 layers that scan the spectrogram for patterns, then zoom out. Trains honest and leaky models. |
| `cnn_domain_test.py` | CNN trained on the 1st dataset, tested on the 2nd. |
| `recalibrate.py` | Fixes the cutoff on the 2nd dataset using a small slice of it, checked across 8 seeds. |
| `save_model.py` | Trains once and saves the model and the recalibration together as `model.pt`. |
| `live_detect.py` | Drone or no drone on a live mic, rolling window plus smoothing. |
| `predict.py` | Scores wav files with the saved model. |
| `human_detect.py` | Second model: is there a person under the drone noise. Builds its own mixes. |
| `droneaudioset_test.py` | Tests the human detector on real drone recordings it never trained on. |
| `droneaudioset_adapt.py` | Trains on real recordings, tests in a room it never heard. |
| `record_clips.py` | Records the mic and cuts it into one second clips, for the real drone and room tone. |
| `replay_record.py` | Plays clips through a speaker and records them back on the mic. The spoofing attack. |
| `spoof_session.sh` | The whole spoof recording session in one go. |
| `spoof_test.py` | The attack and the defense: tunes the detector to the drone, attacks it with the speaker, trains the spoof check. |
| `spoof_demo.py` | Plays real and replayed clips and shows what the detector and spoof check say. |
| `manifest_io.py` | The one function that reads the manifest, shared by everything. |

## Known issues / what's next

- **The person finder isn't live yet.** The drone detector and spoof check run together on the mic (`spoof_demo.py live`), but they were tuned in one room, and the person finder is only tested on recordings so far.
- **The spoof test is one drone, one speaker, one room, one mic.** A bigger speaker with real bass might get through more often. Testing that next.
- **Live, it gets fooled by airflow and buzzy sounds close to the mic.** The training data never had anything like that. Adding more non drone sounds like leaf blowers and hair dryers.
- **Mixed clips might leak a little.** The mixed clips are the clean recordings with noise layered on top, but they're their own groups. So a clean recording could be in training while its noisy copy is in testing. Checking that next.
- **Training data is all one mic in one room.** Probably why it's under confident on the 2nd dataset. More varied audio or augmentation would help.
- **Human detection has a lot of false alarms on real recordings,** around 40%, and normal talking volume is still hard to catch.
