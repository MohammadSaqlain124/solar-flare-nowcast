# TWIN-X: Solar Flare Nowcasting on Aditya-L1

TWIN-X watches the Sun in X-rays and does three things: detects a flare in progress, warns a few minutes before the peak of a strong one, and estimates its class. It uses two instruments on ISRO's Aditya-L1 spacecraft, SoLEXS for soft X-rays and HEL1OS for hard X-rays.

I built it for the Bharatiya Antariksh Hackathon 2026, under the team name Stellar Vectors.

**What it is not:** X-rays give minutes of warning, not hours. The system is written to run on a live feed, but Aditya-L1 data is published as an archive, so the demo replays past flares.

## Main result

**HEL1OS hard X-rays peak a median of 3.38 minutes before the SoLEXS soft X-ray peak** (95% CI 2.95 to 3.85, 418 flares). On GOES, the harder channel leads by only 44 seconds. This is measured directly from the light curves, with no model involved.

## Model results

Walk-forward evaluation over four folds: train on the past, test on the next block, move forward and repeat.

| M-class and above warning, 5 minutes ahead | GOES | Aditya-L1 |
|---|---|---|
| Days (the same 46 for both) | 46 | 46 |
| HSS | 0.477 ± 0.049 | 0.483 ± 0.024 |
| Flares caught | 91% (84 to 96%), n = 93 | 87% (79 to 93%), n = 87 |

HSS, the Heidke Skill Score, measures improvement over chance. I report it with precision instead of accuracy, because only about 1.3% of the windows are positive and a model that never warns would score about 98.7% accuracy.

For comparison, a simple threshold on the full GOES dataset reached a warning HSS of 0.122 and a precision of 0.074. The trained model reached 0.529 ± 0.010 and 0.445 ± 0.033 on the same split.

## What did not work

- **Hard X-rays did not improve the warning.** The lead is real, but a soft-only model scored 0.474 ± 0.006 against 0.467 ± 0.030 with both channels. Within a 5-minute window, the soft X-ray rise already carries the signal.
- **Aditya-L1 is not better than GOES here.** An early comparison suggested it was, but it used different days for each. On the same 46 days they tie, so I withdrew the claim.
- **Class prediction is close to chance.** Telling C-class flares from M and above gave an AUC of 0.415 to 0.468. Treat that output as experimental.

## How it works

```
GOES XRS                    SoLEXS + HEL1OS (FITS)
run_pipeline.py             build_aditya.py
      |                            |
      |                     build_aditya_dataset.py
      v                            v
   clean -> background -> 6 causal features -> 30-minute windows
                         |
                         v
          causal CNN / TCN with a shared trunk
                         |
         detection  |  warning  |  class
```

- Every feature uses only past data, so nothing from the future leaks in.
- The convolutions are causal for the same reason.
- Focal loss handles the rarity of warning windows.
- Decision thresholds are chosen on validation data and tested once.
- The same cleaning and training code runs on GOES and Aditya-L1, so the comparison is between instruments and not between pipelines.

## Demo

Open `frontend/index.html` in a browser. It needs no server or build step. It replays real model outputs on 250 test flares from `frontend/events.js`. A screen recording is in `demo/`.

## Run it

```bash
python -m venv venv
venv\Scripts\activate            # Linux / macOS: source venv/bin/activate
pip install -r requirements.txt
pip install torch                # not listed in requirements.txt
```

`requirements.txt` was exported on Windows. On Linux or macOS, remove the `pywinpty` line first.

**GOES, downloaded automatically:**

```bash
python run_pipeline.py
python walk_forward.py --arch tcn --warn-weight 10
```

**Aditya-L1:** the data needs a free account on ISRO's PRADAN portal. Put the files in `data/aditya/solexs/` and `data/aditya/hel1os/`. Run the GOES pipeline first, because the flare labels come from it.

```bash
python build_aditya.py
python build_aditya_dataset.py
python walk_forward.py --arch tcn --warn-weight 10 --data data/aditya_dataset.npz
```

Training is much faster on a GPU: about 5 minutes on a Colab T4 against about an hour on my laptop's CPU.

## Project structure

| Path | What is in it |
|---|---|
| `config.py` | every setting: dates, window length, warning horizon |
| `src/` | cleaning, features, networks, losses, metrics, training |
| `run_pipeline.py` | GOES download through to the dataset |
| `build_aditya.py`, `build_aditya_dataset.py` | the same for Aditya-L1 |
| `train.py`, `walk_forward.py`, `multi_seed.py`, `sweep_warn_weight.py` | training and evaluation |
| `build_goes46.py`, `lead_time.py`, `build_ablation.py`, `classify_events.py` | the checks behind the results above |
| `export_events.py` | writes the model outputs the demo replays |
| `notebooks/` | exploration, in the order it was done |
| `tests/` | reproduction and smoke tests |

`PROJECT_STATE.md` has the full detail: every result, the bugs I hit and how each was fixed.

## Data

- GOES X-ray flux from NOAA, with flare labels from the HEK catalogue
- SoLEXS and HEL1OS light curves from Aditya-L1, through ISRO's PRADAN portal

Raw data and trained models are not in this repository.

## Author

Mohd Saqlain Hussain, B.Tech CSE, Invertis University
