# gesture classifier

Recognizes hand gestures live from a laptop webcam. MediaPipe turns each frame into 21 hand points, and a small model classifies the last 2 seconds (64 frames) into one of the 14 [IPN Hand](https://gibranbenitez.github.io/IPN_hand/) classes: pointing (1 or 2 fingers), clicks, double clicks, throws (up/down/left/right), open twice, zoom in/out, or non-gesture.

## Setup

```bash
uv sync
```

Pinned for macOS 14: `mediapipe==1.2.3` and `opencv-contrib-python==5.0.0.93` (newer versions need macOS 15).

Put the IPN HandS data in `data/`:

```
data/IPN_HandS_annotations/   temporal_annotations/ and splits/
data/landmarks_mp_hands/      one .json of MediaPipe landmarks per video
```

## Usage

```bash
uv run python train.py tcn --aug   # train a model -> runs/tcn_aug/  (models: tcn, gru, logreg, lgbm)
uv run python live.py              # webcam demo with the chosen model (tcn_aug), q to quit
uv run python record.py 5          # record your own gestures -> data/own/  (see data/own/README.md)
```

## Files

| File | What it does |
|---|---|
| `dataset.py` | loads IPN videos and own recordings, cuts 64-frame windows, augmentation |
| `features.py` | turns hand points into 85 features per frame (hand shape, movement, speed) |
| `models.py` | TCN and GRU |
| `train.py` | trains a model, keeps the best epoch by validation macro-F1 |
| `live.py` | webcam → MediaPipe → model → label on screen |
| `record.py` | prompted recording of your own gestures, labeled automatically |

## Results

Validation macro-F1 (IPN data from test split) and on my own recordings:

| Model | IPN val | Own data | CPU ms/window |
|---|---|---|---|
| **tcn_aug** (chosen) | **0.724** | **0.589** | 0.95 |
| tcn | 0.716 | 0.569 | 0.92 |
| gru_aug | 0.722 | 0.467 | 1.73 |
| gru | 0.715 | 0.487 | 1.75 |

Next: fine-tuning tcn_aug on my own recordings mixed with IPN.