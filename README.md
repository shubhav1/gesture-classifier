# gesture classifier

Recognizes hand gestures live from a laptop webcam and uses them to control the Mac. MediaPipe turns each frame into 21 hand points, and a small model classifies the last 2 seconds (64 frames) into one of the 14 [IPN Hand](https://gibranbenitez.github.io/IPN_hand/) classes: pointing (1 or 2 fingers), clicks, double clicks, throws (up/down/left/right), open twice, zoom in/out, or non-gesture. Some gestures trigger actions, like going to the desktop, opening Spotify, or putting the current app side by side with Claude.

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
uv run python live.py              # webcam demo + actions with the chosen model (tcn_aug_ft), q to quit
uv run python record.py 5          # record your own gestures -> data/own/  (see data/own/README.md)
python3 finetune.py                # fine-tune tcn_aug on own recordings + IPN -> runs/tcn_aug_ft/
```

## Files

| File | What it does |
|---|---|
| `dataset.py` | loads IPN videos and own recordings, cuts 64-frame windows, augmentation |
| `features.py` | turns hand points into 85 features per frame (hand shape, movement, speed) |
| `models.py` | TCN and GRU |
| `train.py` | trains a model, keeps the best epoch by validation macro-F1 |
| `live.py` | webcam → MediaPipe → model → label on screen, and runs the gesture's action |
| `record.py` | prompted recording of your own gestures, labeled automatically |
| `finetune.py` | continues training a model on own recordings mixed with IPN |
| `actions/` | one AppleScript per computer action, run by `live.py` when its gesture fires |

## Actions

`live.py` runs a script from `actions/` when a gesture fires (the `actions` setting at the top maps gestures to files):

| Gesture | Script | Does |
|---|---|---|
| point 2 fingers | `open_spotify.applescript` | brings up Spotify in full screen |
| throw up | `minimize.applescript` | minimizes the window you're in (like the yellow button) |
| throw right | `go_to_desktop.applescript` | jumps to the desktop from a full-screen app |
| open twice | `open_google.applescript` | new Chrome window on google.com |
| double click 2 fingers | `split_with_claude.applescript` | current app on the left half, Claude on the right |
| zoom in / zoom out | `zoom_in.applescript` / `zoom_out.applescript` | macOS screen zoom, in any app |

Each gesture fires its action once, even if held or long (pointing fires when you start holding it), with at least 1 s between actions. Try any action without a gesture with `osascript actions/<file>`. To add one, put a new `.applescript` in `actions/` and add a line to `actions` in `live.py`.

### macOS settings

All in System Settings, for VS Code or Terminal (whichever runs `live.py`):

- **Privacy & Security → Camera**: needed for the webcam.
- **Privacy & Security → Accessibility**: needed for every action.
- **Automation**: macOS asks once per app the first time an action controls it (System Events, Google Chrome, Spotify, Claude). Click OK.
- **Keyboard → Keyboard Shortcuts → Mission Control → "Switch to Desktop 1"**: needed for throw right.
- **Accessibility → Zoom → "Use keyboard shortcuts to zoom"**: needed for zoom in/out.
- **Accessibility → Display → Reduce motion** (optional): turns macOS's full-screen and desktop-switch slide animations into a quick fade, so actions look instant.

## Notes

- `finetune.py` runs with the system `python3` (torch 2.12.1) because the uv environment's torch 2.16 can't use the Mac GPU on macOS 14. Under `uv run` it works but falls back to the CPU (~20 min instead of ~4).
- `live.py` and `record.py` run at 30 fps (what the model was trained on) by reading the camera in a background thread and running MediaPipe on the GPU. MediaPipe 1.2.3 leaks memory on the GPU, so it gets restarted every so often while no hand is in view.
- tcn_aug was chosen for finetuning out of the 4 models (TCN model, trained on augmented IPN dataset) because it performed the best on some self-recorded data.
- tcn_aug_ft works noticeably better, but often mistakens click 1 finger and click 2 fingers with double click 1 finger and double click 2 fingers. so, for computer actions, i'm only using the double click to prevent false fires.
- The model sees unmirrored camera frames, like the IPN videos. Only the preview is mirrored.

## Results

Macro-F1 on the IPN validation split (people held out of training) and on my own recordings. The IPN test split hasn't been used yet:

| Model | IPN val | Own data | CPU ms/window |
|---|---|---|---|
| **tcn_aug_ft** (chosen) | 0.711 | 0.578 | 0.95 |
| tcn_aug | **0.724** | **0.589** | 0.95 |
| tcn | 0.716 | 0.569 | 0.92 |
| gru_aug | 0.722 | 0.467 | 1.73 |
| gru | 0.715 | 0.487 | 1.75 |

tcn_aug_ft is tcn_aug fine-tuned on 3 of my sessions (15 of each gesture) and scored on 3 other sessions it never trained on. Its F1 is about the same, but it misses far fewer gestures (8% vs 21% called non-gesture), and it works much better live. Its extra false triggers come right before or after real gestures, and the smoothing in `live.py` absorbs most of them.