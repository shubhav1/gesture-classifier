# Your own gesture recordings

Recordings of your own gestures, used to fine-tune the model on you. `record.py` writes them here in the same formats as IPN HandS, so `dataset.py` loads them like any other video.

## Recording a session

From the `gesture_classifier` folder:

```bash
uv run python record.py        # 15 reps of each gesture, about 15 min
uv run python record.py 5      # shorter: 5 reps, about 5 min
```

1. **First 20 seconds: no gestures.** Move naturally: touch your face, talk, rest your hand, wave it around casually. This teaches the model what *not* to react to.
2. **Then one gesture at a time, in random order:**
   - `NEXT: throw left`, with a hint underneath: get ready.
   - `GO: throw left`, with a shrinking bar: do the gesture **once** before the bar runs out.
   - `rest`: relax.
3. **Keys:**
   - **space**: pause or resume.
   - **x**: redo the last gesture, if you messed it up. Press it during `rest` or `NEXT`.
   - **q**: save and quit. Nothing recorded is lost, and the session also autosaves every 10 gestures.

Labels are automatic: for each GO window, the frames where your hand actually moved get the gesture's label. If your hand wasn't visible for at least half of a GO window, that gesture gets asked again.

## Tips

- **Aim for 3 sessions that differ from each other:** different lighting, sitting closer or further away, a different spot in the frame. Variety matters more than the number of reps.
- Use the hand you'll actually use live. The IPN data is about 94% right-handed.
- Do gestures the way you naturally would. That's the point of fine-tuning.
- Keep your hand fully in frame during GO.

## What gets saved

Each session is named `own_<date>_<time>` and saved as three files:

- `annotations/<session>.txt`: which gesture happened in which frames
- `landmarks/<session>.json`: the 21 hand points per frame from MediaPipe. **No video or images are saved.**
- `meta/<session>.json`: camera size and aspect ratio, fps, date and number of gestures

To delete a bad session, remove its three files, plus `data/cache/<session>.npz` if it exists.

## After recording

Fine-tuning isn't set up yet. Once you have sessions, the plan is:

1. **Baseline:** measure the current models on your recordings.
2. **Fine-tune:** start from a trained model, using your sessions mixed with IPN. One session is held out for testing.
3. **Compare:** results go to a new folder such as `runs/tcn_aug_ft/`, next to the existing runs.
