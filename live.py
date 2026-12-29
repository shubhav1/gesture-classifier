import os
import sys
import json
import time
import pickle
import collections
import threading
import queue
import subprocess
import ssl
import urllib.request
import certifi
import numpy as np
import cv2
import torch
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import hand_landmarker
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode
from features import window_features, summary_features, pick_hand
from dataset import classes, window, stride
import models

# usage: python live.py <run>   run = a folder in runs/, e.g. tcn_aug, gru, tcn. press q to quit
# webcam -> mediapipe hand points -> last 64 frames -> window_features -> model -> smoothing -> label on screen
# tcn_aug_ft is the default: tcn_aug (best IPN val 0.724, fastest at ~1 ms/window) fine-tuned on own recordings by finetune.py.
# misses far fewer of my gestures (21% -> 8% on held-out own sessions) and worked a lot better live
run = sys.argv[1] if len(sys.argv) > 1 else 'tcn_aug_ft'

camera = 0 # which camera. the iphone (continuity camera) can show up too, check the size printed at startup
width, height = 1280, 720 # asked of the camera, it may give something else. aspect is read off every frame anyway
mirror = False # flip frames before mediapipe. IPN HandS frames are NOT mirrored: tested live, with mirrored frames throws came out
               # left/right swapped and the right hand got labeled 'Left' (IPN's right-handed videos say 'Right' 93% of the time)
mirror_display = True # show the preview like a mirror, which feels natural. only the screen gets flipped, never what the model sees
fps = 30 # what the models were trained on. the window is resampled to this, so a slower camera still gives a 2s window
threshold = 0.7 # min probability before a prediction counts
hold = 3 # same gesture this many predictions in a row (~0.4s at stride 4) before it shows
cooldown = 1.0 # seconds after a click/throw/zoom before another one can fire, so one gesture isnt reported twice
poses = {1, 2} # pointing is held, not done once: shown for as long as it lasts, no cooldown
show_for = 1.5 # seconds an event label stays on screen
# computer actions: gesture class id -> script in actions/, run with osascript. each script says what it does and which
# macOS setting it needs. all of them need VS Code / Terminal allowed in system settings > privacy & security > accessibility
actions_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'actions')
actions = {
    2: 'open_spotify.applescript', # point 2 fingers
    5: 'minimize.applescript', # throw up
    8: 'go_to_desktop.applescript', # throw right
    9: 'open_google.applescript', # open twice
    11: 'split_with_claude.applescript', # double click 2 fingers
    12: 'zoom_in.applescript', # zoom in
    13: 'zoom_out.applescript', # zoom out
}
show_timing = False # True prints ms per step every ~2s, to find what holds the loop under 30fps (camera alone does 30)
mp_gpu = True # mediapipe on the mac gpu (metal): ~9 vs ~17 ms/frame on cpu. falls back to cpu if the gpu wont start
show_every = 2 # refresh the window every 2nd frame. cv2.waitKey costs ~15 ms on macOS whatever the window size, and doing it
               # every frame (plus mediapipe) went over the 33 ms budget and halved the fps. the model still sees every frame

# mediapipe hand model, the same 21 points as data/landmarks_mp_hands. downloaded once
mp_model = 'data/hand_landmarker.task'
mp_url = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task'
if not os.path.exists(mp_model):
    print(f'downloading {mp_url}')
    # certifi's certificates: python.org's mac python doesnt use the system ones and fails the ssl check otherwise
    with urllib.request.urlopen(mp_url, context=ssl.create_default_context(cafile=certifi.where())) as r, open(mp_model, 'wb') as f:
        f.write(r.read())
def make_landmarker(delegate):
    lmk = hand_landmarker.HandLandmarker.create_from_options(hand_landmarker.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=mp_model, delegate=delegate), running_mode=VisionTaskRunningMode.VIDEO, num_hands=2))
    lmk.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGBA, data=np.zeros((64, 64, 4), np.uint8)), 0) # fails here, not mid-run
    return lmk
delegate = BaseOptions.Delegate.GPU if mp_gpu else BaseOptions.Delegate.CPU
try:
    landmarker = make_landmarker(delegate)
except Exception as e:
    print(f'mediapipe gpu failed ({str(e).splitlines()[0][:80]}), using cpu')
    delegate = BaseOptions.Delegate.CPU
    landmarker = make_landmarker(delegate)
# mediapipe 1.2.3 on the gpu never frees the frames it's given (~3.5 MB each at 720p, ~110 MB/s) and crashed a recording
# after ~5 min. closing it frees them, so it gets reopened (~200 ms, the camera thread queues frames meanwhile). reopening also
# drops its hand tracking and it has to find the hand from scratch, which missed hands mid-gesture, so it only happens
# with no hand in view, or after reopen_max frames whatever (~3.5 GB by then)
reopen_every = 300 # frames before it reopens at the next moment with no hand in view
reopen_max = 900
since_reopen = 0

# the trained model, rebuilt from what train.py saved
meta = json.load(open(f'runs/{run}/meta.json'))
if meta['model'] in models.models:
    model = models.models[meta['model']](**meta['model_args'])
    model.load_state_dict(torch.load(f'runs/{run}/best.pt', map_location='cpu'))
    model.eval()
    def predict(x):
        with torch.no_grad():
            return torch.softmax(model(torch.from_numpy(x)[None]), -1)[0].numpy()
else: # logreg / lgbm
    model = pickle.load(open(f'runs/{run}/model.pkl', 'rb'))
    def predict(x):
        return model.predict_proba(summary_features(x)[None])[0]
print(f'{run}: val macro-F1 {meta["val"]["macro_f1"]:.3f}, augment {meta.get("augment", False)}')

cap = cv2.VideoCapture(camera, cv2.CAP_AVFOUNDATION)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
cap.set(cv2.CAP_PROP_FPS, fps)
ok, frame = cap.read()
if not ok:
    sys.exit('no frames from the camera. give vs code / terminal camera access in system settings > privacy & security > camera')
print(f'camera {camera}: {frame.shape[1]}x{frame.shape[0]}, aspect {frame.shape[1] / frame.shape[0]:.2f}')

# the camera is read in its own thread, which grabs every frame as it arrives and stamps it with the capture time.
# reading it in the main loop dropped a frame whenever one loop took over 33 ms (a window refresh, mediapipe with a hand
# in view), even with the average under 33 -> ~21fps. now a slow loop just catches up on the next frame
frames_q = queue.Queue(maxsize=15) # ~0.5s backlog. if the loop falls further behind than that the oldest frame is dropped
running, dropped = True, 0
def reader():
    global dropped
    while running:
        ok, f = cap.read()
        if not ok:
            frames_q.put(None)
            return
        if frames_q.full():
            try:
                frames_q.get_nowait()
                dropped += 1
            except queue.Empty:
                pass
        frames_q.put((f, time.monotonic()))
reader_thread = threading.Thread(target=reader, daemon=True)
reader_thread.start()

buf = collections.deque(maxlen=8 * window) # (time, landmarks [21, 3], is_left, hand found), enough history even at a low fps
recent = collections.deque(maxlen=hold) # last few (class, prob) predictions
event, event_time, last_fire = None, -1e9, -1e9 # what to show, when it was last seen, when the last click/throw/zoom fired
fired = None # the gesture that last fired. it can't fire again until a prediction says something else: a long gesture
             # (open twice runs ~2s) kept being recognized past the cooldown and fired twice, opening two google windows
frame_times = collections.deque(maxlen=30)
n, last_ts = 0, -1
live_text = '' # top 3 raw predictions, bottom of the screen

timing = collections.deque(maxlen=60) # (camera wait, mediapipe, model, draw + show) in ms

while True:
    t0 = time.perf_counter()
    item = frames_q.get()
    if item is None:
        break
    frame, now = item # now = when the camera delivered it, not when this loop got to it
    t1 = time.perf_counter()
    frame_times.append(now)
    if mirror:
        frame = cv2.flip(frame, 1)
    aspect = frame.shape[1] / frame.shape[0]

    # mediapipe wants rgba (the gpu only takes 4 channels, cpu is fine with it too) and strictly increasing timestamps in ms
    ts = max(int(now * 1000), last_ts + 1)
    last_ts = ts
    result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGBA, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGBA)), ts)
    hands = [(np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32), hd[0].category_name == 'Left')
             for lms, hd in zip(result.hand_landmarks, result.handedness)]
    since_reopen += 1
    if delegate == BaseOptions.Delegate.GPU and (since_reopen >= reopen_every and not hands or since_reopen >= reopen_max):
        landmarker.close()
        landmarker = make_landmarker(delegate)
        since_reopen = 0
    t2 = time.perf_counter()
    hand = pick_hand(hands)
    if hand is None:
        buf.append((now, np.zeros((21, 3), dtype=np.float32), False, False))
    else:
        buf.append((now, hand[0], hand[1], True))

    # classify every stride frames, once there's 2s of history
    n += 1
    probs = None
    t = np.array([b[0] for b in buf])
    if n % stride == 0 and len(buf) >= window and t[-1] - t[0] >= (window - 1) / fps:
        # camera at ~30fps: the last 64 frames as they are, exactly like training
        # slower camera: resample to 30fps by taking the nearest real frame for each slot. this repeats frames (zero velocity
        # in between), so it's only a fallback. nearest-frame on a ~30fps camera would randomly repeat/skip frames from timing jitter
        cam_rate = (len(t[-window:]) - 1) / (t[-1] - t[-window])
        if cam_rate >= 0.9 * fps:
            idx = np.arange(len(buf) - window, len(buf))
        else:
            grid = now - (window - 1 - np.arange(window)) / fps
            idx = np.abs(t[None, :] - grid[:, None]).argmin(1)
        lm = np.stack([buf[i][1] for i in idx])
        is_left = np.array([buf[i][2] for i in idx])
        mask = np.array([buf[i][3] for i in idx])
        probs = predict(window_features(lm, is_left, mask, aspect))
        recent.append((probs.argmax(), probs.max()))
        if probs.argmax() != fired:
            fired = None # the gesture is over (something else was predicted), it can fire again next time

        # smoothing: same confident gesture `hold` times in a row
        c = recent[0][0]
        if len(recent) == hold and c != 0 and all(r[0] == c and r[1] >= threshold for r in recent):
            if c in poses and c not in actions: # a pose with an action fires once like any gesture, then not again until it ends
                event, event_time = c, now
            elif now - last_fire > cooldown and c != fired:
                event, event_time, last_fire, fired = c, now, now, c
                print(f'{time.strftime("%H:%M:%S")}  {classes[c]}  ({recent[-1][1]:.2f})' + (f'  -> {actions[c]}' if c in actions else ''))
                if c in actions:
                    subprocess.Popen(['osascript', os.path.join(actions_dir, actions[c])]) # doesnt wait for it, the camera loop keeps going

    t3 = time.perf_counter()
    if probs is not None:
        top = probs.argsort()[::-1][:3]
        live_text = '  '.join(f'{classes[i]} {probs[i]:.2f}' for i in top)
    cam_fps = (len(frame_times) - 1) / max(frame_times[-1] - frame_times[0], 1e-6)

    # draw: hand points, which hand mediapipe thinks it is, the current gesture, the top 3 raw predictions
    # dots go on before the display flip so they stay on the hand, text after so it isnt written backwards
    key = 255
    if n % show_every == 0:
        for lms, _ in hands:
            for x, y, _ in lms:
                cv2.circle(frame, (int(x * frame.shape[1]), int(y * frame.shape[0])), 4, (0, 255, 0), -1)
        flip_display = mirror_display != mirror
        if flip_display:
            frame = cv2.flip(frame, 1)
        for lms, is_left in hands:
            x0 = lms[0, 0] if not flip_display else 1 - lms[0, 0]
            cv2.putText(frame, 'Left' if is_left else 'Right', (int(x0 * frame.shape[1]), int(lms[0, 1] * frame.shape[0]) + 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        if event is not None and now - event_time < (0.3 if event in poses else show_for):
            cv2.putText(frame, classes[event], (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 4)
        if live_text:
            cv2.putText(frame, live_text, (30, frame.shape[0] - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
        cv2.putText(frame, f'{cam_fps:.0f} fps', (frame.shape[1] - 130, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 255, 0) if cam_fps >= 24 else (0, 0, 255), 2) # red = slow, mediapipe or the camera cant keep up
        cv2.imshow(f'gesture classifier - {run}', frame)
        key = cv2.waitKey(1) & 0xFF
    if show_timing:
        timing.append((t1 - t0, t2 - t1, t3 - t2, time.perf_counter() - t3))
        if n % 60 == 0:
            ms = np.mean(np.array(timing), 0) * 1000 # mean, not median: draw+show only happens every show_every frames
            print(f'avg ms/frame: camera wait {ms[0]:.1f} | mediapipe {ms[1]:.1f} | model {ms[2]:.1f} | draw+show {ms[3]:.1f} | '
                  f'work {ms[1:].sum():.1f} (budget 33) | {cam_fps:.0f} fps | dropped {dropped} | hand {"yes" if hands else "no"}')
    if key == ord('q'):
        break

running = False
reader_thread.join(timeout=1)
cap.release()
cv2.destroyAllWindows()
landmarker.close()
