import os
import sys
import json
import time
import pickle
import collections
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
run = sys.argv[1] if len(sys.argv) > 1 else 'tcn_aug'

camera = 0 # which camera. the iphone (continuity camera) can show up too, check the size printed at startup
width, height = 1280, 720 # asked of the camera, it may give something else. aspect is read off every frame anyway
mirror = True # flip frames before mediapipe. IPN HandS landmarks came from mirrored (selfie view) video: in the right-handed videos
              # mediapipe says 'Right' 93% of the time, which it only does on mirrored images. raw mac camera frames arent mirrored
fps = 30 # what the models were trained on. the window is resampled to this, so a slower camera still gives a 2s window
threshold = 0.7 # min probability before a prediction counts
hold = 3 # same gesture this many predictions in a row (~0.4s at stride 4) before it shows
cooldown = 1.0 # seconds after a click/throw/zoom before another one can fire, so one gesture isnt reported twice
poses = {1, 2} # pointing is held, not done once: shown for as long as it lasts, no cooldown
show_for = 1.5 # seconds an event label stays on screen

# mediapipe hand model, the same 21 points as data/landmarks_mp_hands. downloaded once
mp_model = 'data/hand_landmarker.task'
mp_url = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task'
if not os.path.exists(mp_model):
    print(f'downloading {mp_url}')
    # certifi's certificates: python.org's mac python doesnt use the system ones and fails the ssl check otherwise
    with urllib.request.urlopen(mp_url, context=ssl.create_default_context(cafile=certifi.where())) as r, open(mp_model, 'wb') as f:
        f.write(r.read())
landmarker = hand_landmarker.HandLandmarker.create_from_options(hand_landmarker.HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=mp_model), running_mode=VisionTaskRunningMode.VIDEO, num_hands=2))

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

buf = collections.deque(maxlen=8 * window) # (time, landmarks [21, 3], is_left, hand found), enough history even at a low fps
recent = collections.deque(maxlen=hold) # last few (class, prob) predictions
event, event_time, last_fire = None, -1e9, -1e9 # what to show, when it was last seen, when the last click/throw/zoom fired
frame_times = collections.deque(maxlen=30)
n, last_ts = 0, -1
live_text = '' # top 3 raw predictions, bottom of the screen

while True:
    ok, frame = cap.read()
    if not ok:
        break
    now = time.monotonic()
    frame_times.append(now)
    if mirror:
        frame = cv2.flip(frame, 1)
    aspect = frame.shape[1] / frame.shape[0]

    # mediapipe wants rgb and strictly increasing timestamps in ms
    ts = max(int(now * 1000), last_ts + 1)
    last_ts = ts
    result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), ts)
    hands = [(np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32), hd[0].category_name == 'Left')
             for lms, hd in zip(result.hand_landmarks, result.handedness)]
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

        # smoothing: same confident gesture `hold` times in a row
        c = recent[0][0]
        if len(recent) == hold and c != 0 and all(r[0] == c and r[1] >= threshold for r in recent):
            if c in poses:
                event, event_time = c, now
            elif now - last_fire > cooldown:
                event, event_time, last_fire = c, now, now
                print(f'{time.strftime("%H:%M:%S")}  {classes[c]}  ({recent[-1][1]:.2f})')

    # draw: hand points, which hand mediapipe thinks it is, the current gesture, the top 3 raw predictions
    for lms, is_left in hands:
        for x, y, _ in lms:
            cv2.circle(frame, (int(x * frame.shape[1]), int(y * frame.shape[0])), 4, (0, 255, 0), -1)
        x0, y0 = int(lms[0, 0] * frame.shape[1]), int(lms[0, 1] * frame.shape[0])
        cv2.putText(frame, 'Left' if is_left else 'Right', (x0, y0 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    if event is not None and now - event_time < (0.3 if event in poses else show_for):
        cv2.putText(frame, classes[event], (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 4)
    if probs is not None:
        top = probs.argsort()[::-1][:3]
        live_text = '  '.join(f'{classes[i]} {probs[i]:.2f}' for i in top)
    if live_text:
        cv2.putText(frame, live_text, (30, frame.shape[0] - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
    cam_fps = (len(frame_times) - 1) / max(frame_times[-1] - frame_times[0], 1e-6)
    cv2.putText(frame, f'{cam_fps:.0f} fps', (frame.shape[1] - 130, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 255, 0) if cam_fps >= 24 else (0, 0, 255), 2) # red = slow, mediapipe or the camera cant keep up

    cv2.imshow(f'gesture classifier - {run}', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
landmarker.close()
