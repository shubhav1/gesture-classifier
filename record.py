import os
import sys
import ssl
import time
import random
import threading
import queue
import urllib.request
import certifi
import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import hand_landmarker
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode
from features import pick_hand
from dataset import classes, save_session

# usage: uv run python record.py [reps]   one session of prompted gestures -> data/own/ (see data/own/README.md)
# the screen says NEXT: <gesture>, then GO: do it once, then a short rest. labels are written automatically
# keys: space = pause/resume, x = redo the last gesture (it gets asked again), q = save and quit (nothing recorded is lost)
reps = int(sys.argv[1]) if len(sys.argv) > 1 else 15 # times each of the 13 gestures gets asked, 15 -> ~15 min

# must match live.py so recordings look like what the model sees live
camera = 0
width, height = 1280, 720
mirror = False # IPN frames arent mirrored, see live.py
mirror_display = True # preview shown like a mirror, the saved landmarks are never flipped
mp_gpu = True # mediapipe on the gpu, falls back to cpu. see live.py
show_every = 2 # refresh the window every 2nd frame so the loop keeps 30fps (cv2.waitKey ~15 ms on macOS). every frame still gets saved

free_secs = 20 # non-gesture block at the start: move around, touch your face, talk. teaches the model what NOT to fire on
ready_secs = 1.2 # NEXT: <gesture> shown, get ready
rest_secs = 0.8 # between gestures
go_secs = {c: 2.0 for c in range(1, len(classes))} # GO window, the gesture has to happen inside it
go_secs.update({1: 2.5, 2: 2.5, 9: 3.0, 10: 3.0, 11: 3.0}) # pointing is held a bit, open twice / double clicks are longer (~69 frames at p90 in IPN)
poses = {1, 2} # pointing: the whole GO window is labeled. everything else gets trimmed to where the hand actually moved
min_detect = 0.5 # GO windows where mediapipe found the hand in less than half the frames get asked again
motion_frac = 0.2 # a frame counts as moving if its speed is over 20% of the fastest frame in that GO window
pad = 4 # frames kept on each side of the detected motion
save_every = 10 # accepted gestures between autosaves

hints = {1: 'index finger up, move it around', 2: 'index + middle up, move them around', 3: 'one quick tap with the index finger',
         4: 'one quick tap with two fingers', 5: 'flick your hand up', 6: 'flick your hand down', 7: 'flick your hand left',
         8: 'flick your hand right', 9: 'open your hand from a fist, twice', 10: 'two quick taps, index finger',
         11: 'two quick taps, two fingers', 12: 'spread fingers apart', 13: 'pinch fingers together'}

session = 'own_' + time.strftime('%Y%m%d_%H%M%S')

mp_model = 'data/hand_landmarker.task'
mp_url = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task'
if not os.path.exists(mp_model):
    print(f'downloading {mp_url}')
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
# the gpu leaks every frame it's given and crashed a session after ~5 min, reopening frees it. see live.py
# reopening loses the hand tracking, so it waits for a moment with no hand in view or a rest / NEXT screen
reopen_every = 300
reopen_max = 900
since_reopen = 0

cap = cv2.VideoCapture(camera, cv2.CAP_AVFOUNDATION)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
cap.set(cv2.CAP_PROP_FPS, 30)
ok, frame = cap.read()
if not ok:
    sys.exit('no frames from the camera. give vs code / terminal camera access in system settings > privacy & security > camera, then restart it')
aspect = frame.shape[1] / frame.shape[0]
print(f'{session}: camera {frame.shape[1]}x{frame.shape[0]}, {reps} reps x {len(hints)} gestures')

# camera read in its own thread so a slow loop doesnt make the camera drop frames, see live.py
frames_q = queue.Queue(maxsize=15)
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

queue = [c for c in hints for _ in range(reps)]
random.shuffle(queue) # random order so the model cant learn anything from what came before
total = len(queue)

frames = [] # per frame: every hand mediapipe found, as (landmarks [21, 3], is_left)
times = []
accepted = [] # (class, first frame, last frame) of each kept gesture, 0-based inclusive

def gesture_span(a, b, c):
    # frames [a, b) were one GO window. returns the (first, last) frames to label, or None if the hand wasnt visible enough
    picked = [pick_hand(frames[i]) for i in range(a, b)]
    found = np.array([p is not None for p in picked])
    if found.mean() < min_detect:
        return None
    if c in poses:
        return a, b - 1
    xy = np.array([p[0][:, :2] if p is not None else np.zeros((21, 2)) for p in picked]) * [aspect, 1]
    palm = np.median(np.linalg.norm(xy[found, 9] - xy[found, 0], axis=-1))
    speed = np.zeros(b - a)
    both = found[1:] & found[:-1]
    speed[1:][both] = np.linalg.norm(xy[1:] - xy[:-1], axis=-1).mean(-1)[both] / palm
    moving = np.where(speed > motion_frac * speed.max())[0]
    if len(moving) == 0:
        return a, b - 1
    s, e = max(a, a + moving[0] - pad), min(b - 1, a + moving[-1] + pad)
    return (s, e) if e - s + 1 >= 8 else (a, b - 1)

def save():
    # every frame not inside a kept gesture is non-gesture (the free block, NEXT, rest, idle parts of GO, redone gestures)
    labels = np.zeros(len(frames), dtype=int)
    for c, s, e in accepted:
        labels[s:e+1] = c
    starts = np.r_[0, np.where(np.diff(labels) != 0)[0] + 1]
    ends = np.r_[starts[1:] - 1, len(labels) - 1]
    rows = [(int(labels[s]), int(s) + 1, int(e) + 1) for s, e in zip(starts, ends)]
    fps = (len(times) - 1) / max(times[-1] - times[0], 1e-6)
    save_session(session, frames, rows, {'aspect': aspect, 'width': frame.shape[1], 'height': frame.shape[0], 'fps': round(fps, 2),
                                         'mirror': mirror, 'camera': camera, 'reps': reps, 'gestures_kept': len(accepted),
                                         'gestures_asked': total, 'created': time.strftime('%Y-%m-%d %H:%M:%S'),
                                         'mediapipe': mp.__version__, 'dropped': dropped})
    print(f'saved {session}: {len(frames)} frames ({len(frames) / 30 / 60:.1f} min), {len(accepted)} gestures, {fps:.1f} fps, {dropped} dropped')

phase, c, phase_end, go_start = 'free', 0, time.monotonic() + free_secs, 0
paused, last_ts, warn = False, -1, ''

while True:
    item = frames_q.get()
    if item is None:
        break
    frame, now = item # capture time
    if mirror:
        frame = cv2.flip(frame, 1)
    ts = max(int(now * 1000), last_ts + 1)
    last_ts = ts
    result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGBA, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGBA)), ts)
    hands = [(np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32), hd[0].category_name == 'Left')
             for lms, hd in zip(result.hand_landmarks, result.handedness)]
    frames.append(hands)
    times.append(now)
    since_reopen += 1
    quiet = not hands or phase in ('rest', 'ready')
    if delegate == BaseOptions.Delegate.GPU and (since_reopen >= reopen_every and quiet or since_reopen >= reopen_max):
        landmarker.close()
        landmarker = make_landmarker(delegate)
        since_reopen = 0

    # step through free -> (ready -> go -> rest) per gesture
    if not paused and now >= phase_end:
        if phase == 'go':
            span = gesture_span(go_start, len(frames), c)
            if span is None:
                queue.insert(0, c)
                warn = 'hand not visible enough, asking again'
            else:
                accepted.append((c, *span))
                warn = ''
                if len(accepted) % save_every == 0:
                    save()
            phase, phase_end = 'rest', now + rest_secs
        elif phase in ('free', 'rest'):
            if not queue:
                break
            c = queue.pop(0)
            phase, phase_end = 'ready', now + ready_secs
        elif phase == 'ready':
            phase, phase_end, go_start = 'go', now + go_secs[c], len(frames)

    # draw, every show_every frames
    key = 255
    if len(frames) % show_every == 0:
        H, W = frame.shape[:2]
        for lms, _ in hands:
            for x, y, _ in lms:
                cv2.circle(frame, (int(x * W), int(y * H)), 4, (0, 255, 0), -1)
        if mirror_display != mirror: # after the dots so they stay on the hand, before the text so it isnt backwards
            frame = cv2.flip(frame, 1)
        if paused:
            cv2.putText(frame, 'PAUSED (space to resume)', (30, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 200, 255), 4)
        elif phase == 'free':
            cv2.putText(frame, f'move naturally, no gestures  {phase_end - now:.0f}s', (30, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3)
            cv2.putText(frame, 'touch your face, talk, rest your hand, wave it around casually', (30, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (220, 220, 220), 2)
        elif phase == 'ready':
            cv2.putText(frame, f'NEXT: {classes[c]}', (30, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 220, 255), 4)
            cv2.putText(frame, hints[c], (30, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (220, 220, 220), 2)
        elif phase == 'go':
            cv2.putText(frame, f'GO: {classes[c]}', (30, 90), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 5)
            frac = (phase_end - now) / go_secs[c]
            cv2.rectangle(frame, (30, 115), (30 + int(400 * frac), 130), (0, 255, 0), -1)
            if not hands:
                cv2.putText(frame, 'no hand!', (30, 175), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
        else:
            cv2.putText(frame, 'rest', (30, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (180, 180, 180), 4)
        if warn:
            cv2.putText(frame, warn, (30, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 140, 255), 2)
        rec_fps = (min(len(times), 30) - 1) / max(times[-1] - times[-min(len(times), 30)], 1e-6)
        cv2.putText(frame, f'{len(accepted)}/{total}  {rec_fps:.0f} fps', (W - 300, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                    (255, 255, 255) if rec_fps >= 27 else (0, 0, 255), 3) # red = recording slower than the 30fps the model learned
        cv2.putText(frame, 'space pause   x redo last   q save + quit', (30, H - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
        cv2.imshow(f'recording {session}', frame)
        key = cv2.waitKey(1) & 0xFF

    # keys
    if key == ord('q'):
        break
    if key == ord(' '):
        paused = not paused
        if paused:
            pause_left = phase_end - now
        else: # resume where it was. a paused GO restarts from NEXT, frames during the pause stay non-gesture
            phase_end = now + pause_left
            if phase == 'go':
                phase, phase_end = 'ready', now + ready_secs
    if key == ord('x') and accepted and phase in ('rest', 'ready') and not paused:
        bad = accepted.pop() # its frames go back to non-gesture
        queue.insert(0, bad[0]) # asked again right after the current one
        warn = f'redoing {classes[bad[0]]}'

running = False
reader_thread.join(timeout=1)
if frames:
    save()
cap.release()
cv2.destroyAllWindows()
landmarker.close()
