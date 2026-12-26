import os
import json
import numpy as np
import torch
from features import window_features, summary_features, pick_hand

# usage: python dataset.py   (prints gesture lengths vs window size and window counts per split)

# IPN HandS (gibranbenitez.github.io/IPN_Hand), zips unzipped straight into data/
root = 'data'
ann_dir = f'{root}/IPN_HandS_annotations/temporal_annotations' # <video>.txt: class_id, start_frame, end_frame (1-based, inclusive)
lm_dir = f'{root}/landmarks_mp_hands' # <video>.json, mediapipe hands output, same model live.py runs
split_dir = f'{root}/IPN_HandS_annotations/splits' # train_list.txt (148 videos) / test_list.txt (52), the official IPN split
cache_dir = 'data/cache' # parsed videos as .npz so the big jsons only get read once
# own recordings (record.py): same <video>.txt + <video>.json formats, names start with own_ so they get found here
own_dir = f'{root}/own'
own_ann_dir = f'{own_dir}/annotations'
own_lm_dir = f'{own_dir}/landmarks'
own_meta_dir = f'{own_dir}/meta' # <video>.json: aspect, fps, mirror, when. IPN videos are all 640x480 so they dont need one

# HandS ids 0-13 are the original IPN Hand classes, 14 (grab) is new in HandS and gets folded into non-gesture
classes = ['non-gesture', 'point 1 finger', 'point 2 fingers', 'click 1 finger', 'click 2 fingers',
           'throw up', 'throw down', 'throw left', 'throw right', 'open twice',
           'double click 1 finger', 'double click 2 fingers', 'zoom in', 'zoom out']
n_classes = len(classes)

window = 64 # frames, ~2s at 30fps. clicks/throws/zooms are only ~25-35 frames (median) but double clicks/open twice run to ~69 at p90, 30 would cut those off
stride = 4 # frames between training windows, neighbors are near duplicates anyway
min_window_frac = 0.6 # a window counts as a gesture if that gesture fills >=60% of it
min_gesture_frac = 0.8 # elif >=80% of a short gesture is inside it (some clicks are shorter than 0.6 * window)
val_frac = 0.2 # fraction of training subjects held out for picking models

# augmentation (train windows only, a fresh random version every time a window is drawn)
aug_rotate = 15 # degrees, max in-plane rotation of the hand + its path
aug_axis_scale = 0.1 # x and y each stretched by up to 10%, like a different camera angle. a uniform scale would do nothing, every feature is divided by palm size
aug_stretch = 0.15 # play the window up to 15% faster or slower, people gesture at different speeds
aug_shift = 2 # frames, fills in the windows between the stride-4 starts
aug_drop_runs = 2 # up to this many fake mediapipe dropouts per window (hand marked missing, filled from the last frame like a real miss)
aug_drop_len = (2, 8) # frames per dropout. kept short so a ~25 frame click doesnt lose the frames that matter
aug_noise = 0.01 # per-frame landmark jitter, as a fraction of palm size. 0.02 was as big as the typical finger motion in a click window and drowned it out
ipn_aspect = 640/480 # IPN HandS videos are 640x480. own recordings store theirs in own_meta_dir (macbook camera = 16/9)

def is_own(name):
    return name.startswith('own_')

def video_aspect(name):
    # width / height of the frames mediapipe saw, passed to window_features. augment also rotates in these square units
    if is_own(name):
        with open(f'{own_meta_dir}/{name}.json') as f:
            return json.load(f)['aspect']
    return ipn_aspect

def own_sessions():
    return sorted(os.path.splitext(f)[0] for f in os.listdir(own_ann_dir) if f.endswith('.txt')) if os.path.isdir(own_ann_dir) else []

def save_session(name, frames, rows, meta):
    # writes an own recording in the IPN formats so everything below reads it like any other video
    # frames: per frame, list of (landmarks [21, 3], is_left) for every hand mediapipe found
    # rows: (class_id, start, end) segments, 1-based inclusive, covering every frame. meta: dict, needs 'aspect'
    for d in (own_ann_dir, own_lm_dir, own_meta_dir):
        os.makedirs(d, exist_ok=True)
    with open(f'{own_ann_dir}/{name}.txt', 'w') as f:
        f.write('label_id, start_frame, end_frame\n')
        f.writelines(f'{c}, {s}, {e}\n' for c, s, e in rows)
    with open(f'{own_lm_dir}/{name}.json', 'w') as f:
        json.dump({f'{name}_{i+1:06d}.jpg': {'hand_landmarks': [
            {'handedness': 'Left' if left else 'Right', 'landmarks': {str(j): [round(float(v), 5) for v in p] for j, p in enumerate(lm)}}
            for lm, left in hands]} for i, hands in enumerate(frames)}, f)
    with open(f'{own_meta_dir}/{name}.json', 'w') as f:
        json.dump(meta, f, indent=2)
    if os.path.exists(f'{cache_dir}/{name}.npz'): # re-saved session, drop the stale cache
        os.remove(f'{cache_dir}/{name}.npz')

def load_labels(name):
    # per-frame class id, plus which segment (row of the annotation file) each frame belongs to
    rows = []
    with open(f'{own_ann_dir if is_own(name) else ann_dir}/{name}.txt') as f:
        for line in f:
            parts = line.replace(',', ' ').split()
            if len(parts) == 3 and parts[0].isdigit(): # skips the header
                rows.append([int(p) for p in parts])
    T = max(r[2] for r in rows)
    labels = np.zeros(T, dtype=np.int64)
    seg = np.zeros(T, dtype=np.int64)
    for i, (c, start, end) in enumerate(rows):
        labels[start-1:end] = c if c < n_classes else 0
        seg[start-1:end] = i
    return labels, seg

def load_landmarks(name, T):
    # json maps '<video>_000123.jpg' -> {'hand_landmarks': [{'handedness': 'Left'/'Right', 'landmarks': {'0': [x, y, z], ...}}]}
    with open(f'{own_lm_dir if is_own(name) else lm_dir}/{name}.json') as f:
        frames = json.load(f)
    lm = np.zeros((T, 21, 3), dtype=np.float32)
    is_left = np.zeros(T, dtype=bool)
    mask = np.zeros(T, dtype=bool)
    for fname, frame in frames.items():
        i = int(os.path.splitext(fname)[0].rsplit('_', 1)[1]) - 1 # frame numbers are 1-based
        if i >= T:
            continue
        hands = [(np.array([h['landmarks'][str(j)] for j in range(21)], dtype=np.float32), h['handedness'] == 'Left')
                 for h in frame.get('hand_landmarks') or []]
        hand = pick_hand(hands)
        if hand is not None:
            lm[i], is_left[i] = hand
            mask[i] = True
    return lm, is_left, mask

def load_video(name):
    path = f'{cache_dir}/{name}.npz'
    if not os.path.exists(path):
        labels, seg = load_labels(name)
        lm, is_left, mask = load_landmarks(name, len(labels))
        os.makedirs(cache_dir, exist_ok=True)
        np.savez(path, lm=lm, is_left=is_left, mask=mask, labels=labels, seg=seg)
    d = np.load(path)
    return d['lm'], d['is_left'], d['mask'], d['labels'], d['seg']

def read_list(fname):
    with open(f'{split_dir}/{fname}') as f:
        return [os.path.splitext(line.split()[0])[0] for line in f if line.strip()]

def subject_of(name):
    # each subject recorded 4 videos that only differ in the #number, e.g. 1CM1_1_R_#217 .. #220
    return name.rsplit('_#', 1)[0]

def get_splits(seed=1337):
    train = read_list('train_list.txt')
    test = read_list('test_list.txt')
    subjects = sorted(set(subject_of(v) for v in train))
    # 50 subjects with 4 videos each, so 148 train videos should be ~37 subjects. anything else means subject_of is wrong
    if not 30 <= len(subjects) <= 40:
        raise ValueError(f'got {len(subjects)} train subjects from names like {train[0]}, fix subject_of()')
    assert not set(subjects) & set(subject_of(v) for v in test), 'a subject is in both train and test'
    rng = np.random.default_rng(seed)
    val_subjects = set(rng.choice(subjects, size=round(val_frac * len(subjects)), replace=False))
    return {
        'train': [v for v in train if subject_of(v) not in val_subjects],
        'val': [v for v in train if subject_of(v) in val_subjects],
        'test': test,
    }

def window_label(labels, seg, seg_lens, start):
    # the gesture with the most frames in the window wins, if it passes either threshold. otherwise non-gesture
    s = seg[start:start+window]
    best, best_n = 0, 0
    for i, n in zip(*np.unique(s, return_counts=True)):
        c = labels[start + np.argmax(s == i)]
        if c != 0 and n > best_n and (n >= min_window_frac * window or n >= min_gesture_frac * seg_lens[i]):
            best, best_n = c, n
    return best

def augment(lm, is_left, mask, start, aspect):
    # takes the whole video, returns one randomly warped window of `window` frames
    # time: resample a slightly longer/shorter, slightly shifted span down to window frames (nearest frame, so masks stay true/false)
    span = window * np.random.uniform(1 - aug_stretch, 1 + aug_stretch)
    center = start + window / 2 + np.random.randint(-aug_shift, aug_shift + 1)
    idx = np.round(center - span / 2 + np.arange(window) * span / window).astype(int).clip(0, len(lm) - 1)
    lm, is_left, mask = lm[idx].copy(), is_left[idx], mask[idx]
    if not mask.any():
        return lm, is_left, mask

    # space: rotate + stretch each axis around the mean wrist position, then jitter every point
    xy = lm[:, :, :2] * [aspect, 1]
    c = xy[mask, 0].mean(0)
    a = np.deg2rad(np.random.uniform(-aug_rotate, aug_rotate))
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    xy = ((xy - c) @ R.T) * np.random.uniform(1 - aug_axis_scale, 1 + aug_axis_scale, 2) + c
    palm = np.median(np.linalg.norm(xy[mask, 9] - xy[mask, 0], axis=-1))
    xy += np.random.normal(0, aug_noise * palm, xy.shape)
    lm[:, :, :2] = xy / [aspect, 1]

    # dropouts: pretend mediapipe lost the hand for a few short stretches
    for _ in range(np.random.randint(aug_drop_runs + 1)):
        n = np.random.randint(aug_drop_len[0], aug_drop_len[1] + 1)
        s = np.random.randint(0, window - n + 1)
        mask[s:s+n] = False
    return lm, is_left, mask

class GestureWindows(torch.utils.data.Dataset):
    def __init__(self, videos, stride=stride, augment=False):
        self.augment = augment
        self.videos = [load_video(v) for v in videos]
        self.aspects = [video_aspect(v) for v in videos]
        self.index = [] # (video, start frame) for every window
        labels = []
        for vi, (_, _, _, lab, seg) in enumerate(self.videos):
            seg_lens = np.bincount(seg)
            for start in range(0, len(lab) - window + 1, stride):
                self.index.append((vi, start))
                labels.append(window_label(lab, seg, seg_lens, start))
        self.labels = np.array(labels, dtype=np.int64)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        vi, start = self.index[i]
        lm, is_left, mask, _, _ = self.videos[vi]
        aspect = self.aspects[vi]
        if self.augment:
            return torch.from_numpy(window_features(*augment(lm, is_left, mask, start, aspect), aspect)), self.labels[i]
        sl = slice(start, start + window)
        return torch.from_numpy(window_features(lm[sl], is_left[sl], mask[sl], aspect)), self.labels[i]

    def class_weights(self):
        # inverse frequency for the loss. pointing and non-gesture have ~5x the clips of everything else
        counts = np.bincount(self.labels, minlength=n_classes)
        return torch.tensor(counts.sum() / (n_classes * np.maximum(counts, 1)), dtype=torch.float32)

    def summary_arrays(self):
        # every window as one flat vector, for the classical baselines
        X = np.stack([summary_features(self[i][0].numpy()) for i in range(len(self))])
        return X, self.labels

if __name__ == '__main__':
    splits = get_splits()
    print(', '.join(f'{k}: {len(v)} videos' for k, v in splits.items()))

    # how long each gesture actually is vs the window
    lengths = [[] for _ in range(n_classes)]
    detected = []
    for v in splits['train'] + splits['val']:
        _, _, mask, labels, seg = load_video(v)
        detected.append(mask.mean())
        for i, n in zip(*np.unique(seg, return_counts=True)):
            lengths[labels[np.argmax(seg == i)]].append(n)
    print(f'hand detected in {np.mean(detected):.1%} of frames')
    print(f'window = {window} frames')
    for c, name in enumerate(classes):
        L = np.array(lengths[c])
        if len(L):
            print(f'{name:24s} n {len(L):5d}  median {np.median(L):4.0f}  p10 {np.percentile(L, 10):4.0f}  p90 {np.percentile(L, 90):4.0f}  fits in window {np.mean(L <= window):.0%}')

    for split, videos in splits.items():
        ds = GestureWindows(videos)
        counts = np.bincount(ds.labels, minlength=n_classes)
        print(f'{split}: {len(ds):,} windows, ' + ', '.join(f'{c}:{n}' for c, n in enumerate(counts)))
