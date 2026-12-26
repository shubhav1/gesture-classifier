import numpy as np

# landmark -> feature code shared by dataset.py (training) and live.py (webcam) so both see exactly the same inputs
# per frame: 20 wrist-relative shape points (x, y), wrist trajectory (x, y), velocities of both, hand-detected mask
n_features = 40 + 2 + 40 + 2 + 1

def pick_hand(hands):
    # hands: list of (landmarks [21, 3], is_left) for every hand mediapipe found (0-2)
    # keeps the highest one in frame (smallest mean y), the gesturing hand is raised and the resting one usually isnt
    if len(hands) == 0:
        return None
    return min(hands, key=lambda h: h[0][:, 1].mean())

def fill_missing(a, mask):
    # copy the last detected frame into frames where mediapipe lost the hand (next detected one for a leading gap)
    # the mask channel still tells the model which frames were filled in
    idx = np.where(mask, np.arange(len(mask)), -1)
    np.maximum.accumulate(idx, out=idx)
    idx[idx < 0] = np.argmax(mask)
    return a[idx]

def window_features(lm, is_left, mask, aspect):
    # lm: [T, 21, 3] mediapipe coords normalized to 0-1, is_left: [T] bool, mask: [T] bool (hand found that frame)
    # aspect: width / height of the frames mediapipe saw. no default on purpose, a wrong one silently squashes every x distance
    # IPN HandS = 640/480, macbook pro facetime camera = 1920/1080. live.py should take it from frame.shape, not hardcode it
    # T frames should be 30fps apart, velocities are per frame. returns [T, n_features] float32
    T = len(lm)
    if not mask.any():
        return np.zeros((T, n_features), dtype=np.float32)
    lm = fill_missing(lm, mask)[:, :, :2].astype(np.float32) # drop z, its mediapipe's guessed depth and wasnt hand-checked in IPN HandS
    is_left = fill_missing(is_left, mask)
    lm[:, :, 0] *= aspect # x is normalized by width and y by height, this makes one unit the same distance on both axes

    wrist = lm[:, 0]
    # hand size = wrist to middle finger knuckle, median over the window so one bad frame doesnt rescale everything
    palm = max(np.median(np.linalg.norm(lm[mask, 9] - lm[mask, 0], axis=-1)), 1e-3)

    shape = (lm[:, 1:] - wrist[:, None]) / palm # [T, 20, 2], the wrist itself would always be 0 so its dropped
    # mirror left hands onto a right hand so both look the same to the model.
    # only the shape gets mirrored: a left hand throwing left still moves left, flipping the trajectory would make it throw right
    shape[is_left, :, 0] *= -1
    shape = shape.reshape(T, 40)
    traj = (wrist - wrist[0]) / palm # where the wrist went since the window started. swipes/throws are almost all this

    shape_vel = np.diff(shape, axis=0, prepend=shape[:1])
    traj_vel = np.diff(traj, axis=0, prepend=traj[:1])
    return np.concatenate([shape, traj, shape_vel, traj_vel, mask[:, None]], axis=1).astype(np.float32)

def summary_features(x):
    # logreg/lightgbm cant read a sequence, so squash [..., T, n_features] windows into one vector each
    # net displacement (last - first frame) is the only part that keeps any sense of order
    return np.concatenate([x.mean(-2), x.std(-2), x.min(-2), x.max(-2), x[..., -1, :] - x[..., 0, :]], axis=-1)
