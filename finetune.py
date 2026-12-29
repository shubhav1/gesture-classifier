import os
import sys
import json
import time
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, confusion_matrix
import dataset
from dataset import get_splits, GestureWindows, own_sessions, classes, n_classes, window
import models

# usage: uv run python finetune.py [base]   base = a run in runs/, default tcn_aug (the chosen model)
# supervised fine-tuning: starts from the base model's weights and keeps training on own recordings mixed with IPN,
# so it adapts to you without forgetting everyone else. writes runs/<base>_ft/, run it live with: live.py <base>_ft
base = sys.argv[1] if len(sys.argv) > 1 else 'tcn_aug'

# own sessions never trained on, scored before and after to see if fine-tuning helped. every other own session is trained on
test_sessions = ['own_20261228_183022', 'own_20261228_203315', 'own_20261228_203713'] # the first 3, recorded on a different occasion

# hyperparameters
epochs = 10
steps_per_epoch = 300 # batches per epoch. the data is a weighted mix of two sets, so an epoch is a fixed number of batches
batch_size = 256
learning_rate = 1e-4 # 10x lower than train.py: nudge the trained model, dont relearn it
weight_decay = 1e-2
own_frac = 0.5 # share of every batch from own recordings, the rest IPN train. own is ~5% of the windows, so it's oversampled

torch.manual_seed(1337)
np.random.seed(1337)
device = 'cpu'
if torch.backends.mps.is_available():
    try: # torch 2.13+ says mps is available on macOS 14 but its gpu code needs macOS 15, so actually try it
        (torch.ones(2, device='mps') - 1).cpu()
        device = 'mps'
    except RuntimeError:
        print('mps doesnt work with this torch on this macOS, using cpu')
out_dir = f'runs/{base}_ft'
os.makedirs(out_dir, exist_ok=True)

# data
own_train = [s for s in own_sessions() if s not in test_sessions]
missing = [s for s in test_sessions if s not in own_sessions()]
if missing or not own_train:
    sys.exit(f'need the test sessions in data/own/ and at least one more to train on. missing: {missing}, train: {own_train}')
splits = get_splits()
ipn_ds = GestureWindows(splits['train'], augment=True)
own_ds = GestureWindows(own_train, augment=True)
val_ds = GestureWindows(splits['val']) # IPN people held out of training, checks it didnt forget them
test_ds = GestureWindows(test_sessions) # you, never trained on
print(f'{base} -> {out_dir} on {device}: {len(own_ds):,} own windows ({len(own_train)} sessions) + {len(ipn_ds):,} IPN, '
      f'{len(test_ds):,} own test windows, {len(val_ds):,} IPN val windows')

# every batch is own_frac own windows (drawn with replacement), the rest IPN
train_ds = torch.utils.data.ConcatDataset([own_ds, ipn_ds])
draw = np.r_[np.full(len(own_ds), own_frac / len(own_ds)), np.full(len(ipn_ds), (1 - own_frac) / len(ipn_ds))]
sampler = torch.utils.data.WeightedRandomSampler(draw, steps_per_epoch * batch_size, replacement=True)
train_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, sampler=sampler, drop_last=True)
val_loader = torch.utils.data.DataLoader(val_ds, batch_size=1024)
test_loader = torch.utils.data.DataLoader(test_ds, batch_size=1024)

# class weights for the loss: the same ones the base model was trained with (IPN train). own sessions are ~70% non-gesture,
# so weights from the mix made non-gesture cheap to get wrong and false triggers jumped from 22% to 40% in a test run
weights = ipn_ds.class_weights().to(device)

# the base model, rebuilt from what train.py saved. its feature mean/std (Standardize buffers) are kept as they are
base_meta = json.load(open(f'runs/{base}/meta.json'))
model = models.models[base_meta['model']](**base_meta['model_args'])
model.load_state_dict(torch.load(f'runs/{base}/best.pt', map_location='cpu'))
model.to(device)

def train_mode():
    # batchnorm keeps the base model's running mean/var, only the weights adapt. letting it update them on the own+IPN mix
    # (no weight changes at all) dropped own test 0.589 -> 0.553 and pushed false triggers 22% -> 33% in a test
    model.train()
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm1d):
            m.eval()

def predict(loader):
    model.eval()
    probs = []
    with torch.no_grad():
        for x, _ in loader:
            probs.append(F.softmax(model(x.to(device)), -1).cpu())
    train_mode()
    return torch.cat(probs).numpy()

def evaluate(probs, y):
    pred = probs.argmax(1)
    labels = list(range(n_classes))
    return {
        'macro_f1': float(f1_score(y, pred, average='macro', labels=labels, zero_division=0)),
        'per_class_f1': dict(zip(classes, f1_score(y, pred, average=None, labels=labels, zero_division=0).round(4).tolist())),
        'nongesture_fp_rate': float((pred[y == 0] != 0).mean()), # idle called a gesture, false triggers live
        'missed_rate': float((pred[y != 0] == 0).mean()), # a gesture called non-gesture
        'confusion': confusion_matrix(y, pred, labels=labels).tolist(),
    }

def show(tag, m):
    return f'{tag} macro-F1 {m["macro_f1"]:.3f} (fp {m["nongesture_fp_rate"]:.1%}, missed {m["missed_rate"]:.1%})'

test_before = evaluate(predict(test_loader), test_ds.labels)
val_before = evaluate(predict(val_loader), val_ds.labels)
print(f'before: {show("own test", test_before)} | {show("IPN val", val_before)}')

# train. no own validation set to pick an epoch with (the test sessions are only for scoring), so it runs a fixed
# schedule and keeps the last epoch. IPN val is printed each epoch to catch it forgetting
train_mode()
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
history = []
t_train = time.perf_counter()
for epoch in range(epochs):
    t0 = time.perf_counter()
    total = 0
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        loss = F.cross_entropy(model(x), y, weight=weights)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total += loss.item()
    scheduler.step()
    m = evaluate(predict(val_loader), val_ds.labels)
    history.append({'epoch': epoch, 'loss': total / len(train_loader), 'val_macro_f1': m['macro_f1'], 'nongesture_fp_rate': m['nongesture_fp_rate']})
    print(f'epoch {epoch}: loss {total / len(train_loader):.4f}, {show("IPN val", m)}, {time.perf_counter() - t0:.0f}s')

torch.save(model.state_dict(), f'{out_dir}/best.pt') # named best.pt so live.py loads it like any other run
test_after = evaluate(predict(test_loader), test_ds.labels)
val_after = m

meta = {'model': base_meta['model'], 'model_args': base_meta['model_args'], 'n_features': base_meta['n_features'], 'window': window,
        'base': base, 'own_train': own_train, 'own_test_sessions': test_sessions, 'own_train_windows': len(own_ds), 'ipn_train_windows': len(ipn_ds),
        'augment': True, 'aug': {k: getattr(dataset, k) for k in ['aug_rotate', 'aug_axis_scale', 'aug_stretch', 'aug_shift', 'aug_drop_runs', 'aug_drop_len', 'aug_noise']},
        'epochs': epochs, 'steps_per_epoch': steps_per_epoch, 'batch_size': batch_size, 'learning_rate': learning_rate,
        'weight_decay': weight_decay, 'own_frac': own_frac, 'history': history, 'train_seconds': time.perf_counter() - t_train,
        'val': val_after, 'val_before': val_before, 'own_test': test_after, 'own_test_before': test_before, 'torch': torch.__version__}
with open(f'{out_dir}/meta.json', 'w') as f:
    json.dump(meta, f, indent=2)

print(f'\nbefore: {show("own test", test_before)} | {show("IPN val", val_before)}')
print(f'after:  {show("own test", test_after)} | {show("IPN val", val_after)}')
print(f'{"":24s} before  after')
for c in classes:
    print(f'{c:24s} {test_before["per_class_f1"][c]:6.2f} {test_after["per_class_f1"][c]:6.2f}')
