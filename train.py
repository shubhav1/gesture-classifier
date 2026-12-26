import os
import sys
import json
import time
import pickle
import inspect
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, confusion_matrix
import dataset
from dataset import get_splits, GestureWindows, classes, n_classes, window
from features import summary_features, n_features
import models

# usage: python train.py <model> [--aug]   model = logreg, lgbm, tcn, gru
# trains on the train subjects, keeps the best epoch by val macro-F1, writes runs/<model>/ (runs/<model>_aug/ with --aug). test stays untouched until compare.py
name = sys.argv[1]
augment = '--aug' in sys.argv # random warps on the train windows (settings in dataset.py), val is never augmented

# hyperparameters (deep models only)
epochs = 25
batch_size = 256
learning_rate = 1e-3
weight_decay = 1e-2
norm_samples = 5000 # training windows used to get the feature mean/std
latency_cap_ms = 10 # from the plan: anything slower than this per window on cpu cant win

torch.manual_seed(1337)
np.random.seed(1337)
if torch.backends.mps.is_available():
    device = 'mps'
    print('using MPS')
else:
    device = 'cpu'
    print('using CPU')

out_dir = f'runs/{name}_aug' if augment else f'runs/{name}'
os.makedirs(out_dir, exist_ok=True)

splits = get_splits()
train_ds = GestureWindows(splits['train'], augment=augment)
val_ds = GestureWindows(splits['val'])
print(f'{name}: {len(train_ds):,} train windows ({len(splits["train"])} videos), {len(val_ds):,} val windows ({len(splits["val"])} videos)')

def evaluate(probs, y):
    pred = probs.argmax(1)
    labels = list(range(n_classes))
    return {
        'macro_f1': float(f1_score(y, pred, average='macro', labels=labels, zero_division=0)),
        'per_class_f1': dict(zip(classes, f1_score(y, pred, average=None, labels=labels, zero_division=0).round(4).tolist())),
        'nongesture_fp_rate': float((pred[y == 0] != 0).mean()), # real non-gesture called a gesture, ie false triggers live
        'confusion': confusion_matrix(y, pred, labels=labels).tolist(),
    }

def latency_ms(predict_one, x):
    # median time to classify one window on cpu, which is what live.py does every few frames
    for _ in range(10):
        predict_one(x)
    times = []
    for _ in range(200):
        t0 = time.perf_counter()
        predict_one(x)
        times.append(time.perf_counter() - t0)
    return float(np.median(times) * 1000)

x_one = train_ds[0][0].numpy() # any window works for timing
t_train = time.perf_counter()
meta = {'model': name, 'window': window, 'train_windows': len(train_ds), 'val_windows': len(val_ds), 'val_videos': splits['val'], 'augment': augment}
if augment:
    meta['aug'] = {k: getattr(dataset, k) for k in ['aug_rotate', 'aug_axis_scale', 'aug_stretch', 'aug_shift', 'aug_drop_runs', 'aug_drop_len', 'aug_noise']}

if name in ('logreg', 'lgbm'):
    X_train, y_train = train_ds.summary_arrays()
    X_val, y_val = val_ds.summary_arrays()
    if name == 'logreg':
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import LogisticRegression
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight='balanced'))
    else:
        from lightgbm import LGBMClassifier
        model = LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=31, class_weight='balanced', verbose=-1)
    model.fit(X_train, y_train)
    metrics = evaluate(model.predict_proba(X_val), y_val)
    lat = latency_ms(lambda x: model.predict_proba(summary_features(x)[None]), x_one) # includes squashing the window
    with open(f'{out_dir}/model.pkl', 'wb') as f:
        pickle.dump(model, f)

else:
    model = models.models[name]()
    # constructor args (hidden, levels, dropout...) so the checkpoint can be rebuilt even if the defaults in models.py change
    meta['model_args'] = {k: p.default for k, p in inspect.signature(models.models[name]).parameters.items()}
    meta['n_features'] = n_features
    # feature mean/std from a sample of training windows, stored in the model's Standardize buffers
    idx = np.random.choice(len(train_ds), min(norm_samples, len(train_ds)), replace=False)
    sample = torch.stack([train_ds[i][0] for i in idx]).reshape(-1, n_features)
    model.norm.mu.copy_(sample.mean(0))
    model.norm.sd.copy_(sample.std(0).clamp(min=1e-4)) # mask channel can be all 1s in a sample, dont divide by 0
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'{n_params:,} params')

    weights = train_ds.class_weights().to(device) # pointing + non-gesture would swamp the loss otherwise
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=1024)

    def predict(loader):
        model.eval()
        probs = []
        with torch.no_grad():
            for x, _ in loader:
                probs.append(F.softmax(model(x.to(device)), -1).cpu())
        model.train()
        return torch.cat(probs).numpy()

    best, best_epoch, history = -1, -1, []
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
        print(f'epoch {epoch}: loss {total / len(train_loader):.4f}, val macro-F1 {m["macro_f1"]:.4f}, non-gesture fp {m["nongesture_fp_rate"]:.1%}, {time.perf_counter() - t0:.0f}s')
        if m['macro_f1'] > best:
            best, best_epoch, metrics = m['macro_f1'], epoch, m
            torch.save(model.state_dict(), f'{out_dir}/best.pt')

    model.load_state_dict(torch.load(f'{out_dir}/best.pt'))
    model.cpu().eval()
    with torch.no_grad():
        lat = latency_ms(lambda x: model(torch.from_numpy(x)[None]), x_one)
    meta.update({'params': n_params, 'epochs': epochs, 'best_epoch': best_epoch, 'batch_size': batch_size,
                 'learning_rate': learning_rate, 'weight_decay': weight_decay, 'history': history})

meta.update({'val': metrics, 'latency_ms': lat, 'under_latency_cap': lat <= latency_cap_ms,
             'train_seconds': time.perf_counter() - t_train, 'torch': torch.__version__})
with open(f'{out_dir}/meta.json', 'w') as f:
    json.dump(meta, f, indent=2)
print(f'done: val macro-F1 {metrics["macro_f1"]:.4f}, non-gesture fp {metrics["nongesture_fp_rate"]:.1%}, {lat:.2f} ms/window on cpu')
