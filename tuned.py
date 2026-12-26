"""Tuned hybrid (standalone): HOG+SVM, frozen MobileNet+head, MobileNet+SVM.
Install: python -m pip install -U medmnist torch torchvision scikit-learn scikit-image pillow
Run: python compare_experiments.py
Smaller download: python compare_experiments.py --size 28
"""
import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import models
from medmnist import PathMNIST
from PIL import Image
from skimage.feature import hog
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from sklearn.preprocessing import Normalizer
from sklearn.base import clone
import hashlib
import json
import time
import joblib
import sklearn
import torchvision


class ImageDataset(Dataset):
    def __init__(self, images, transform):
        self.images = images
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        return self.transform(Image.fromarray(self.images[index]))


def load_data(root, size):
    root.mkdir(parents=True, exist_ok=True)
    filename = 'pathmnist.npz' if size == 28 else f'pathmnist_{size}.npz'
    try:
        # download=True verifies the cached archive and downloads if needed.
        train = PathMNIST(root=str(root), split='train', size=size, download=True)
        val = PathMNIST(root=str(root), split='val', size=size, download=False)
        test = PathMNIST(root=str(root), split='test', size=size, download=False)
    except Exception as exc:
        raise RuntimeError(
            f'Could not load real PathMNIST from {root / filename}. '
            'If this file is incomplete, move it out of the data folder and rerun. '
            'No synthetic data will be used.'
        ) from exc
    # MedMNIST exposes images as .imgs (not .images).
    return [(d.imgs, d.labels.reshape(-1).astype(np.int64)) for d in (train, val, test)]


def subset(images, labels, count, seed):
    if count <= 0 or count >= len(labels):
        return images, labels
    indices, _ = train_test_split(
        np.arange(len(labels)), train_size=count, stratify=labels, random_state=seed
    )
    return images[indices], labels[indices]


def hog_features(images):
    return np.asarray([
        hog(np.asarray(Image.fromarray(im).resize((64, 64))).mean(axis=2) / 255.0,
            orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2))
        for im in images
    ], dtype=np.float32)


def extract_features(images, backbone, preprocess, device, batch_size):
    loader = DataLoader(ImageDataset(images, preprocess), batch_size=batch_size,
                        shuffle=False, num_workers=0)
    result = []
    backbone.eval()
    with torch.inference_mode():
        for i, batch in enumerate(loader):
            features = backbone.features(batch.to(device)).mean(dim=(2, 3))
            result.append(features.cpu().numpy())
            if (i + 1) % 50 == 0:
                print(f'  Extracted {min((i + 1) * batch_size, len(images))}/{len(images)}', flush=True)
    return np.concatenate(result)


def report(name, val_y, val_pred, test_y, test_pred):
    print(f'\n{name}')
    print(f'Validation accuracy: {accuracy_score(val_y, val_pred):.4f}')
    print(f'Test accuracy:       {accuracy_score(test_y, test_pred):.4f}')
    print(classification_report(test_y, test_pred, labels=list(range(9)),
                                digits=4, zero_division=0))


def train_head(features, labels, val_features, val_labels, device, epochs, batch_size):
    # The feature extractor stays frozen in eval mode. Training the head on
    # cached features is equivalent to recomputing these fixed features each epoch.
    head = nn.Sequential(nn.Dropout(0.2), nn.Linear(features.shape[1], 9)).to(device)
    loader = DataLoader(TensorDataset(torch.from_numpy(features), torch.from_numpy(labels)),
                        batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(head.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    best_accuracy = -1.0
    best_state = None
    for epoch in range(epochs):
        head.train()
        total_loss = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(head(x), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)
        predictions = predict_head(head, val_features, device, batch_size)
        accuracy = accuracy_score(val_labels, predictions)
        print(f'Epoch {epoch + 1}/{epochs}: loss={total_loss / len(labels):.4f}, val={accuracy:.4f}')
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_state = copy.deepcopy(head.state_dict())
    head.load_state_dict(best_state)
    return head


def predict_head(head, features, device, batch_size):
    head.eval()
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(features), batch_size):
            batch = torch.from_numpy(features[start:start + batch_size]).to(device)
            predictions.append(head(batch).argmax(1).cpu().numpy())
    return np.concatenate(predictions)


def cached_features(images, split, backbone, preprocess, device, args):
    key = hashlib.sha256()
    key.update(b'pathmnist-mobilenet-v2-fixed-v1')
    key.update(str((images.shape, images.dtype, args.tta, torch.__version__,
                    torchvision.__version__, repr(preprocess))).encode())
    key.update(np.ascontiguousarray(images).data)
    path = args.cache_dir / f'{split}_{key.hexdigest()[:24]}.npy'
    if path.exists():
        print(f'Reusing cached {split} features', flush=True)
        return np.load(path, allow_pickle=False)
    # Average rotation features; no test/validation labels enter extraction.
    turns = range(4) if args.tta else [0]
    result = None
    for turn in turns:
        print(f'Extracting {split}, rotation={turn * 90}', flush=True)
        x = np.ascontiguousarray(np.rot90(images, turn, axes=(1, 2)))
        f = extract_features(x, backbone, preprocess, device, args.batch_size)
        result = f if result is None else result + f
    result /= len(turns)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp.npy')
    np.save(temporary, result)
    temporary.replace(path)
    return result


def build_svm(spec, x):
    mode, kernel, c, gamma_factor = spec
    transform = {'raw': None, 'l2': Normalizer(), 'standard': StandardScaler()}[mode]
    z = x if transform is None else transform.fit_transform(x)
    if kernel == 'linear':
        classifier = LinearSVC(C=c, dual=False, max_iter=20000, random_state=42)
    else:
        # Search gamma relative to sklearn's scale formula for each representation.
        variance = float(z.var())
        gamma = gamma_factor / (z.shape[1] * variance) if variance > 0 else 1.0
        classifier = SVC(C=c, gamma=gamma, kernel='rbf', cache_size=512)
    if transform is None:
        return make_pipeline(classifier)
    return make_pipeline(clone(transform), classifier)


def tune(train_f, train_y, val_f, val_y, args):
    # Screen candidates on a stratified training subset, then refit finalists
    # using the entire selected training set. All scoring uses validation only.
    small_f, small_y = subset(train_f, train_y, args.screen_limit, 42)
    specs = []
    for mode in ['raw', 'l2', 'standard']:
        linear_cs = [0.01] if mode == 'standard' else [0.01, 0.1, 1.0, 10.0]
        for c in linear_cs:
            specs.append((mode, 'linear', c, None))
        for c in [1.0, 10.0, 100.0]:
            for factor in [0.1, 1.0, 10.0]:
                specs.append((mode, 'rbf', c, factor))
    log = []
    scores = []
    for i, spec in enumerate(specs):
        start = time.monotonic()
        estimator = build_svm(spec, small_f)
        estimator.fit(small_f, small_y)
        accuracy = accuracy_score(val_y, estimator.predict(val_f))
        scores.append((accuracy, spec))
        log.append({'stage': 'screen', 'spec': spec, 'val_accuracy': accuracy})
        print(f'Screen {i+1}/{len(specs)} {spec}: val={accuracy:.4f} '
              f'({time.monotonic()-start:.1f}s)', flush=True)
    finalists = [spec for _, spec in sorted(scores, key=lambda item: item[0], reverse=True)[:args.finalists]]
    # Always retain the strongest screened linear candidate for comparison.
    best_linear = max((item for item in scores if item[1][1] == 'linear'), key=lambda item: item[0])[1]
    if best_linear not in finalists:
        finalists.append(best_linear)
    best_model, best_spec, best_score = None, None, -1.0
    for spec in finalists:
        estimator = build_svm(spec, train_f)
        estimator.fit(train_f, train_y)
        score = accuracy_score(val_y, estimator.predict(val_f))
        log.append({'stage': 'full', 'spec': spec, 'val_accuracy': score})
        print(f'Full training {spec}: val={score:.4f}', flush=True)
        if score > best_score:
            best_model, best_spec, best_score = estimator, spec, score
    return best_model, best_spec, best_score, log


def main():
    parser = argparse.ArgumentParser(description='Tune frozen MobileNet + SVM using validation only.')
    parser.add_argument('--size', type=int, default=64, choices=[28, 64, 128, 224])
    parser.add_argument('--data-dir', type=Path, default=Path(__file__).resolve().parent / 'data')
    parser.add_argument('--cache-dir', type=Path, default=Path(__file__).resolve().parent / 'feature_cache')
    parser.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parent / 'hybrid_results')
    parser.add_argument('--train-limit', type=int, default=5000, help='Keep 5000 for a controlled comparison; 0 uses all.')
    parser.add_argument('--screen-limit', type=int, default=1500)
    parser.add_argument('--finalists', type=int, default=6)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--tta', action='store_true', help='Average four rotation feature vectors (about 4x extraction cost).')
    parser.add_argument('--evaluate-test', action='store_true', help='Evaluate chosen models on test after validation tuning.')
    args = parser.parse_args()
    if min(args.screen_limit, args.finalists, args.batch_size, args.epochs) < 1 or args.train_limit < 0:
        parser.error('limits, finalists, batch-size and epochs must be positive; train-limit may be 0')
    np.random.seed(42)
    torch.manual_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    print(f'Using {device}. SVM fitting itself runs on CPU.', flush=True)
    (train_x, train_y), (val_x, val_y), (test_x, test_y) = load_data(args.data_dir.resolve(), args.size)
    train_x, train_y = subset(train_x, train_y, args.train_limit, 42)
    print(f'Training={len(train_y)}, validation={len(val_y)}; test held out from tuning.')
    weights = models.MobileNet_V2_Weights.DEFAULT
    backbone = models.mobilenet_v2(weights=weights).to(device).eval()
    backbone.requires_grad_(False)
    preprocess = weights.transforms()
    train_f = cached_features(train_x, 'train', backbone, preprocess, device, args)
    val_f = cached_features(val_x, 'val', backbone, preprocess, device, args)
    model, spec, score, log = tune(train_f, train_y, val_f, val_y, args)
    print(f'\nSelected SVM: {spec}; validation={score:.4f}')
    print('\nTraining a linear head on the same features for a fair comparison...')
    head = train_head(train_f, train_y, val_f, val_y, device, args.epochs, args.batch_size)
    head_val = predict_head(head, val_f, device, args.batch_size)
    results = {'svm_spec': spec, 'svm_val_accuracy': score,
               'head_val_accuracy': accuracy_score(val_y, head_val),
               'train_samples': len(train_y), 'tta': args.tta, 'size': args.size,
               'sklearn_version': sklearn.__version__, 'search': log}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.output_dir / 'selected_svm.joblib')
    torch.save(head.cpu().state_dict(), args.output_dir / 'head.pt')
    head.to(device)
    if args.evaluate_test:
        test_f = cached_features(test_x, 'test', backbone, preprocess, device, args)
        svm_pred = model.predict(test_f)
        head_pred = predict_head(head, test_f, device, args.batch_size)
        report('Tuned MobileNet + SVM', val_y, model.predict(val_f), test_y, svm_pred)
        report('MobileNet + head', val_y, head_val, test_y, head_pred)
        results.update(svm_test_accuracy=accuracy_score(test_y, svm_pred),
                       head_test_accuracy=accuracy_score(test_y, head_pred))
        np.savez(args.output_dir / 'test_predictions.npz', labels=test_y,
                 svm=svm_pred, head=head_pred)
    else:
        print('Test not evaluated. Once configuration is fixed, rerun with --evaluate-test.')
    (args.output_dir / 'results.json').write_text(json.dumps(results, indent=2))
    print(f'Results and models saved in {args.output_dir.resolve()}')


if __name__ == '__main__':
    main()
