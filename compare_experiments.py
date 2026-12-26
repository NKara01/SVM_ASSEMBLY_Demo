"""Real PathMNIST: HOG+SVM, frozen MobileNet+head, MobileNet+SVM.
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
from sklearn.svm import SVC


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--size', type=int, default=64, choices=[28, 64, 128, 224])
    parser.add_argument('--data-dir', type=Path, default=Path(__file__).resolve().parent / 'data')
    parser.add_argument('--train-limit', type=int, default=5000, help='0 uses all training images; RBF SVM may be slow')
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--batch-size', type=int, default=32)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error('epochs and batch-size must be positive')
    np.random.seed(42)
    torch.manual_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else
                          'mps' if torch.backends.mps.is_available() else 'cpu')
    print(f'Using {device}; loading real PathMNIST at size {args.size}', flush=True)
    (train_x, train_y), (val_x, val_y), (test_x, test_y) = load_data(args.data_dir.resolve(), args.size)
    train_x, train_y = subset(train_x, train_y, args.train_limit, 42)
    print(f'Train: {train_x.shape}; val: {val_x.shape}; test: {test_x.shape}')
    print('Training class counts:', np.bincount(train_y, minlength=9))

    print('\nExperiment 1: extracting HOG features...', flush=True)
    train_hog, val_hog, test_hog = [hog_features(x) for x in (train_x, val_x, test_x)]
    svm = make_pipeline(StandardScaler(), SVC(kernel='rbf', C=1.0, gamma='scale'))
    svm.fit(train_hog, train_y)
    report('HOG + SVM', val_y, svm.predict(val_hog), test_y, svm.predict(test_hog))
    del train_hog, val_hog, test_hog

    print('\nLoading pretrained MobileNet and extracting fixed features...', flush=True)
    weights = models.MobileNet_V2_Weights.DEFAULT
    backbone = models.mobilenet_v2(weights=weights).to(device).eval()
    backbone.requires_grad_(False)
    train_feat, val_feat, test_feat = [
        extract_features(x, backbone, weights.transforms(), device, args.batch_size)
        for x in (train_x, val_x, test_x)
    ]
    print(f'MobileNet feature dimension: {train_feat.shape[1]}')
    print('\nExperiment 2: training classification head...', flush=True)
    head = train_head(train_feat, train_y, val_feat, val_y, device, args.epochs, args.batch_size)
    report('MobileNet + head (best validation epoch)', val_y,
           predict_head(head, val_feat, device, args.batch_size), test_y,
           predict_head(head, test_feat, device, args.batch_size))

    print('\nExperiment 3: fitting SVM on MobileNet features...', flush=True)
    hybrid = make_pipeline(StandardScaler(), SVC(kernel='rbf', C=1.0, gamma='scale'))
    hybrid.fit(train_feat, train_y)
    report('MobileNet + SVM', val_y, hybrid.predict(val_feat), test_y, hybrid.predict(test_feat))


if __name__ == '__main__':
    main()
