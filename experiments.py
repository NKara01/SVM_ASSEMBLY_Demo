import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, models
from torch.utils.data import DataLoader, TensorDataset
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
from sklearn.feature_extraction.image import extract_patches_2d
import medmnist
from medmnist import PathMNIST

print("=== PathMNIST Experiments ===")

# 1. Load data
train = PathMNIST(root="./data", split="train", download=False, size=224)
val = PathMNIST(root="./data", split="val", download=False, size=224)
test = PathMNIST(root="./data", split="test", download=False, size=224)

X_train, y_train = train.images, train.labels.flatten()
X_val, y_val = val.images, val.labels.flatten()
X_test, y_test = test.images, test.labels.flatten()

print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
print(f"Unique labels: {np.unique(y_train)}")

# Convert to float and normalize to [0, 1]
X_train = X_train.astype(np.float32) / 255.0
X_val = X_val.astype(np.float32) / 255.0
X_test = X_test.astype(np.float32) / 255.0

# -------------------------------------------------------
# EXPERIMENT 1: Classical baseline - HOG/colour features → SVM
# -------------------------------------------------------
print("\n--- Experiment 1: Classical Baseline (HOG + SVM) ---")

# Extract HOG-like features manually (since skimage not imported yet)
# Using basic color + texture features from image patches
from skimage.feature import hog

def extract_hog_features(images, orientations=9, pixels_per_cell=(8, 8),
                        cells_per_block=(2, 2), feature_vector=True):
    """Extract HOG features from a batch of images."""
    n_samples = images.shape[0]
    features = []
    for i in range(n_samples):
        img = images[i]
        if img.ndim == 3:
            img_gray = np.mean(img, axis=2)  # convert to grayscale
        else:
            img_gray = img
        hog_feat = hog(img_gray, orientations=orientations,
                       pixels_per_cell=pixels_per_cell,
                       cells_per_block=cells_per_block,
                       feature_vector=feature_vector)
        features.append(hog_feat)
    return np.array(features)

# Extract HOG features (using a subset for speed in demo)
print("Extracting HOG features from training set...")
X_train_hog = extract_hog_features(X_train[:500])  # limit for demo
X_val_hog = extract_hog_features(X_val[:100])
X_test_hog = extract_hog_features(X_test[:100])

y_train_sub = y_train[:500]
y_val_sub = y_val[:100]
y_test_sub = y_test[:100]

print(f"HOG feature shape: {X_train_hog.shape}")

# Train SVM
svm = SVC(kernel='rbf', C=1.0, gamma='scale')
svm.fit(X_train_hog, y_train_sub)

# Evaluate
y_val_pred = svm.predict(X_val_hog)
y_test_pred = svm.predict(X_test_hog)
print(f"Val Accuracy (HOG+SVM): {accuracy_score(y_val_sub, y_val_pred):.4f}")
print(f"Test Accuracy (HOG+SVM): {accuracy_score(y_test_sub, y_test_pred):.4f}")
print("Classification report (test):")
print(classification_report(y_test_sub, y_test_pred, digits=4))

# -------------------------------------------------------
# EXPERIMENT 2: Deep learning - Images → pretrained MobileNet → classification head
# -------------------------------------------------------
print("\n--- Experiment 2: Deep Learning (MobileNet pretrained) ---")

# Use torchvision MobileNetV2 pretrained on ImageNet
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Define MobileNet model with classification head
class MobileNetClassifier(nn.Module):
    def __init__(self, num_classes=9):
        super(MobileNetClassifier, self).__init__()
        self.backbone = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
        # freeze backbone
        for param in self.backbone.parameters():
            param.requires_grad = False
        # replace classification head
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(in_features, num_classes)
        )
        
    def forward(self, x):
        return self.backbone(x)

model = MobileNetClassifier(num_classes=9).to(device)

# Prepare data loaders
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

train_dataset = TensorDataset(
    torch.from_numpy(X_train.transpose(0, 3, 1, 2)),
    torch.from_numpy(y_train.astype(np.int64))
)
val_dataset = TensorDataset(
    torch.from_numpy(X_val.transpose(0, 3, 1, 2)),
    torch.from_numpy(y_val.astype(np.int64))
)
test_dataset = TensorDataset(
    torch.from_numpy(X_test.transpose(0, 3, 1, 2)),
    torch.from_numpy(y_test.astype(np.int64))
)

batch_size = 32
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# Train only the classification head
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.backbone.classifier.parameters(), lr=0.001)

print("Training classification head (backbone frozen)...")
num_epochs = 5
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    
    # Validate
    model.eval()
    val_correct = 0
    val_total = 0
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            val_total += labels.size(0)
            val_correct += (predicted.cpu() == labels).sum().item()
    
    val_acc = val_correct / val_total
    print(f"Epoch {epoch+1}/{num_epochs}, Loss: {running_loss/len(train_loader):.4f}, Val Acc: {val_acc:.4f}")

# Evaluate on test set
model.eval()
test_correct = 0
test_total = 0
with torch.no_grad():
    for inputs, labels in test_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        _, predicted = torch.max(outputs.data, 1)
        test_total += labels.size(0)
        test_correct += (predicted.cpu() == labels).sum().item()

test_acc = test_correct / test_total
print(f"Test Accuracy (MobileNet frozen + head): {test_acc:.4f}")

# -------------------------------------------------------
# EXPERIMENT 3: Hybrid - Frozen MobileNet → extracted features → SVM
# -------------------------------------------------------
print("\n--- Experiment 3: Hybrid (Frozen MobileNet features + SVM) ---")

# Extract features from frozen MobileNet
feature_dim = 1000  # MobileNetV2 last feature dim before classifier

def extract_mobilenet_features(images, model, device):
    """Extract features from MobileNet backbone."""
    model.eval()
    features = []
    batch_size = 32
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    for i in range(0, len(images), batch_size):
        batch = images[i:i+batch_size]
        batch_t = torch.stack([transform(img) for img in batch])
        batch_t = batch_t.to(device)
        
        with torch.no_grad():
            # Get features before the classifier (global average pooling output)
            x = model.backbone.features(batch_t)
            # MobileNetV2 features after features conv: [B, 1280, 7, 7]
            # Global average pooling -> 1280 dim
            x = torch.nn.functional.adaptive_avg_pool2d(x, (1, 1))
            x = x.view(x.size(0), -1).cpu().numpy()
        features.append(x)
    
    return np.vstack(features)

print("Extracting MobileNet features from training set...")
X_train_feat = extract_mobilenet_features(X_train, model, device)
X_val_feat = extract_mobilenet_features(X_val, model, device)
X_test_feat = extract_mobilenet_features(X_test, model, device)

print(f"Feature shape - Train: {X_train_feat.shape}, Val: {X_val_feat.shape}, Test: {X_test_feat.shape}")

# Train SVM on extracted features
svm_feat = SVC(kernel='rbf', C=1.0, gamma='scale')
svm_feat.fit(X_train_feat, y_train)

# Evaluate
y_val_pred = svm_feat.predict(X_val_feat)
y_test_pred = svm_feat.predict(X_test_feat)
print(f"Val Accuracy (MobileNet+SVM): {accuracy_score(y_val, y_val_pred):.4f}")
print(f"Test Accuracy (MobileNet+SVM): {accuracy_score(y_test, y_test_pred):.4f}")
print("Classification report (test):")
print(classification_report(y_test, y_test_pred, digits=4))

print("\n=== All experiments completed ===")