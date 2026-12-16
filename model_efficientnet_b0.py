import os
import time
import copy
from contextlib import nullcontext
from typing import Optional

import cv2
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models
from torchvision.models import EfficientNet_B0_Weights
from sklearn.metrics import classification_report, confusion_matrix


# ==========================================
# 1. Configuration, Device & Reproducibility
# ==========================================
CONFIG = {
    "data_dir": "./brain_tumor_dataset",
    "img_size": 224,
    "batch_size": 32,
    "val_split": 0.15,
    "phase1_epochs": 5,     # Train classifier head only
    "phase2_epochs": 12,    # Fine-tune top EfficientNet blocks
    "lr_head": 1e-3,
    "lr_finetune": 1e-4,
    "seed": 42,
    "model_save_path": "efficientnet_b0_brain_mri.pth",
}


def get_device() -> torch.device:
    """Selects NVIDIA CUDA GPU, Apple Silicon MPS GPU, or CPU automatically."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        # Speeds up fixed-size (224x224) convolutions on NVIDIA GPUs
        torch.backends.cudnn.benchmark = True


device = get_device()
set_seed(CONFIG["seed"])


# ==========================================
# 2. Domain-Specific MRI Preprocessing
# ==========================================
class CropBrainContour:
    """
    Removes large black margins around the skull using contour extreme points
    so EfficientNet-B0 spends its capacity on brain tissue rather than empty pixels.
    """
    def __call__(self, img: Image.Image) -> Image.Image:
        img_np = np.array(img.convert("RGB"))
        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        # Threshold and clean small noise artifacts
        thresh = cv2.threshold(gray, 45, 255, cv2.THRESH_BINARY)[1]
        thresh = cv2.erode(thresh, None, iterations=2)
        thresh = cv2.dilate(thresh, None, iterations=2)

        contours, _ = cv2.findContours(
            thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            return img

        # Select the largest contour (the head/skull)
        largest_contour = max(contours, key=cv2.contourArea)
        ext_left = tuple(largest_contour[largest_contour[:, :, 0].argmin()][0])
        ext_right = tuple(largest_contour[largest_contour[:, :, 0].argmax()][0])
        ext_top = tuple(largest_contour[largest_contour[:, :, 1].argmin()][0])
        ext_bot = tuple(largest_contour[largest_contour[:, :, 1].argmax()][0])

        # Guard against degenerate crops on blank/corrupt scans
        if (ext_right[0] - ext_left[0]) < 30 or (ext_bot[1] - ext_top[1]) < 30:
            return img

        cropped = img_np[ext_top[1]:ext_bot[1], ext_left[0]:ext_right[0]]
        return Image.fromarray(cropped)


def get_transforms(img_size: int = 224):
    # Standard ImageNet normalization expected by pretrained EfficientNet-B0
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose([
        CropBrainContour(),
        transforms.Resize((img_size, img_size)),
        # Horizontal flip is anatomically valid (left-right brain symmetry);
        # avoid vertical flips or 90-deg rotations to preserve spatial anatomy.
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
    ])

    eval_transform = transforms.Compose([
        CropBrainContour(),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
    ])

    return train_transform, eval_transform


# ==========================================
# 3. DataLoaders (Hardware-Aware & Leakage-Free)
# ==========================================
def build_dataloaders(
    data_dir: str,
    img_size: int,
    batch_size: int,
    val_split: float,
    device: torch.device,
):
    train_tf, eval_tf = get_transforms(img_size)

    train_path = os.path.join(data_dir, "Training")
    test_path = os.path.join(data_dir, "Testing")

    # Separate ImageFolder instances ensure validation images do not get random augmentations
    full_train_aug = datasets.ImageFolder(train_path, transform=train_tf)
    full_train_clean = datasets.ImageFolder(train_path, transform=eval_tf)
    test_dataset = datasets.ImageFolder(test_path, transform=eval_tf)

    num_train = len(full_train_aug)
    indices = torch.randperm(
        num_train, generator=torch.Generator().manual_seed(CONFIG["seed"])
    ).tolist()
    split_idx = int(np.floor(val_split * num_train))

    val_indices, train_indices = indices[:split_idx], indices[split_idx:]
    train_dataset = Subset(full_train_aug, train_indices)
    val_dataset = Subset(full_train_clean, val_indices)

    # Optimize DataLoader settings for GPU vs. CPU execution
    use_cuda = device.type == "cuda"
    num_workers = min(4, os.cpu_count() or 1) if use_cuda else 0
    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": use_cuda,
        "persistent_workers": num_workers > 0,
    }

    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)

    return train_loader, val_loader, test_loader, full_train_aug.classes


# ==========================================
# 4. EfficientNet-B0 Model Builder
# ==========================================
def build_efficientnet_b0(num_classes: int, device: torch.device):
    weights = EfficientNet_B0_Weights.DEFAULT
    model = models.efficientnet_b0(weights=weights)

    # Freeze feature extractor initially for stable head warmup
    for param in model.features.parameters():
        param.requires_grad = False

    # Replace final classifier head (1280 -> num_classes)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(in_features, num_classes),
    )
    return model.to(device)


# ==========================================
# 5. Training & Validation Loop (with GPU AMP)
# ==========================================
def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    use_amp = (scaler is not None) and (device.type == "cuda")
    autocast_ctx = torch.amp.autocast(device_type="cuda") if use_amp else nullcontext()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.set_grad_enabled(is_train):
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with autocast_ctx:
                outputs = model(images)
                loss = criterion(outputs, labels)

            if is_train:
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return running_loss / total, correct / total


def train_model(model, train_loader, val_loader, device):
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    best_weights = copy.deepcopy(model.state_dict())
    best_val_acc = 0.0

    # Enable Automatic Mixed Precision (FP16) when running on NVIDIA CUDA GPUs
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    # --- Phase 1: Train Classification Head Only ---
    print("\n--- Phase 1: Training Classifier Head ---")
    optimizer = optim.AdamW(model.classifier.parameters(), lr=CONFIG["lr_head"], weight_decay=1e-4)

    for epoch in range(1, CONFIG["phase1_epochs"] + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, device, optimizer, scaler)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        print(f"Epoch {epoch:02d}/{CONFIG['phase1_epochs']:02d} | "
              f"Train Loss: {tr_loss:.4f}, Acc: {tr_acc:.4f} | "
              f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_weights = copy.deepcopy(model.state_dict())

    # --- Phase 2: Unfreeze Deeper MBConv Stages (Stages 6–8) ---
    print("\n--- Phase 2: Fine-Tuning Top EfficientNet-B0 Blocks ---")
    for param in model.features[6:].parameters():
        param.requires_grad = True

    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=CONFIG["lr_finetune"],
        weight_decay=1e-4,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CONFIG["phase2_epochs"])

    for epoch in range(1, CONFIG["phase2_epochs"] + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, device, optimizer, scaler)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        scheduler.step()

        print(f"Epoch {epoch:02d}/{CONFIG['phase2_epochs']:02d} | "
              f"Train Loss: {tr_loss:.4f}, Acc: {tr_acc:.4f} | "
              f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_weights = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_weights)
    torch.save({
        "model_state_dict": model.state_dict(),
        "class_names": train_loader.dataset.dataset.classes,
        "img_size": CONFIG["img_size"],
    }, CONFIG["model_save_path"])
    print(f"\nSaved best model (Val Acc: {best_val_acc:.4f}) to {CONFIG['model_save_path']}")
    return model


# ==========================================
# 6. Clinical & Hardware Evaluation
# ==========================================
def _benchmark_latency(model, target_device: torch.device, img_size: int, runs: int = 100) -> float:
    bench_model = copy.deepcopy(model).to(target_device).eval()
    dummy_input = torch.randn(1, 3, img_size, img_size, device=target_device)

    with torch.no_grad():
        for _ in range(10):
            _ = bench_model(dummy_input)
        if target_device.type == "cuda":
            torch.cuda.synchronize()

        start = time.perf_counter()
        for _ in range(runs):
            _ = bench_model(dummy_input)
        if target_device.type == "cuda":
            torch.cuda.synchronize()

    return ((time.perf_counter() - start) / runs) * 1000


def evaluate_model(model, test_loader, class_names, device):
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device, non_blocking=True)
            outputs = model(images)
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    print("\n================ CLINICAL METRICS (TEST SET) ================")
    print(classification_report(all_labels, all_preds, target_names=class_names, digits=4))
    print("Confusion Matrix (Rows = Actual, Cols = Predicted):")
    print(confusion_matrix(all_labels, all_preds))

    total_params = sum(p.numel() for p in model.parameters())
    model_size_mb = os.path.getsize(CONFIG["model_save_path"]) / (1024 * 1024)
    cpu_latency_ms = _benchmark_latency(model, torch.device("cpu"), CONFIG["img_size"])

    print("\n================ HARDWARE EFFICIENCY METRICS ================")
    print(f"Total Parameters : {total_params:,}")
    print(f"Checkpoint Size  : {model_size_mb:.2f} MB")
    print(f"CPU Latency (1x) : {cpu_latency_ms:.2f} ms / image")
    if device.type != "cpu":
        gpu_latency_ms = _benchmark_latency(model, device, CONFIG["img_size"])
        print(f"{device.type.upper()} Latency (1x): {gpu_latency_ms:.2f} ms / image")


# ==========================================
# 7. Single-Scan Inference Helper (GPU or CPU)
# ==========================================
def predict_single_mri(
    image_path: str,
    checkpoint_path: str,
    infer_device: Optional[torch.device] = None,
):
    if infer_device is None:
        infer_device = get_device()

    checkpoint = torch.load(checkpoint_path, map_location=infer_device, weights_only=True)
    class_names = checkpoint["class_names"]
    img_size = checkpoint["img_size"]

    model = models.efficientnet_b0(weights=None)
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(model.classifier[1].in_features, len(class_names)),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(infer_device).eval()

    _, eval_tf = get_transforms(img_size)
    image = Image.open(image_path)
    tensor = eval_tf(image).unsqueeze(0).to(infer_device)

    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1).squeeze(0).cpu()

    pred_idx = probs.argmax().item()
    return {
        "device_used": str(infer_device),
        "predicted_class": class_names[pred_idx],
        "confidence": round(probs[pred_idx].item() * 100, 2),
        "all_probabilities": {
            cls: round(probs[i].item() * 100, 2) for i, cls in enumerate(class_names)
        },
    }


if __name__ == "__main__":
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"Running on GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) with FP16 Mixed Precision")
    elif device.type == "mps":
        print("Running on Apple Silicon GPU (MPS)")
    else:
        print("No GPU detected — running on CPU")

    train_loader, val_loader, test_loader, class_names = build_dataloaders(
        CONFIG["data_dir"], CONFIG["img_size"], CONFIG["batch_size"], CONFIG["val_split"], device
    )
    print(f"Detected Classes: {class_names}")

    model = build_efficientnet_b0(num_classes=len(class_names), device=device)
    model = train_model(model, train_loader, val_loader, device)
    evaluate_model(model, test_loader, class_names, device)
