"""
GreenAI Model Training & Validation Pipeline
=============================================
Project: GreenAI - AI-Powered Sustainable Organic Farming and Crop Health Monitoring

Trains all three architectures:
1. Custom CNN (Baseline standard architecture)
2. Green MobileNetV2 (Edge-optimized architecture)
3. EfficientNet-B0 (Advanced NAS-optimized architecture)
Across all 38 PlantVillage classes.

Computes and saves:
- Training & Validation Loss and Accuracy per epoch.
- Comprehensive Test Set Metrics: Accuracy, Precision, Recall, F1-Score (Macro & Weighted).
- Regression Evaluation Metrics: MAE, RMSE, R² (on confidence scores).
- Best model weight checkpoints (.pth).
"""

import os
import sys
import time
import json
import math
import argparse
from pathlib import Path
from typing import Dict, Any, Tuple, List

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_absolute_error, mean_squared_error, r2_score,
)

import config
import models
import dataset


def train_one_epoch(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    """Runs one training epoch, returns (epoch_loss, epoch_accuracy)."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for step, (images, labels) in enumerate(dataloader):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        if (step + 1) % 25 == 0 or (step + 1) == len(dataloader):
            print(f"  [Batch {step + 1}/{len(dataloader)}] Batch Loss: {loss.item():.4f}")

    epoch_loss = running_loss / max(1, total)
    epoch_acc = (correct / max(1, total)) * 100.0
    return epoch_loss, epoch_acc


def evaluate_model(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    is_test: bool = False,
) -> Dict[str, float]:
    """
    Evaluates model. On test set, computes full evaluation matrix:
    Classification: Accuracy, Precision, Recall, F1-Score (Macro & Weighted).
    Regression (Confidence): MAE, RMSE, R² (comparing predicted confidence vs. ground-truth binary).
    """
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    all_confidences = []
    all_ground_truth_binary = []

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            probs = torch.nn.functional.softmax(outputs, dim=1)
            max_conf, preds = torch.max(probs, 1)

            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())
            all_confidences.extend(max_conf.cpu().numpy().tolist())
            # Ground truth: 1.0 if prediction is correct, 0.0 otherwise
            correctness = (preds == labels).float()
            all_ground_truth_binary.extend(correctness.cpu().numpy().tolist())

    total = len(all_labels)
    eval_loss = running_loss / max(1, total)

    acc = accuracy_score(all_labels, all_preds) * 100.0
    metrics = {
        "loss": round(eval_loss, 4),
        "accuracy": round(acc, 2),
    }

    if is_test:
        precision_macro = precision_score(all_labels, all_preds, average="macro", zero_division=0) * 100.0
        recall_macro = recall_score(all_labels, all_preds, average="macro", zero_division=0) * 100.0
        f1_macro = f1_score(all_labels, all_preds, average="macro", zero_division=0) * 100.0
        f1_weighted = f1_score(all_labels, all_preds, average="weighted", zero_division=0) * 100.0

        # Regression Evaluation Metrics (MAE, RMSE, R²)
        # Compares predicted confidence (softmax probability) against ground-truth correctness
        conf_arr = np.array(all_confidences)
        gt_arr = np.array(all_ground_truth_binary)

        mae = mean_absolute_error(gt_arr, conf_arr)
        rmse = math.sqrt(mean_squared_error(gt_arr, conf_arr))
        r2 = r2_score(gt_arr, conf_arr) if len(set(gt_arr)) > 1 else 0.0

        metrics.update({
            "precision_macro": round(precision_macro, 2),
            "recall_macro": round(recall_macro, 2),
            "f1_macro": round(f1_macro, 2),
            "f1_weighted": round(f1_weighted, 2),
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "r2_score": round(r2, 4),
        })

    return metrics


def train_pipeline(
    model_type: str = "mobilenet",
    epochs: int = config.NUM_EPOCHS,
    batch_size: int = config.BATCH_SIZE,
    max_samples: int = None,
) -> Dict[str, Any]:
    """
    Executes end-to-end training and evaluation for a specified model.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*70}")
    print(f"Starting Training: {model_type.upper()} | Device: {device}")
    print(f"{'='*70}")

    # 1. Prepare Data
    train_loader, val_loader, test_loader, full_ds = dataset.create_dataloaders(
        batch_size=batch_size, max_samples_per_class=max_samples
    )
    print(f"Data ready: Train={len(train_loader.dataset)} | Val={len(val_loader.dataset)} | Test={len(test_loader.dataset)}")

    # 2. Instantiate Model
    model = models.get_model(model_type, num_classes=config.NUM_CLASSES, pretrained=True)
    model.to(device)

    # 3. Model Profiling
    total_params, trainable_params = models.count_parameters(model)
    model_size_mb = models.get_model_size_mb(model)
    print(f"Model: {model.name}")
    print(f"Total Parameters: {total_params:,} ({total_params/1e6:.2f}M) | Size: {model_size_mb:.2f} MB")

    # 4. Setup Optimizer & Loss
    lr = (
        config.LEARNING_RATE_EFFICIENTNET if "efficientnet" in model_type or "advanced" in model_type
        else config.LEARNING_RATE_MOBILENET if "mobilenet" in model_type
        else config.LEARNING_RATE_CNN
    )
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=config.WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    save_path = (
        config.EFFICIENTNET_B0_WEIGHTS if ("efficientnet" in model_type or "advanced" in model_type)
        else config.MOBILENET_V2_WEIGHTS if "mobilenet" in model_type
        else config.CUSTOM_CNN_WEIGHTS
    )
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    # 5. Training Loop
    start_time = time.time()
    for epoch in range(1, epochs + 1):
        print(f"\n--- Epoch {epoch}/{epochs} (LR: {scheduler.get_last_lr()[0]:.6f}) ---")
        t_loss, t_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        v_metrics = evaluate_model(model, val_loader, criterion, device, is_test=False)
        scheduler.step()

        history["train_loss"].append(t_loss)
        history["train_acc"].append(t_acc)
        history["val_loss"].append(v_metrics["loss"])
        history["val_acc"].append(v_metrics["accuracy"])

        print(f"Epoch {epoch} Summary: Train Loss={t_loss:.4f}, Train Acc={t_acc:.2f}% | Val Loss={v_metrics['loss']:.4f}, Val Acc={v_metrics['accuracy']:.2f}%")

        if v_metrics["accuracy"] > best_val_acc:
            best_val_acc = v_metrics["accuracy"]
            torch.save({
                "model_state_dict": model.state_dict(),
                "model_name": model.name,
                "val_acc": best_val_acc,
                "epoch": epoch,
                "classes": config.ALL_38_CLASSES,
            }, save_path)
            print(f"[*] Best model saved to {save_path.name} (Val Acc: {best_val_acc:.2f}%)")

    total_time_min = (time.time() - start_time) / 60.0
    print(f"\nTraining completed in {total_time_min:.2f} minutes.")

    # 6. Load Best Weights & Run Final Test Evaluation
    checkpoint = torch.load(save_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics = evaluate_model(model, test_loader, criterion, device, is_test=True)

    # 7. Speed & Latency Benchmark
    speed = models.benchmark_inference_speed(model, device)

    summary = {
        "model_name": model.name,
        "type": model.architecture_type,
        "parameters_m": round(total_params / 1e6, 2),
        "model_size_mb": round(model_size_mb, 2),
        "test_accuracy": test_metrics["accuracy"],
        "test_precision_macro": test_metrics["precision_macro"],
        "test_recall_macro": test_metrics["recall_macro"],
        "test_f1_macro": test_metrics["f1_macro"],
        "test_f1_weighted": test_metrics["f1_weighted"],
        "test_mae": test_metrics["mae"],
        "test_rmse": test_metrics["rmse"],
        "test_r2_score": test_metrics["r2_score"],
        "latency_ms": speed["avg_latency_ms"],
        "throughput_fps": speed["throughput_fps"],
        "training_time_minutes": round(total_time_min, 2),
    }

    print("\n" + "="*50)
    print("FINAL TEST EVALUATION RESULTS:")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print("="*50)

    return summary


def main():
    parser = argparse.ArgumentParser(description="GreenAI PlantVillage 38-Class Trainer")
    parser.add_argument("--model", type=str, default="all",
                        choices=["cnn", "mobilenet", "efficientnet", "all"],
                        help="Choose model to train: 'cnn', 'mobilenet', 'efficientnet', or 'all'")
    parser.add_argument("--epochs", type=int, default=config.NUM_EPOCHS, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=config.BATCH_SIZE, help="Batch size")
    parser.add_argument("--max_samples", type=int, default=None, help="Max samples per class (for quick tests)")
    args = parser.parse_args()

    results = {}
    if args.model in ["cnn", "all"]:
        results["custom_cnn"] = train_pipeline("cnn", args.epochs, args.batch_size, args.max_samples)

    if args.model in ["mobilenet", "all"]:
        results["mobilenet_v2"] = train_pipeline("mobilenet", args.epochs, args.batch_size, args.max_samples)

    if args.model in ["efficientnet", "all"]:
        results["efficientnet_b0"] = train_pipeline("efficientnet", args.epochs, args.batch_size, args.max_samples)

    # Save metrics JSON
    with open(config.METRICS_JSON_PATH, "w") as f:
        json.dump(results, f, indent=4)
    print(f"\nComparison metrics saved to: {config.METRICS_JSON_PATH}")


if __name__ == "__main__":
    main()
