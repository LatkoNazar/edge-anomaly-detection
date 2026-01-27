import os
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader, random_split
import torch
from pathlib import Path
from PIL import Image
from torchvision import transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, roc_auc_score, classification_report, precision_score, recall_score
from torch.optim.lr_scheduler import StepLR, ExponentialLR
from tqdm import tqdm
import copy
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
import random
import json
import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2
import yaml
import tempfile
import time

# MLOps
import mlflow
import mlflow.data
from mlflow.data.pandas_dataset import PandasDataset

from dataset_prep import full_dataset, MVTecDataset, train_transform, test_transform

mlflow.set_experiment("MVTec_Binary_Classification")

def load_config(config_path="config.yaml"):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config

class CNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.base_model = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)

        for param in self.base_model.parameters():
            param.requires_grad = False

        for param in self.base_model.features[-1].parameters():
            param.requires_grad = True

        for param in self.base_model.features[-2].parameters():
            param.requires_grad = True

        in_features = self.base_model.classifier[1].in_features
        self.base_model.classifier = nn.Identity()

        self.classifier = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, num_classes),
        )
    def forward(self, x):
        x = self.base_model(x)
        x = self.classifier(x)
        return x



def save_checkpoint(model, optimizer, scheduler, epoch, val_loss, path="checkpoint.pth"):
    checkpoint = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler else None,
        "val_loss": val_loss
    }
    torch.save(checkpoint, path)
    print(f"Checkpoint saved at epoch {epoch}, val_loss={val_loss:.4f}")


def load_checkpoint(model, optimizer, scheduler, path="checkpoint.pth", device="cuda"):
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    if scheduler and checkpoint["scheduler_state"]:
        scheduler.load_state_dict(checkpoint["scheduler_state"])
    start_epoch = checkpoint["epoch"] + 1
    val_loss = checkpoint["val_loss"]
    print(f"Checkpoint loaded, resuming from epoch {start_epoch}")
    return start_epoch, val_loss


import time
import os
import tempfile
import torch

def benchmark_model(model, device, input_shape=(1, 3, 224, 224)):
    """
    Вимірює розмір моделі на диску та швидкість інференсу.
    """
    model.eval()

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = os.path.join(temp_dir, "temp_model.pth")
        torch.save(model.state_dict(), temp_path)
        size_mb = os.path.getsize(temp_path) / (1024 * 1024)

    # Створюємо фейковий вхідний тензор
    dummy_input = torch.randn(input_shape).to(device)

    # Warm-up (прогрів GPU/CPU, щоб кеші заповнились)
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy_input)

    # Тест (100 прогонів для усереднення)
    # torch.cuda.synchronize() важливий для чесного заміру на GPU,
    # але якщо device='cpu', він нічого не зламає (або можна додати перевірку)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    start_time = time.time()

    with torch.no_grad():
        for _ in range(100):
            _ = model(dummy_input)

    if device.type == 'cuda':
        torch.cuda.synchronize()
    end_time = time.time()

    # Середній час на 1 зображення в мілісекундах (ms)
    avg_latency_ms = ((end_time - start_time) / 100) * 1000
    print(f"📊 BENCHMARK: Size={size_mb:.2f} MB, Time={avg_latency_ms:.2f} ms")
    return size_mb, avg_latency_ms


def train(config, model, train_loader, val_loader, class_weights=None):
    mlflow.set_experiment(config['experiment']['name'])

    with mlflow.start_run(run_name=config['experiment'].get('run_name')):
        # Зберігаємо код
        mlflow.log_artifact(__file__, artifact_path="code")

        # ----------------------------------------------------------------
        # CONFIG
        # ----------------------------------------------------------------
        mlflow.log_params(config['training'])
        mlflow.log_params(config['model'])
        mlflow.log_params(config['data'])

        # ЛОГУВАННЯ ДАТАСЕТУ (ПРОСТО ФАЙЛ)
        csv_path = config['data']['dataset_csv']
        if os.path.exists(csv_path):
            mlflow.log_artifact(csv_path, artifact_path="data")
            print(f"✅ Dataset file '{csv_path}' saved to MLflow artifacts")
        else:
            print(f"⚠️ Warning: Dataset file '{csv_path}' not found, skipping log.")
        # ============================================

        epochs = config['training']['epochs']
        lr = config['training']['learning_rate']
        patience = config['training']['patience']
        device = torch.device(config['training']['device'] if torch.cuda.is_available() else "cpu")

        model = model.to(device)
        print(f"🚀 DEVICE: {device}")

        if class_weights is not None:
            mlflow.log_param("class_weights", class_weights.tolist())
            criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
        else:
            criterion = nn.CrossEntropyLoss()

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=config['training']['weight_decay']
        )
        scheduler = ExponentialLR(optimizer, gamma=config['training']['gamma'])

        best_val_loss = float("inf")
        best_model_wts = copy.deepcopy(model.state_dict())
        epochs_no_improve = 0
        train_loss_list = []
        val_loss_list = []

        # ----------------------------------------------------------------
        # TRAINING LOOP
        # ----------------------------------------------------------------
        for epoch in range(epochs):

            # TRAIN
            model.train()
            train_loss = 0.0
            train_preds = []
            train_labels = []

            # Створюємо pbar об'єкт, щоб оновлювати його текст
            pbar = tqdm(train_loader, desc=f"[Train] Epoch {epoch+1}/{epochs}", leave=True)

            for batch_idx, batch in enumerate(pbar):
                image = batch["image"].to(device)
                labels = batch['label'].long().to(device)

                optimizer.zero_grad()

                pred = model(image)
                loss = criterion(pred, labels)

                loss.backward()
                optimizer.step()

                train_loss += loss.item()

                # Збір метрик
                batch_probs = torch.softmax(pred, dim=1)[:, 1].detach().cpu().numpy()
                train_preds.append(batch_probs)
                train_labels.append(labels.detach().cpu().numpy())

                # Оновлюємо прогрес-бар поточним лоссом
                current_lr = optimizer.param_groups[0]['lr']
                pbar.set_postfix({'loss': f"{train_loss/(batch_idx+1):.4f}", 'lr': f"{current_lr:.6f}"})


            train_labels_np = np.concatenate(train_labels)
            train_pred_np = np.concatenate(train_preds)

            # Захист від помилки, якщо тільки 1 клас в train
            try:
                roc_auc_train = roc_auc_score(train_labels_np, train_pred_np)
                f1_train = f1_score(train_labels_np, (train_pred_np > 0.5).astype(int), average='binary')
                precision_train = precision_score(train_labels, (np.array(train_preds) > 0.5).astype(int), zero_division=0)
                recall_train = recall_score(train_labels, (np.array(train_preds) > 0.5).astype(int), zero_division=0)
            except ValueError:
                roc_auc_train = 0.5
                f1_train = 0.0
                precision_train = 0.0
                recall_train = 0.0

            # VALIDATION
            model.eval()
            val_preds = []
            val_labels = []
            val_loss = 0.0

            val_pbar = tqdm(val_loader, desc=f"[Val] Epoch {epoch+1}/{epochs}", leave=True)

            with torch.no_grad():
                for batch_idx, batch in enumerate(val_pbar):
                    image = batch["image"].to(device)
                    labels = batch['label'].long().to(device)

                    pred = model(image)
                    loss = criterion(pred, labels)
                    val_loss += loss.item()

                    probs = torch.softmax(pred, dim=1)[:, 1].detach().cpu().numpy()
                    val_preds.extend(probs)
                    val_labels.extend(labels.cpu().numpy())

                    # Оновлюємо прогрес-бар валідації
                    val_pbar.set_postfix({'val_loss': f"{val_loss/(batch_idx+1):.4f}"})

            avg_val_loss = val_loss / len(val_loader)
            val_labels = np.array(val_labels)

            try:
                roc_auc_val = roc_auc_score(val_labels, val_preds)
                f1_val = f1_score(val_labels, (np.array(val_preds) > 0.5).astype(int), average='binary')
                precision_val = precision_score(val_labels, (np.array(val_preds) > 0.5).astype(int), zero_division=0)
                recall_val = recall_score(val_labels, (np.array(val_preds) > 0.5).astype(int), zero_division=0)
            except ValueError:
                roc_auc_val = 0.5
                f1_val = 0.0
                precision_val = 0.0
                recall_val = 0.0


            avg_train_loss = train_loss / len(train_loader)
            scheduler.step()

            # ----------------------------------------------------------------
            # MLFlow METRIC LOGGING
            # ----------------------------------------------------------------
            mlflow.log_metrics({
                "train_loss": avg_train_loss,
                "val_loss": avg_val_loss,
                "train_roc_auc": roc_auc_train,
                "val_roc_auc": roc_auc_val,
                "train_f1": f1_train,
                "val_f1": f1_val,
                "train_precision": precision_train,
                "val_precision": precision_val,
                "train_recall": recall_train,
                "val_recall": recall_val
            }, step=epoch)


            # Вивід результатів (як у твоєму коді)
            print(f"\nEpoch [{epoch+1}/{epochs}], Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")
            print(f"ROC AUC TRAIN: {roc_auc_train:.4f}")
            print(f"ROC AUC VAL: {roc_auc_val:.4f}")

            print("TRAIN Classification report:")
            # zero_division=0 щоб не спамило ворнінгами
            print(classification_report(train_labels_np, (train_pred_np > 0.5).astype(int), zero_division=0))

            print("VAL Classification report:")
            print(classification_report(val_labels, (np.array(val_preds) > 0.5).astype(int), zero_division=0))

            train_loss_list.append(avg_train_loss)
            val_loss_list.append(avg_val_loss)

            # Early Stopping
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_model_wts = copy.deepcopy(model.state_dict())
                epochs_no_improve = 0
                save_checkpoint(model, optimizer, scheduler, epoch, avg_val_loss, path="checkpoint.pth")
            else:
                epochs_no_improve += 1

            if epochs_no_improve >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

        size_mb, avg_latency_ms = benchmark_model(model=model, device=device)

        mlflow.log_metrics({
            "model_size_mb": round(size_mb, 2),
            "inference_time_ms": round(avg_latency_ms, 2)
        })

        model.load_state_dict(best_model_wts)
        mlflow.pytorch.log_model(model, "model")
        print(f"✅ Training finished. Run ID: {mlflow.active_run().info.run_id}")
        return train_loss_list, val_loss_list, model


if __name__ == "__main__":
    # Завантажуємо конфіг
    config = load_config("config.yaml")

    # Відтворюваність
    torch.manual_seed(config['training']['seed'])
    np.random.seed(config['training']['seed'])

    # Фільтруємо дані за колонкою 'split', яку ми створили раніше
    train_df = full_dataset[full_dataset['split'] == 'train']
    val_df = full_dataset[full_dataset['split'] == 'val']
    test_df = full_dataset[full_dataset['split'] == 'test']

    print(f"Train size: {len(train_df)}")
    print(f"Val size: {len(val_df)}")
    print(f"Test size: {len(test_df)}")

    # Створюємо датасети
    train_dataset = MVTecDataset(train_df, transform=train_transform)
    val_dataset = MVTecDataset(val_df, transform=test_transform)
    test_dataset = MVTecDataset(test_df, transform=test_transform)

    # Створюємо лоадери (без змін)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

    # Ваги класів
    class_counts = train_df['label'].value_counts().to_dict()
    weights = torch.tensor([1.0/class_counts.get(0, 1), 1.0/class_counts.get(1, 1)], dtype=torch.float)

    # Модель
    model = CNN(num_classes=config['model']['num_classes'])

    # Старт!
    train_history, val_history, best_model = train(
        config=config,
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        class_weights=weights
    )