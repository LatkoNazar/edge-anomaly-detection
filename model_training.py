import os
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
import torch
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from torch.optim.lr_scheduler import ExponentialLR
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import copy
from torchvision.models import (
    efficientnet_b2, EfficientNet_B2_Weights,
    efficientnet_b4, EfficientNet_B4_Weights,
    efficientnet_b0, EfficientNet_B0_Weights
)
from torchvision.models.feature_extraction import create_feature_extractor
import torch.nn as nn
import torch.nn.functional as F
import yaml
import tempfile
import time

# MLOps
import mlflow
import mlflow.pytorch

from dataset_prep import full_dataset, MVTecDataset, train_transform, test_transform

mlflow.set_experiment("MVTec_StudentTeacher_Final")

def load_config(config_path="config.yaml"):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config

# MODEL
class StudentTeacherAD(nn.Module):
    def __init__(self):
        super().__init__()
        print("🏗️ Loading Teacher (EfficientNet-B0)...")
        self.teacher_base = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
        self.teacher_base.eval()
        for param in self.teacher_base.parameters():
            param.requires_grad = False

        print("🏗️ Loading Student (EfficientNet-B0)...")
        self.student_base = efficientnet_b0(weights=None)

        self.return_nodes = {
            'features.2': 'feat1',
            'features.4': 'feat2',
            'features.6': 'feat3'
        }

        self.teacher = create_feature_extractor(self.teacher_base, return_nodes=self.return_nodes)
        self.student = create_feature_extractor(self.student_base, return_nodes=self.return_nodes)

        with torch.no_grad():
            dummy_input = torch.randn(1, 3, 224, 224)
            t_out = self.teacher(dummy_input)
            s_out = self.student(dummy_input)

        # Отримуємо кількість каналів (dim=1) для кожного рівня
        s_ch1 = s_out['feat1'].shape[1]
        t_ch1 = t_out['feat1'].shape[1]

        s_ch2 = s_out['feat2'].shape[1]
        t_ch2 = t_out['feat2'].shape[1]

        s_ch3 = s_out['feat3'].shape[1]
        t_ch3 = t_out['feat3'].shape[1]

        print(f"📊 Channels detected:")
        print(f"   Level 1: Student {s_ch1} -> Teacher {t_ch1}")
        print(f"   Level 2: Student {s_ch2} -> Teacher {t_ch2}")
        print(f"   Level 3: Student {s_ch3} -> Teacher {t_ch3}")

        # 4. Створюємо адаптери на основі реальних чисел
        self.adapter1 = nn.Conv2d(s_ch1, t_ch1, 1)
        self.adapter2 = nn.Conv2d(s_ch2, t_ch2, 1)
        self.adapter3 = nn.Conv2d(s_ch3, t_ch3, 1)

    def forward(self, x):
        with torch.no_grad():
            t_out = self.teacher(x)
        s_out = self.student(x)

        # Деталі
        t1 = F.normalize(t_out['feat1'], p=2, dim=1)
        s1 = s_out['feat1']
        s1 = self.adapter1(s1)
        s1 = F.normalize(s1, p=2, dim=1)

        # Середній рівень
        t2 = F.normalize(t_out['feat2'], p=2, dim=1)
        s2 = s_out['feat2']
        s2 = self.adapter2(s2)
        s2 = F.normalize(s2, p=2, dim=1)

        # Глобальний рівень
        t3 = F.normalize(t_out['feat3'], p=2, dim=1)
        s3 = s_out['feat3']
        s3 = self.adapter3(s3)
        s3 = F.normalize(s3, p=2, dim=1)

        return [t1, t2, t3], [s1, s2, s3]

# UTILS
def save_checkpoint(model, optimizer, epoch, metric, path="best_model.pth"):
    torch.save({
        'epoch': epoch,
        'model_state': model.state_dict(), # Зберігаємо ПОВНУ систему
        'optimizer_state': optimizer.state_dict(),
        'best_roc_auc': metric
    }, path)
    mlflow.log_artifact(path)
    print(f"💾 Checkpoint saved! ROC AUC: {metric:.4f}")

def benchmark_model(model, device, input_shape=(1, 3, 224, 224)):
    # Тестуємо тільки студента
    student = model.student
    student.eval()

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = os.path.join(temp_dir, "temp.pth")
        torch.save(student.state_dict(), temp_path)
        size_mb = os.path.getsize(temp_path) / (1024 * 1024)

    dummy_input = torch.randn(input_shape).to(device)
    # Warmup
    with torch.no_grad():
        for _ in range(10): _ = student(dummy_input)

    # Timing
    if device.type == 'cuda': torch.cuda.synchronize()
    start = time.time()
    with torch.no_grad():
        for _ in range(100): _ = student(dummy_input)
    if device.type == 'cuda': torch.cuda.synchronize()
    end = time.time()

    avg_latency = ((end - start) / 100) * 1000
    print(f"📊 Benchmark: {size_mb:.2f} MB | {avg_latency:.2f} ms/img")
    return size_mb, avg_latency

# TRAIN LOOP
def train(config, model, train_loader, val_loader):
    mlflow.set_experiment(config['experiment']['name'])

    with mlflow.start_run(run_name=config['experiment'].get('run_name')):
        mlflow.log_artifact(__file__, artifact_path="code")
        mlflow.log_params(config['training'])

        epochs = config['training']['epochs']
        device = torch.device(config['training']['device'] if torch.cuda.is_available() else "cpu")
        patience = config['training']['patience']

        model = model.to(device)
        print(f"🚀 DEVICE: {device}")

        criterion = nn.MSELoss()
        optimizer = torch.optim.AdamW(
            model.student.parameters(),
            lr=config['training']['learning_rate'],
            weight_decay=config['training']['weight_decay']
        )
        scheduler = CosineAnnealingLR(optimizer, T_max=config['training']['epochs'], eta_min=1e-5)

        best_roc_auc = 0.0
        best_model_wts = copy.deepcopy(model.state_dict())
        epochs_no_improve = 0

        train_loss_list = []

        for epoch in range(epochs):
            # TRAIN
            model.student.train()
            train_loss = 0.0

            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")
            for batch in pbar:
                image = batch["image"].to(device)

                optimizer.zero_grad()

                # Тепер модель повертає СПИСКИ тензорів
                t_features, s_features = model(image)

                loss = 0.0
                for i in range(3):
                    loss += criterion(s_features[i], t_features[i])

                loss.backward()
                optimizer.step()

                train_loss += loss.item()
                pbar.set_postfix({'mse': f"{loss.item():.5f}"})

            avg_train_loss = train_loss / len(train_loader)
            scheduler.step()

            # VALIDATION
            model.eval()
            val_loss = 0.0 # Це просто для статистики
            anomaly_scores = []
            true_labels = []

            with torch.no_grad():
                for batch in tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]"):
                    image = batch["image"].to(device)
                    labels = batch['label'].cpu().numpy()

                    t_features, s_features = model(image)

                    loss = 0.0
                    for i in range(3):
                        loss += criterion(s_features[i], t_features[i])
                    val_loss += loss.item()

                    # Рахуємо карти аномалій для кожного рівня
                    maps = []
                    for i in range(3):
                        # Квадрат різниці
                        diff = torch.sum((t_features[i] - s_features[i]) ** 2, dim=1, keepdim=True)

                        diff = F.interpolate(diff, size=(224, 224), mode='bilinear', align_corners=False)
                        maps.append(diff)

                    anomaly_map = maps[0] + maps[1] + maps[2]
                    batch_scores = torch.amax(anomaly_map, dim=(1, 2, 3))
                    anomaly_scores.extend(batch_scores.cpu().numpy())

                    true_labels.extend(labels)

            avg_val_loss = val_loss / len(val_loader)

            # Розрахунок метрики
            try:
                current_roc_auc = roc_auc_score(true_labels, anomaly_scores)
            except ValueError:
                current_roc_auc = 0.5
                print("⚠️ ROC AUC Fail (Single class in val)")

            print(f"   Train MSE: {avg_train_loss:.5f} | Val MSE: {avg_val_loss:.5f}")
            print(f"   🔥 ROC AUC: {current_roc_auc:.4f}")

            # MLflow Logs
            mlflow.log_metrics({
                "train_mse": avg_train_loss,
                "val_mse": avg_val_loss,
                "val_roc_auc": current_roc_auc,
                "lr": optimizer.param_groups[0]['lr']
            }, step=epoch)

            train_loss_list.append(avg_train_loss)

            # === EARLY STOPPING ПО ROC AUC ===
            # Якщо AUC виріс - зберігаємось
            if current_roc_auc > best_roc_auc:
                best_roc_auc = current_roc_auc
                best_model_wts = copy.deepcopy(model.state_dict())
                epochs_no_improve = 0
                save_checkpoint(model, optimizer, epoch, current_roc_auc)
            else:
                epochs_no_improve += 1
                print(f"   ⏳ No improvement for {epochs_no_improve}/{patience} epochs")

            if epochs_no_improve >= patience:
                print(f"🛑 Early stopping triggered. Best ROC AUC: {best_roc_auc:.4f}")
                break
        # FINISH
        print(f"\n🏆 Training Finished! Best ROC AUC: {best_roc_auc:.4f}")

        # Завантажуємо найкращу версію
        model.load_state_dict(best_model_wts)

        # Benchmark
        size_mb, latency = benchmark_model(model, device)
        mlflow.log_metrics({"model_size_mb": size_mb, "latency_ms": latency})

        # Log Model
        mlflow.pytorch.log_model(model.student, "student_model")
        return train_loss_list, model


if __name__ == "__main__":
    config = load_config("config.yaml")
    torch.manual_seed(config['training']['seed'])
    np.random.seed(config['training']['seed'])

    # DATA SPLIT (Correct Stratified)
    train_df = full_dataset[full_dataset['split'] == 'train']
    test_df_full = full_dataset[full_dataset['split'] == 'test']

    final_test_df, val_df = train_test_split(
        test_df_full, test_size=0.20,
        stratify=test_df_full['label'],
        random_state=42, shuffle=True
    )

    print(f"📊 Train: {len(train_df)} | Val: {len(val_df)} | Hold-out Test: {len(final_test_df)}")

    # LOADERS
    train_ds = MVTecDataset(train_df, transform=train_transform)
    val_ds = MVTecDataset(val_df, transform=test_transform)

    train_loader = DataLoader(train_ds, batch_size=config['data']['batch_size'], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=config['data']['batch_size'], shuffle=False)

    # RUN
    model = StudentTeacherAD()
    train_history, final_model = train(config, model, train_loader, val_loader)