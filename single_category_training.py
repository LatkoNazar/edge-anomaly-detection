import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from tqdm import tqdm
from torchvision.models import mobilenet_v3_large, MobileNet_V3_Large_Weights
from torchvision.models.feature_extraction import create_feature_extractor
import yaml
import copy
import tempfile
import time
import mlflow
import mlflow.pytorch
import albumentations as A
from albumentations.pytorch import ToTensorV2

# Імпорт твого датасету
from dataset_prep import full_dataset, MVTecDataset

# ==========================================
# 1. НАЛАШТУВАННЯ
# ==========================================
CATEGORY = "carpet"
full_dataset = full_dataset[full_dataset["category"] == CATEGORY]
print(f"📦 Filtered dataset for: {CATEGORY} | Total samples: {len(full_dataset)}")

IM_SIZE = 256
CROP_SIZE = 224
mean = (0.485, 0.456, 0.406)
std = (0.229, 0.224, 0.225)

# 🔥 ПРАВИЛЬНІ АУГМЕНТАЦІЇ ДЛЯ ГВИНТІВ
# Ми прибрали Rotate/Flip, бо гвинти мають фіксовану орієнтацію.
# Залишили тільки легкі зміни яскравості та шум.
train_transforms = A.Compose([
    A.Resize(height=IM_SIZE, width=IM_SIZE),
    A.CenterCrop(height=CROP_SIZE, width=CROP_SIZE),
    
    # Тільки безпечні зміни для текстури
    A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.5),
    A.GaussNoise(var_limit=(10.0, 30.0), mean=0, p=0.3),
    A.GaussianBlur(blur_limit=(3, 5), p=0.2),
    
    A.Normalize(mean=mean, std=std),
    ToTensorV2()
])

val_transforms = A.Compose([
    A.Resize(height=IM_SIZE, width=IM_SIZE),
    A.CenterCrop(height=CROP_SIZE, width=CROP_SIZE),
    A.Normalize(mean=mean, std=std),
    ToTensorV2()
])

def load_config(config_path="config.yaml"):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    
    # ⚡ Встановлюємо дефолтні значення, якщо їх немає в YAML
    if 'scheduler' not in config:
        config['scheduler'] = {'T_0': 10, 'T_mult': 2, 'eta_min': 1e-6}
    
    if 'grad_clip' not in config['training']:
        config['training']['grad_clip'] = 1.0
        
    if config['training']['epochs'] < 50:
        print("⚠️ Boosting epochs to 100 for better convergence.")
        config['training']['epochs'] = 100
        
    config['data']['batch_size'] = 16
    return config

def init_weights(m):
    if isinstance(m, nn.Conv2d):
        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
    elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
        nn.init.constant_(m.weight, 1)
        nn.init.constant_(m.bias, 0)

# ==========================================
# 2. МОДЕЛЬ
# ==========================================
class StudentTeacherAD(nn.Module):
    def __init__(self):
        super().__init__()
        # Teacher (Frozen)
        self.teacher_base = mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.DEFAULT)
        self.teacher_base.eval()
        for param in self.teacher_base.parameters():
            param.requires_grad = False

        # Student (Trainable)
        self.student_base = mobilenet_v3_large(weights=None)
        self.student_base.apply(init_weights)

        self.nodes = {'features.3': 'f1', 'features.6': 'f2', 'features.12': 'f3'}
        self.teacher = create_feature_extractor(self.teacher_base, return_nodes=self.nodes)
        self.student = create_feature_extractor(self.student_base, return_nodes=self.nodes)

        # Auto-detect channels
        with torch.no_grad():
            dummy_in = torch.zeros(1, 3, 224, 224)
            dummy_out = self.student(dummy_in)
        
        c1 = dummy_out['f1'].shape[1]
        c2 = dummy_out['f2'].shape[1]
        c3 = dummy_out['f3'].shape[1]
        print(f"📊 Channels: {c1}, {c2}, {c3}")

        # Adapters with BN
        self.adapter1 = nn.Sequential(nn.Conv2d(c1, c1, 1, bias=False), nn.BatchNorm2d(c1))
        self.adapter2 = nn.Sequential(nn.Conv2d(c2, c2, 1, bias=False), nn.BatchNorm2d(c2))
        self.adapter3 = nn.Sequential(nn.Conv2d(c3, c3, 1, bias=False), nn.BatchNorm2d(c3))

    def forward(self, x):
        with torch.no_grad():
            t_out = self.teacher(x)
        s_out = self.student(x)

        # L2 Normalization
        t1 = F.normalize(t_out['f1'], p=2, dim=1)
        s1 = F.normalize(self.adapter1(s_out['f1']), p=2, dim=1)

        t2 = F.normalize(t_out['f2'], p=2, dim=1)
        s2 = F.normalize(self.adapter2(s_out['f2']), p=2, dim=1)

        t3 = F.normalize(t_out['f3'], p=2, dim=1)
        s3 = F.normalize(self.adapter3(s_out['f3']), p=2, dim=1)

        return [t1, t2, t3], [s1, s2, s3]

# ==========================================
# 3. ANOMALY SCORING (GAUSSIAN BLUR)
# ==========================================
def get_anomaly_map(t_feats, s_feats, device):
    maps = []
    weights = [0.5, 0.4, 0.1]
    
    for i in range(3):
        diff = torch.mean((t_feats[i] - s_feats[i])**2, dim=1, keepdim=True)
        diff = F.interpolate(diff, size=(CROP_SIZE, CROP_SIZE), mode='bilinear', align_corners=False)
        maps.append(diff * weights[i])
    
    anomaly_map = sum(maps)

    # Fast Gaussian Blur via Conv2d
    sigma = 4
    k = 2 * int(4 * sigma + 0.5) + 1
    x = torch.arange(k, device=device).float() - (k - 1) / 2
    g = torch.exp(-x.pow(2) / (2 * sigma ** 2))
    g = g / g.sum()
    kernel = (g.view(1, 1, -1, 1) * g.view(1, 1, 1, -1))
    
    anomaly_map = F.conv2d(anomaly_map, kernel, padding=k//2)
    return anomaly_map

def compute_anomaly_score(anomaly_map):
    # Balanced score: Max Peak + Mean Area
    max_score = torch.amax(anomaly_map, dim=(1,2,3))
    mean_score = torch.mean(anomaly_map, dim=(1,2,3))
    return 0.5 * max_score + 0.5 * mean_score

def benchmark_model(model, device, input_shape=(1, 3, 224, 224)):
    student = model.student
    student.eval()
    dummy_input = torch.randn(input_shape).to(device)
    
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = os.path.join(temp_dir, "temp.pth")
        torch.save(student.state_dict(), temp_path)
        size_mb = os.path.getsize(temp_path) / (1024 * 1024)

    if device.type == 'cuda': torch.cuda.synchronize()
    start = time.time()
    with torch.no_grad():
        for _ in range(50): _ = student(dummy_input)
    if device.type == 'cuda': torch.cuda.synchronize()
    
    latency = ((time.time() - start) / 50) * 1000
    return size_mb, latency

# ==========================================
# 4. ТРЕНУВАННЯ
# ==========================================
def train_category(config):
    mlflow.set_experiment(f"Stable_{CATEGORY}_Final")
    device = torch.device(config['training']['device'] if torch.cuda.is_available() else "cpu")
    print(f"🖥️ Device: {device}")

    # Split
    train_df = full_dataset[full_dataset['split'] == 'train']
    test_df_full = full_dataset[full_dataset['split'] == 'test']
    
    # 50% for val to have stable metrics
    _, val_df = train_test_split(test_df_full, test_size=0.5, stratify=test_df_full['label'], random_state=42)
    
    print(f"📊 Train: {len(train_df)} | Val: {len(val_df)}")

    train_ds = MVTecDataset(train_df, transform=train_transforms)
    val_ds = MVTecDataset(val_df, transform=val_transforms)

    train_loader = DataLoader(train_ds, batch_size=config['data']['batch_size'], shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=config['data']['batch_size'], shuffle=False, num_workers=0)

    model = StudentTeacherAD().to(device)
    
    # Optimizer & Scheduler
    optimizer = torch.optim.AdamW(model.student.parameters(), 
                                  lr=config['training']['learning_rate'], 
                                  weight_decay=config['training']['weight_decay'])
    
    # Безпечне отримання параметрів шедулера
    sched_conf = config.get('scheduler', {'T_0': 10, 'T_mult': 2, 'eta_min': 1e-6})
    scheduler = CosineAnnealingWarmRestarts(optimizer, 
                                            T_0=sched_conf['T_0'], 
                                            T_mult=sched_conf['T_mult'], 
                                            eta_min=sched_conf['eta_min'])

    best_auc = 0.0
    best_model_wts = copy.deepcopy(model.student.state_dict())
    
    with mlflow.start_run():
        for epoch in range(config['training']['epochs']):
            model.train()
            train_loss = 0
            
            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}")
            for batch in pbar:
                img = batch['image'].to(device)
                optimizer.zero_grad()
                
                t_f, s_f = model(img)
                
                # Hybrid Loss (MSE on normalized vectors)
                loss = sum(F.mse_loss(s, t) for s, t in zip(s_f, t_f))
                
                loss.backward()
                
                # Safe Gradient Clipping
                nn.utils.clip_grad_norm_(model.student.parameters(), config['training']['grad_clip'])
                
                optimizer.step()
                train_loss += loss.item()
                pbar.set_postfix({'loss': f"{loss.item():.5f}"})
            
            scheduler.step()
            
            # Validation
            model.eval()
            scores, labels = [], []
            with torch.no_grad():
                for batch in val_loader:
                    img = batch['image'].to(device)
                    lbl = batch['label']
                    
                    t_f, s_f = model(img)
                    amap = get_anomaly_map(t_f, s_f, device)
                    sc = compute_anomaly_score(amap)
                    
                    scores.extend(sc.cpu().numpy())
                    labels.extend(lbl.numpy())

            try:
                auc = roc_auc_score(labels, scores)
                print(f"   Val AUC: {auc:.4f} (Best: {best_auc:.4f})")
                mlflow.log_metric("auc", auc, step=epoch)
                
                if auc > best_auc:
                    best_auc = auc
                    best_model_wts = copy.deepcopy(model.student.state_dict())
                    torch.save(model.student.state_dict(), f"best_student_{CATEGORY}.pth")
                    print("   🔥 New Best Model!")
            except:
                pass

    print(f"\n🏆 Best AUC: {best_auc:.4f}")
    
    # Benchmark
    model.student.load_state_dict(best_model_wts)
    size_mb, latency = benchmark_model(model, device)
    print(f"⚡ Size: {size_mb:.2f} MB | Latency: {latency:.2f} ms")

if __name__ == "__main__":
    cfg = load_config("config.yaml")
    torch.manual_seed(cfg['training']['seed'])
    np.random.seed(cfg['training']['seed'])
    
    train_category(cfg)