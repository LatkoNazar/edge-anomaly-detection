import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.models import resnet18, ResNet18_Weights, mobilenet_v3_large
from torchvision.models.feature_extraction import create_feature_extractor
import random
import numpy as np
from tqdm import tqdm
import os
import yaml

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, precision_recall_curve

# Імпорт твого датасету
from dataset_prep import full_dataset, MVTecDataset, train_transform, test_transform

# ==========================================
# ЗАВАНТАЖЕННЯ КОНФІГУ
# ==========================================
def load_config(config_path="config.yaml"):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config

if os.path.exists("config.yaml"):
    config = load_config()
else:
    raise FileNotFoundError("❌ config.yaml not found!")

# Витягуємо параметри
BATCH_SIZE = config['data']['batch_size']
EPOCHS = config['training']['epochs']
LR = config['training']['learning_rate']
SEED = config['training']['seed']
DEVICE = config['training']['device'] if torch.cuda.is_available() else "cpu"
NUM_WORKERS = config['data'].get('num_workers', 0) # 0 для Windows безпечніше

print(f"⚙️ CONFIG LOADED: Epochs={EPOCHS}, BS={BATCH_SIZE}, Device={DEVICE}, LR={LR}")

# Фіксуємо Seed для відтворюваності
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

CATEGORIES = full_dataset['category'].unique().tolist()

# ==========================================
# МОДЕЛЬ (UnifiedController)
# ==========================================
class UnifiedController(nn.Module):
    def __init__(self, categories):
        super().__init__()
        self.categories = categories

        # ВЧИТЕЛЬ ResNet18
        self.teacher = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.teacher.eval()
        for p in self.teacher.parameters(): p.requires_grad = False

        # СТУДЕНТ MobileNetV3
        self.student = mobilenet_v3_large(weights=None)

        # Екстрактори
        self.t_nodes = {'layer1': 'f1', 'layer2': 'f2', 'layer3': 'f3'}
        self.s_nodes = {'features.3': 'f1', 'features.6': 'f2', 'features.12': 'f3'}

        self.teacher_ext = create_feature_extractor(self.teacher, return_nodes=self.t_nodes)
        self.student_ext = create_feature_extractor(self.student, return_nodes=self.s_nodes)

        # АДАПТЕРИ
        self.adapters = nn.ModuleDict()
        for cat in categories:
            self.adapters[cat] = nn.ModuleList([
            # Level 1: 24 -> 64
            nn.Sequential(
                nn.Conv2d(24, 64, 1, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True)
            ),
            # Level 2: 40 -> 128
            nn.Sequential(
                nn.Conv2d(40, 128, 1, bias=False),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True)
            ),
            # Level 3: 112 -> 256
            nn.Sequential(
                nn.Conv2d(112, 256, 1, bias=False),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True)
            )
        ])

    def forward(self, x, category_name):
        with torch.no_grad():
            t_out = self.teacher_ext(x)
        s_out = self.student_ext(x)

        if category_name not in self.adapters:
            raise ValueError(f"Category '{category_name}' not found!")
        current_adapters = self.adapters[category_name]

        # Mapping & Normalization
        t1 = F.normalize(t_out['f1'], p=2, dim=1)
        s1 = F.normalize(current_adapters[0](s_out['f1']), p=2, dim=1)

        t2 = F.normalize(t_out['f2'], p=2, dim=1)
        s2 = F.normalize(current_adapters[1](s_out['f2']), p=2, dim=1)

        t3 = F.normalize(t_out['f3'], p=2, dim=1)
        s3 = F.normalize(current_adapters[2](s_out['f3']), p=2, dim=1)
        return [t1, t2, t3], [s1, s2, s3]


# ==========================================
# ВАЛІДАЦІЙНІ ДАНІ
# ==========================================
def get_val_loaders(categories, val_size=0.2):
    val_loaders = {}
    print("🔍 Splitting Test set for Validation...")

    for cat in categories:
        cat_test_df = full_dataset[(full_dataset['split'] == 'test') & (full_dataset['category'] == cat)]
        try:
            val_df, _ = train_test_split(cat_test_df, train_size=val_size,
                                          stratify=cat_test_df['label'], random_state=SEED)
        except ValueError:
            val_df = cat_test_df.iloc[:max(1, int(len(cat_test_df)*val_size))]

        ds = MVTecDataset(val_df, transform=test_transform)
        val_loaders[cat] = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    return val_loaders

# ==========================================
# ОЦІНКА (AUC, F1, PRECISION)
# ==========================================
def evaluate(model, val_loaders):
    model.eval()

    all_aucs = []
    all_f1s = []
    all_precisions = []

    print("\n📊 Starting Evaluation...")

    with torch.no_grad():
        for cat, loader in val_loaders.items():
            preds = []
            targets = []

            for batch in loader:
                images = batch['image'].to(DEVICE)
                labels = batch['label'].numpy()

                t_feats, s_feats = model(images, category_name=cat)

                # Anomaly Score
                batch_score = 0
                for t, s in zip(t_feats, s_feats):
                    diff = torch.sum((t - s) ** 2, dim=(1, 2, 3))
                    batch_score += diff

                preds.extend(batch_score.cpu().numpy())
                targets.extend(labels)

            # ДІАГНОСТИКА
            unique_classes = np.unique(targets)
            if len(unique_classes) < 2:
                print(f"⚠️ Skipping category '{cat}': Only one class present ({unique_classes})")
                continue

            try:
                # AUC
                auc = roc_auc_score(targets, preds)
                all_aucs.append(auc)

                # F1 & Precision
                precision, recall, thresholds = precision_recall_curve(targets, preds)
                f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)

                best_idx = np.argmax(f1_scores)
                best_f1 = f1_scores[best_idx]
                best_prec = precision[best_idx]

                all_f1s.append(best_f1)
                all_precisions.append(best_prec)

            except Exception as e:
                print(f"❌ Error calculating metrics for {cat}: {e}")

    model.train()

    # Якщо список порожній (наприклад, валідація не вдалася ніде), повертаємо нулі
    if not all_aucs:
        print("⚠️ WARNING: No metrics calculated! Check your validation split.")
        return 0.5, 0.0, 0.0

    mean_auc = np.mean(all_aucs)
    mean_f1 = np.mean(all_f1s)
    mean_prec = np.mean(all_precisions)

    return mean_auc, mean_f1, mean_prec

# ==========================================
# SMART DATA LOADER
# ==========================================
class SmartBatchLooper:
    def __init__(self, categories, batch_size):
        self.categories = categories
        self.batch_size = batch_size
        self.loaders = {}
        self.iterators = {}
        self.lengths = {}

        print("📦 Creating Smart Loaders...")
        for cat in categories:
            df = full_dataset[(full_dataset['split'] == 'train') & (full_dataset['category'] == cat)]
            if len(df) == 0: continue

            ds = MVTecDataset(df, transform=train_transform)
            self.loaders[cat] = DataLoader(ds, batch_size=batch_size, shuffle=True,
                                           drop_last=True, num_workers=NUM_WORKERS)
            self.lengths[cat] = len(self.loaders[cat])

        self.total_batches = sum(self.lengths.values())
        print(f"📊 Total batches per epoch: {self.total_batches}")

    def __iter__(self):
        self.iterators = {cat: iter(loader) for cat, loader in self.loaders.items()}
        tasks = []
        for cat, length in self.lengths.items():
            tasks.extend([cat] * length)
        random.shuffle(tasks)

        for cat in tasks:
            try:
                batch = next(self.iterators[cat])
                yield batch, cat
            except StopIteration:
                continue

    def __len__(self):
        return self.total_batches

# ==========================================
# ФУНКЦІЯ ЗБЕРЕЖЕННЯ (FP16)
# ==========================================
def save_compressed(model, path):
    # Зберігаємо тільки те, що треба, і в FP16
    state_dict = model.state_dict()
    clean_state = {k: v.half() for k, v in state_dict.items() if 'teacher' not in k}
    torch.save(clean_state, path)
    size = os.path.getsize(path) / (1024*1024)
    print(f"💾 Saved compressed model: {size:.2f} MB")

# ==========================================
# ТРЕНУВАННЯ
# ==========================================
def train_smart_batches():
    model = UnifiedController(CATEGORIES).to(DEVICE)

    optimizer = torch.optim.SGD(filter(lambda p: p.requires_grad, model.parameters()),
                                lr=LR, momentum=0.9, weight_decay=config['training']['weight_decay'])

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.MSELoss()

    smart_loader = SmartBatchLooper(CATEGORIES, BATCH_SIZE)
    val_loaders = get_val_loaders(CATEGORIES, val_size=0.2)

    print(f"🚀 Starting Unified Training...")

    best_auc = 0.0
    best_f1 = 0.0

    for epoch in range(EPOCHS):
        model.student.train()
        total_loss = 0

        pbar = tqdm(smart_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")

        for batch, category_name in pbar:
            images = batch['image'].to(DEVICE)

            optimizer.zero_grad()
            t_feats, s_feats = model(images, category_name=category_name)

            loss = 0
            for t, s in zip(t_feats, s_feats):
                loss += criterion(t, s)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix({'loss': f"{loss.item():.4f}", 'cat': category_name})

        scheduler.step()

        # --- VALIDATION ---
        if (epoch + 1) % 2 == 0:
            print("\n🔍 Validating...")
            # Отримуємо всі три метрики
            val_auc, val_f1, val_prec = evaluate(model, val_loaders)

            print(f"📊 Epoch {epoch+1} Stats:")
            print(f"   ⭐️ AUC:       {val_auc:.4f}")
            print(f"   🎯 F1-Score:  {val_f1:.4f}")
            print(f"   💎 Precision: {val_prec:.4f}")

            if val_auc > best_auc:
                best_auc = val_auc
                best_f1 = val_f1
                save_compressed(model, "best_unified_model.pth")
                print(f"🔥 New Best Model Saved!")

    print("🏆 Training Finished!")
    final_name = "final_unified_model.pth"
    save_compressed(model, final_name)

if __name__ == "__main__":
    train_smart_batches()