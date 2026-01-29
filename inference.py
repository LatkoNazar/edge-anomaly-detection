import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, precision_recall_curve, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from torchvision.models.feature_extraction import create_feature_extractor
import yaml
import os

# Імпорт твого датасету
from dataset_prep import full_dataset, MVTecDataset, test_transform

# ==========================================
# 1. ТОЙ САМИЙ КЛАС МОДЕЛІ (Має бути ідентичним train.py)
# ==========================================
class StudentTeacherAD(nn.Module):
    def __init__(self):
        super().__init__()
        # Teacher
        self.teacher_base = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
        self.teacher_base.eval()
        for param in self.teacher_base.parameters():
            param.requires_grad = False

        # Student
        self.student_base = efficientnet_b0(weights=None)

        # 🛠️ ЗМІНА: Використовуємо шари, які відповідають каналам 80 і 192 у EfficientNet-B0
        self.return_nodes = {
            'features.2': 'feat1',  # 24 канали (співпадає)
            'features.4': 'feat2',  # 80 каналів (було features.4)
            'features.6': 'feat3'   # 192 канали (було features.6)
        }

        self.teacher = create_feature_extractor(self.teacher_base, return_nodes=self.return_nodes)
        self.student = create_feature_extractor(self.student_base, return_nodes=self.return_nodes)

        # Adapters (Hardcoded під твій чекпоінт)
        self.adapter1 = nn.Conv2d(24, 24, 1)    # Тут все ок
        self.adapter2 = nn.Conv2d(80, 80, 1)    # ⚠️ Змінив 40 -> 80 (згідно помилки)
        self.adapter3 = nn.Conv2d(192, 192, 1)  # ⚠️ Змінив 112 -> 192 (згідно помилки)

    def forward(self, x):
        with torch.no_grad():
            t_out = self.teacher(x)
        s_out = self.student(x)

        t1 = F.normalize(t_out['feat1'], p=2, dim=1)
        s1 = F.normalize(self.adapter1(s_out['feat1']), p=2, dim=1)

        t2 = F.normalize(t_out['feat2'], p=2, dim=1)
        s2 = F.normalize(self.adapter2(s_out['feat2']), p=2, dim=1)

        t3 = F.normalize(t_out['feat3'], p=2, dim=1)
        s3 = F.normalize(self.adapter3(s_out['feat3']), p=2, dim=1)

        return [t1, t2, t3], [s1, s2, s3]

# ==========================================
# 2. ФУНКЦІЯ ТЕСТУВАННЯ
# ==========================================
def run_inference(model, loader, device):
    model.eval()
    anomaly_scores = []
    true_labels = []
    
    print("🔍 Running Inference...")
    with torch.no_grad():
        for batch in tqdm(loader):
            image = batch["image"].to(device)
            labels = batch['label'].cpu().numpy()

            t_features, s_features = model(image)

            # Рахуємо карту аномалій
            maps = []
            for i in range(3):
                diff = torch.sum((t_features[i] - s_features[i]) ** 2, dim=1, keepdim=True)
                diff = F.interpolate(diff, size=(224, 224), mode='bilinear', align_corners=False)
                maps.append(diff)

            # Сумуємо карти
            anomaly_map = maps[0] + maps[1] + maps[2]
            
            # Max score по зображенню
            batch_scores = torch.amax(anomaly_map, dim=(1, 2, 3))
            
            anomaly_scores.extend(batch_scores.cpu().numpy())
            true_labels.extend(labels)
            
    return np.array(true_labels), np.array(anomaly_scores)

# ==========================================
# ОСНОВНИЙ БЛОК
# ==========================================
if __name__ == "__main__":
    # Налаштування
    MODEL_PATH = "Edge-Optimization_mlruns_2_1ef077ee474c44e3b172f8d5d6f11277_artifacts_best_model.pth"  # Перевір, чи файл лежить поруч!
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    BATCH_SIZE = 32

    print(f"🚀 Using Device: {DEVICE}")

    # Завантажуємо Тільки TEST Split
    test_df = full_dataset[full_dataset['split'] == 'test']
    print(f"📊 Test Samples: {len(test_df)}")

    test_ds = MVTecDataset(test_df, transform=test_transform)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    # Ініціалізуємо модель
    model = StudentTeacherAD().to(DEVICE)

    # Завантажуємо ваги
    if os.path.exists(MODEL_PATH):
        print(f"📥 Loading checkpoint: {MODEL_PATH}")
        checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)

        # Обробка ключів (залежить від того, як ти зберігав)
        if 'model_state' in checkpoint:
            model.load_state_dict(checkpoint['model_state'])
        elif 'student_state_dict' in checkpoint:
            # Якщо ти зберігав тільки студента, треба завантажити його окремо
            model.student.load_state_dict(checkpoint['student_state_dict'])
        else:
            model.load_state_dict(checkpoint) # "Сирий" dict

        print("✅ Model loaded successfully!")
    else:
        print(f"❌ Error: Model file '{MODEL_PATH}' not found!")
        exit()

    # Запускаємо тест
    y_true, y_scores = run_inference(model, test_loader, DEVICE)

    # Рахуємо метрики
    roc_auc = roc_auc_score(y_true, y_scores)
    print(f"\n🏆 Final Test ROC AUC: {roc_auc:.4f}")

    # Знаходимо найкращий поріг (Optimal Threshold) через F1-score
    precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx]

    print(f"⚖️ Optimal Threshold: {best_threshold:.4f}")
    print(f"🎯 Best F1 Score: {f1_scores[best_idx]:.4f}")

    # Матриця плутанини (Confusion Matrix)
    y_pred = (y_scores > best_threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)

    print("\n🔢 Confusion Matrix:")
    print(cm)
    print("( Row 0: Normal | Row 1: Anomaly )")

    # Малюємо матрицю
    plt.figure(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Good", "Anomaly"])
    disp.plot(cmap='Blues')
    plt.title(f"Test Confusion Matrix\nAUC: {roc_auc:.3f}")
    plt.savefig("test_result_matrix.png")
    print("\n🖼️ Saved confusion matrix to 'test_result_matrix.png'")