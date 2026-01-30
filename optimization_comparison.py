import torch
import time
import numpy as np
from torchmetrics.classification import BinaryAUROC, BinaryF1Score, BinaryPrecision, BinaryRecall
from anomalib.models import EfficientAd
from pathlib import Path
from anomalib.data import MVTecAD
from anomalib.models.image.efficient_ad.torch_model import EfficientAdModelSize

# Дозволяємо безпечне завантаження ваг EfficientAD
torch.serialization.add_safe_globals([EfficientAdModelSize])

def benchmark_model(model, dataloader, device, desc="Model"):
    model.to(device)
    model.eval()
    
    # Ініціалізація метрик
    auroc_metric = BinaryAUROC().to(device)
    f1_metric = BinaryF1Score().to(device)
    precision_metric = BinaryPrecision().to(device)
    recall_metric = BinaryRecall().to(device)
    
    # Скидаємо стан на випадок повторного використання (хоча тут вони створюються заново)
    auroc_metric.reset()
    
    latencies = []
    print(f"🚀 Тестуємо: {desc} на {device}...")
    
    with torch.no_grad():
        # Warm-up
        for _ in range(5):
            _ = model(torch.randn(1, 3, 256, 256).to(device))
            
        for batch in dataloader:
            images = batch["image"].to(device)
            labels = batch["gt_label"].to(device)
            
            start_time = time.perf_counter()
            predictions = model(images)
            end_time = time.perf_counter()
            
            latencies.append((end_time - start_time) * 1000)
            
            if isinstance(predictions, tuple):
                pred_scores = predictions[1] 
            else:
                pred_scores = predictions

            # КРИТИЧНО: Приведення до float та flattening
            pred_scores = pred_scores.flatten().float() 
            labels = labels.flatten().long() # Мітки зазвичай цілі числа
                
            auroc_metric.update(pred_scores, labels)
            f1_metric.update(pred_scores, labels)
            precision_metric.update(pred_scores, labels)
            recall_metric.update(pred_scores, labels)

    results = {
        "ROC_AUC": auroc_metric.compute().item(),
        "F1": f1_metric.compute().item(),
        "Precision": precision_metric.compute().item(),
        "Recall": recall_metric.compute().item(),
        "Latency (ms)": np.mean(latencies),
        "FPS": 1000 / np.mean(latencies)
    }
    
    return results

if __name__ == '__main__':
    torch.set_float32_matmul_precision('high') # Більше швидкості для RTX 3050

    datamodule = MVTecAD(
        root="./data",
        category="bottle",
        train_batch_size=1,
        eval_batch_size=16,
        num_workers=0
    )
    datamodule.setup()

    # 1. Створюємо модель
    model = EfficientAd()

    # 2. КРИТИЧНО: Завантажуємо ваги з вашого стисненого файлу
    ckpt_path = "Compressed_Models/GPU/bottle/bottle_efficientad_gpu.ckpt"
    if Path(ckpt_path).exists():
        print(f"✅ Завантажуємо навчені ваги з {ckpt_path}")
        checkpoint = torch.load(ckpt_path, map_location="cuda")
        model.load_state_dict(checkpoint["state_dict"])
    else:
        print("⚠️ УВАГА: Файл з вагами не знайдено! Тестування на рандомних вагах.")

    # 3. Виконуємо бенчмарк для GPU
    gpu_results = benchmark_model(
        model,
        datamodule.test_dataloader(),
        device="cuda",
        desc="GPU Optimized (FP32)"
    )

    # 4. Виконуємо бенчмарк для CPU (для порівняння)
    cpu_results = benchmark_model(
        model,
        datamodule.test_dataloader(),
        device="cpu",
        desc="CPU Standard"
    )

    # Вивід красивої таблиці
    print("\n" + "="*50)
    print(f"{'Метрика':<20} | {'GPU (RTX 3050)':<15} | {'CPU':<15}")
    print("-"*50)
    for key in gpu_results.keys():
        print(f"{key:<20} | {gpu_results[key]:<15.4f} | {cpu_results[key]:<15.4f}")
    print("="*50)