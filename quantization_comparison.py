import torch
import torch.nn.functional as F
import time
import numpy as np
import openvino as ov
import pandas as pd
import os
import gc
from pathlib import Path
from torchmetrics.classification import BinaryAUROC, BinaryF1Score, BinaryPrecision, BinaryRecall
from anomalib.data import MVTecAD

# Список усіх категорій
ALL_CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid",
    "hazelnut", "leather", "metal_nut", "pill", "screw",
    "tile", "toothbrush", "transistor", "wood", "zipper"
]

def get_model_size_mb(model_xml_path):
    """Рахує розмір .xml + .bin"""
    try:
        xml_size = os.path.getsize(model_xml_path)
        bin_path = model_xml_path.with_suffix(".bin")
        bin_size = os.path.getsize(bin_path) if bin_path.exists() else 0
        return (xml_size + bin_size) / (1024 * 1024)
    except:
        return 0.0

def benchmark_category(category, device_name="CPU"):
    print(f"\n🔍 Processing: {category.upper()}...")
    
    # 1. Шлях до моделі
    base_path = Path(f"./Quantized_Models/OpenVINO_INT8/{category}")
    xml_files = list(base_path.rglob("*.xml"))
    
    if not xml_files:
        print(f"⚠️ Модель не знайдена. Skipping.")
        return None

    model_path = xml_files[0]
    model_size = get_model_size_mb(model_path)
    
    # 2. OpenVINO
    core = ov.Core()
    model = core.read_model(model=model_path)
    compiled_model = core.compile_model(model=model, device_name=device_name)
    
    # Output layer
    output_layer = None
    for output in compiled_model.outputs:
        if len(output.partial_shape) <= 2:
            output_layer = output
            break
    if output_layer is None:
        output_layer = compiled_model.output(0)

    # 3. Data
    try:
        datamodule = MVTecAD(root="./data", category=category, eval_batch_size=1, num_workers=0)
        datamodule.setup()
        dataloader = datamodule.test_dataloader()
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return None

    # 4. Метрики
    auroc = BinaryAUROC()
    f1 = BinaryF1Score()
    precision = BinaryPrecision()
    recall = BinaryRecall()
    
    latencies = []

    # Warmup
    print("🔥 Warming up...", end="\r")
    dummy = np.random.rand(1, 3, 256, 256).astype(np.float32)
    for _ in range(5): compiled_model([dummy])

    print("🚀 Benchmarking...", end="\r")
    
    for batch in dataloader:
        img = batch["image"]
        lbl = batch["gt_label"]

        if img.shape[-1] != 256:
            img = F.interpolate(img, size=(256, 256), mode='bilinear', align_corners=False)

        input_data = img.numpy()

        # Timer
        t0 = time.perf_counter()
        res = compiled_model([input_data])
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000)

        # Score extraction
        score = res[output_layer]
        score = torch.tensor(score).flatten()
        if score.shape[0] > lbl.shape[0]: score = score[:lbl.shape[0]]

        # Update metrics
        auroc.update(score, lbl)
        f1.update(score, lbl)
        precision.update(score, lbl)
        recall.update(score, lbl)

    # Compute
    try:
        val_auc = auroc.compute().item()
        val_f1 = f1.compute().item()
        val_prec = precision.compute().item()
        val_rec = recall.compute().item()
    except:
        val_auc = val_f1 = val_prec = val_rec = 0.0

    # Cleanup
    del compiled_model, core
    gc.collect()

    # ПОВЕРТАЄМО СЛОВНИК (РЯДОК ТАБЛИЦІ)
    return {
        "Model (Class)": category,      # Рядок
        "Size (MB)": round(model_size, 2), # Колонка 1
        "Latency (ms)": round(np.mean(latencies), 2), # Колонка 2
        "FPS": round(1000 / np.mean(latencies), 1),   # Колонка 3
        "ROC_AUC": round(val_auc, 4),    # Колонка 4
        "F1 Score": round(val_f1, 4),    # Колонка 5
        "Precision": round(val_prec, 4), # Колонка 6
        "Recall": round(val_rec, 4)      # Колонка 7
    }

def run_full_benchmark():
    results = []
    print("="*100)
    print("📊 FULL SYSTEM BENCHMARK")
    print("="*100)

    for cat in ALL_CATEGORIES:
        res = benchmark_category(cat)
        if res:
            results.append(res)
            print(f"✅ {cat:<12} | FPS: {res['FPS']:<5} | F1: {res['F1 Score']:.3f}")

    if results:
        # 1. Створення DataFrame
        df = pd.DataFrame(results)
        
        # 2. Сортування колонок (щоб було красиво)
        cols = ["Model (Class)", "Size (MB)", "Latency (ms)", "FPS", "ROC_AUC", "F1 Score", "Precision", "Recall"]
        df = df[cols]
        
        # 3. Додавання рядка "AVERAGE"
        # Рахуємо середнє тільки для числових колонок
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        mean_values = df[numeric_cols].mean().round(4)
        
        # Створюємо рядок "Average"
        avg_row = pd.DataFrame([mean_values])
        avg_row["Model (Class)"] = "SYSTEM AVERAGE" # Назва рядка
        
        # Об'єднуємо основну таблицю і рядок середнього
        df_final = pd.concat([df, avg_row], ignore_index=True)
        # Переконаємося, що колонки в правильному порядку
        df_final = df_final[cols]

        print("\n" + "="*100)
        print("🏆 FINAL RESULTS TABLE (Rows=Models, Cols=Metrics)")
        print("="*100)
        
        # Налаштування відображення
        pd.set_option('display.max_columns', None)
        pd.set_option('display.width', 1000)
        pd.set_option('display.colheader_justify', 'center')
        
        print(df_final.to_string(index=False))
        
        # Збереження
        df_final.to_csv("benchmark_final_report.csv", index=False)
        print("\n💾 Saved to: benchmark_final_report.csv")

if __name__ == '__main__':
    run_full_benchmark()