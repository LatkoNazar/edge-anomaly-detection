import os
import sys
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score, recall_score
import onnxruntime as ort

CURRENT_SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = CURRENT_SCRIPT_PATH.parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.inferences.inference_onnx import OnnxInference

DATA_DIR = PROJECT_ROOT / "data"
CATEGORIES = [d.name for d in DATA_DIR.iterdir() if d.is_dir() and not d.name.startswith('.')]



DEVICES = ["CPU"]
available_providers = ort.get_available_providers()
print(f"🖥️ Доступні провайдери ONNX: {available_providers}")

if 'CUDAExecutionProvider' in available_providers:
    DEVICES.append("CUDA")
else:
    print("⚠️ CUDAExecutionProvider не знайдено!")



def calibrate_model(model, image_dir):
    print(f"Калібрування {model.__class__.__name__}...")
    images = list(image_dir.glob('*.png')) + list(image_dir.glob('*.jpg'))
    if not images:
        print(f"Немає зображень для калібрування в {image_dir}")
        return False

    # Використовуємо перші 50 зображень для розрахунку порогу
    scores = []
    for img in images[:100]:
        score, _ = model.predict(str(img))
        scores.append(score)

    model.set_threshold(np.mean(scores) + 3 * np.std(scores))
    print(f"Поріг встановлено: {model.threshold:.4f}")
    return True

def run_benchmark(model, test_dir, category, device, precision):
    y_true, y_pred, latencies, scores_list = [], [], [], []

    image_paths = list(test_dir.rglob('*.*'))
    image_paths = [p for p in image_paths if p.suffix.lower() in ['.png', '.jpg', '.jpeg']]

    if not image_paths:
        return None

    for img_path in image_paths:
        score, lat = model.predict(str(img_path))

        label = 0 if 'good' in str(img_path).lower() else 1

        y_true.append(label)
        y_pred.append(1 if score > model.threshold else 0)
        latencies.append(lat)
        scores_list.append(score)

    return {
        "Category": category,
        "Model": model.__class__.__name__,
        "Threshold": getattr(model, 'threshold', 0),
        "Min_Score": np.min(scores_list),
        "Max_Score": np.max(scores_list),
        "Device": device,
        "Acc": accuracy_score(y_true, y_pred),
        "F1": f1_score(y_true, y_pred),
        "Precision": precision,
        "Recall": recall_score(y_true, y_pred),
        "Latency (ms)": np.mean(latencies),
        "FPS": 1000.0 / np.mean(latencies)
    }


if __name__ == "__main__":
    all_results = []
    output_csv = PROJECT_ROOT / "benchmark_results_new_onnx.csv"
    MODELS_ROOT = PROJECT_ROOT / "models" / "Quantized_Models"

    print(f"🚀 Запуск ONNX бенчмарку...")
    print(f"📂 Шукаємо моделі в: {MODELS_ROOT}")

    for cat in CATEGORIES:
        print(f"\n{'='*40}\n📦 КАТЕГОРІЯ: {cat.upper()}\n{'='*40}")

        cat_test_dir = DATA_DIR / cat / "test"
        cat_train_good = DATA_DIR / cat / "train" / "good"

        if not cat_test_dir.exists():
            print(f"   ❌ Папка test не знайдена")
            continue

        # TEST ONNX FP32
        fp32_dir = MODELS_ROOT / "float32" / cat
        fp32_path = fp32_dir / "weights" / "onnx" / "model.onnx"

        if fp32_path.exists():
            for dev in DEVICES:
                try:
                    m = OnnxInference(str(fp32_path), device=dev)
                    if calibrate_model(m, cat_train_good):
                        res = run_benchmark(m, cat_test_dir, cat, dev, "FP32")
                        if res: all_results.append(res)
                except Exception as e:
                    print(f"   ❌ Помилка FP32 {dev}: {e}")
        else:
            print(f"   ⚠️ FP32 файл не знайдено в {fp32_dir}")


        # TEST ONNX INT8
        int8_dir = MODELS_ROOT / "int8" / cat
        int8_path = int8_dir / "model.onnx"

        if int8_path.exists():
            for dev in DEVICES:
                try:
                    m = OnnxInference(str(int8_path), device=dev)
                    if calibrate_model(m, cat_train_good):
                        res = run_benchmark(m, cat_test_dir, cat, dev, "INT8")
                        if res: all_results.append(res)
                except Exception as e:
                    print(f"   ❌ Помилка INT8 {dev}: {e}")
        else:
            print(f"   ⚠️ INT8 файл не знайдено в {int8_dir}")

    if all_results:
        print(f"\n✅ Бенчмарк завершено! Збережено у: {output_csv}")
        final_df = pd.DataFrame(all_results)

        cols = ["Category", "Precision Mode", "Device", "FPS", "Latency (ms)", "F1", "Acc", "Recall", "Precision"]
        existing_cols = [c for c in cols if c in final_df.columns]
        final_df = final_df[existing_cols]

        print(final_df.to_string(index=False))
        final_df.to_csv(output_csv, index=False)
    else:
        print("\n❌ Жодних результатів. Перевір, чи запустив ти export script?")