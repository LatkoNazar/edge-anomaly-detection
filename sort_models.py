import torch
import os
from pathlib import Path
from anomalib.models.image.efficient_ad.torch_model import EfficientAdModelSize

torch.serialization.add_safe_globals([EfficientAdModelSize])

# Налаштування шляхів
SOURCE_ROOT = Path("./EfficientnetAD_training_outputs")
BASE_DEST = Path("./Compressed_Models")

# Створюємо базову структуру
for device in ["CPU", "GPU"]:
    (BASE_DEST / device).mkdir(parents=True, exist_ok=True)

print(f"🚀 Починаємо обробку та сортування моделей у {BASE_DEST}\n")

# Рекурсивно шукаємо всі фінальні чекпоїнти
for ckpt_path in SOURCE_ROOT.rglob("model.ckpt"):
    # Отримуємо назву категорії (bottle, leather тощо)
    category = ckpt_path.relative_to(SOURCE_ROOT).parts[0]

    print(f"📦 Категорія: {category}")

    try:
        try:
            checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        except Exception:
            checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)

        clean_data = {
            "state_dict": checkpoint["state_dict"],
            "hyper_parameters": checkpoint.get("hyper_parameters", {})
        }

        gpu_path = BASE_DEST / "GPU" / category
        gpu_path.mkdir(exist_ok=True)
        torch.save(clean_data, gpu_path / f"{category}_efficientad_gpu.ckpt")

        cpu_path = BASE_DEST / "CPU" / category
        cpu_path.mkdir(exist_ok=True)
        torch.save(clean_data, cpu_path / f"{category}_efficientad_cpu.ckpt")

        orig_size = ckpt_path.stat().st_size / (1024 * 1024)
        new_size = (gpu_path / f"{category}_efficientad_gpu.ckpt").stat().st_size / (1024 * 1024)

        print(f"   ✅ Стиснено та рознесено по папках ({new_size:.1f} MB)")
        print(f"   ℹ️ Оригінал {orig_size:.1f} MB залишився незмінним.\n")
    except Exception as e:
        print(f"   ❌ Помилка при обробці {category}: {e}")

print(f"✨ Готово! Структура створена у: {BASE_DEST.absolute()}")