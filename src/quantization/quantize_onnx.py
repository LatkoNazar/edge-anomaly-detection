import torch
import os
from pathlib import Path
from anomalib.models import EfficientAd
from anomalib.data import MVTecAD
from anomalib.engine import Engine
from anomalib.deploy import ExportType
from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantType, QuantFormat
from anomalib.models.image.efficient_ad.torch_model import EfficientAdModelSize
torch.serialization.add_safe_globals([EfficientAdModelSize])
from PIL import Image
import numpy as np


CURRENT_FILE_DIR = Path(__file__).resolve().parent

# Визначаємо корінь проєкту (MVTech-Edge-Optimization)
# Ми піднімаємося на два рівні вгору від src/quantization
PROJECT_ROOT = CURRENT_FILE_DIR.parents[1]

# Налаштовуємо шляхи відносно кореня проєкту
SOURCE_DIR = PROJECT_ROOT / "models" / "Compressed_Models"
BASE_EXPORT_DIR = PROJECT_ROOT / "models" / "Quantized_Models"
DATA_ROOT = PROJECT_ROOT / "data"

# Перевірка для відладки (можна прибрати після запуску)
print(f"📂 Project Root: {PROJECT_ROOT}")
print(f"📦 Data Source: {DATA_ROOT}")

TARGET_SIZE = (256, 256)

class ReliableDataReader(CalibrationDataReader):
    def __init__(self, image_dir, input_name="input", limit=100):
        self.image_paths = list(Path(image_dir).glob("*.png"))[:limit]
        self.enum_data = iter(self.image_paths)
        self.input_name = input_name

    def get_next(self):
        try:
            path = next(self.enum_data)
            # Стандартна нормалізація ImageNet (як в Anomalib)
            img = Image.open(path).convert('RGB').resize(TARGET_SIZE)
            img = np.array(img).astype(np.float32) / 255.0
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            img = (img - mean) / std
            img = img.transpose(2, 0, 1) # HWC -> CHW
            return {self.input_name: np.expand_dims(img, 0)}
        except StopIteration:
            return None

def run_dual_export(category="screw"):
    print(f"\n🚀 Обробка категорії: {category.upper()}")

    ckpt_path = SOURCE_DIR / category / "best_model.ckpt"
    if not ckpt_path.exists():
        print(f"⚠️ Чекпоїнт не знайдено: {ckpt_path}")
        return

    # Завантаження моделі
    print(f"🔄 Завантаження чекпоїнта на CPU...")
    model = EfficientAd()
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    # Перевіряємо структуру словника ваг
    state_dict = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict)
    model.eval()

    engine = Engine()

    # ЕКСПОРТ FLOAT32
    print(f"❄️ Експорт ONNX FP32...")
    fp32_dir = BASE_EXPORT_DIR / "float32" / category
    fp32_dir.mkdir(parents=True, exist_ok=True)

    engine.export(
        model=model,
        export_type=ExportType.ONNX,
        export_root=fp32_dir,
        input_size=TARGET_SIZE
    )

    found_onnx_files = list(fp32_dir.rglob("*.onnx"))
    if not found_onnx_files:
        print("❌ Помилка: Anomalib не створив ONNX файл.")
        return

    fp32_model_file = found_onnx_files[0]
    print(f"   ✅ Знайдено FP32 файл: {fp32_model_file}")


    # КВАНТУВАННЯ ТА ЕКСПОРТ INT8
    print(f"⚡ Підготовка до квантування (200 ітерацій)...")
    datamodule = MVTecAD(root="./data", category=category, train_batch_size=1, num_workers=0)
    datamodule.setup()

    calib_data = DATA_ROOT / category / "train" / "good"
    if not calib_data.exists():
        print("❌ Немає даних для калібровки. Пропуск INT8.")
        return
    data_reader = ReliableDataReader(calib_data, input_name="input")

    print(f"📦 Експорт ONNX INT8...")
    int8_dir = BASE_EXPORT_DIR / "int8" / category
    int8_dir.mkdir(parents=True, exist_ok=True)
    int8_model_file = int8_dir / "model.onnx"

    quantize_static(
        model_input=fp32_model_file,
        model_output=int8_model_file,
        calibration_data_reader=data_reader,
        quant_format=QuantFormat.QDQ,
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QUInt8
    )
    print(f"✅ INT8 збережено: {int8_model_file}")


def process_selected_models():
    engine = Engine()
    for category_dir in SOURCE_DIR.iterdir():
        if not category_dir.is_dir():
            continue
        category = category_dir.name
        run_dual_export(category=category)

if __name__ == "__main__":
    process_selected_models()