import torch
import os
from pathlib import Path
from anomalib.models import EfficientAd
from anomalib.engine import Engine
from anomalib.deploy import ExportType

# Дозволяємо безпечне завантаження ваг EfficientAD
from anomalib.models.image.efficient_ad.torch_model import EfficientAdModelSize
torch.serialization.add_safe_globals([EfficientAdModelSize])

# Налаштування шляхів
SOURCE_DIR = Path("./Compressed_Models/GPU")
EXPORT_DIR = Path("./Quantized_Models/OpenVINO_INT8")
EXPORT_DIR.mkdir(parents=True, exist_ok=True)


import torch
import nncf
import openvino as ov
import os
from pathlib import Path
from anomalib.models import EfficientAd
from anomalib.data import MVTecAD
import torch.onnx

from anomalib.models.image.efficient_ad.torch_model import EfficientAdModelSize
torch.serialization.add_safe_globals([EfficientAdModelSize])

def run_quantization(category="screw"):
    print(f"📦 Починаємо справжнє INT8 квантування для: {category}")

    ckpt_path = f"./Compressed_Models/GPU/{category}/{category}_efficientad_gpu.ckpt"
    export_path = Path(f"./Quantized_Models/OpenVINO_INT8/{category}")
    export_path.mkdir(parents=True, exist_ok=True)
    onnx_path = export_path / "temp_model.onnx"

    print(f"🔄 Завантаження чекпоїнта...")
    model = EfficientAd()
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    datamodule = MVTecAD(root="./data", category=category, train_batch_size=1, num_workers=0)
    datamodule.setup()

    calibration_loader = datamodule.train_dataloader()
    def transform_fn(data_item):
        return data_item["image"]

    calibration_dataset = nncf.Dataset(calibration_loader, transform_fn)

    print(f"⚡ Запуск квантування NNCF (200 ітерацій)...")
    quantized_model = nncf.quantize(model, calibration_dataset, subset_size=200)

    print(f"📦 Експорт у проміжний формат ONNX...")
    example_input = torch.randn(1, 3, 256, 256)

    try:
        torch.onnx.export(
            quantized_model.model,
            example_input,
            onnx_path,
            opset_version=14,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
        )

        print(f"⚙️ Конвертація в OpenVINO (INT8)...")
        ov_model = ov.convert_model(onnx_path)
        ov.save_model(ov_model, export_path / "model.xml")

        if onnx_path.exists():
            os.remove(onnx_path)

        bin_size = (export_path / "model.bin").stat().st_size / (1024 * 1024)
        print(f"\n" + "="*40)
        print(f"✨ УСПІХ! Категорія: {category.upper()}")
        print(f"📊 Фінальна вага .bin: {bin_size:.2f} MB")
        print(f"📂 Шлях: {export_path}")
        print("="*40)

    except Exception as e:
        print(f"❌ Помилка при експорті: {e}")

def quantize_all_models():
    engine = Engine()
    for category_dir in SOURCE_DIR.iterdir():
        if not category_dir.is_dir():
            continue

        category = category_dir.name
        run_quantization(category=category)


if __name__ == "__main__":
    quantize_all_models()