import time
import cv2
import numpy as np
import openvino as ov
import torch
import torch.nn.functional as F
from pathlib import Path
from anomalib.data import MVTecAD
from torchmetrics.classification import BinaryAUROC, BinaryF1Score

def apply_heatmap(image, anomaly_map):
    """Накладає карту тільки на реальні дефекти"""
    # Підготовка даних (конвертація в numpy)
    if hasattr(anomaly_map, 'numpy'):
        anomaly_map = anomaly_map.numpy()
    anomaly_map = np.array(anomaly_map, dtype=np.float32)
    anomaly_map = np.squeeze(anomaly_map)

    hard_limit = 0.8
    anomaly_map = anomaly_map / hard_limit
    anomaly_map = np.clip(anomaly_map, 0, 1)

    mask = anomaly_map < 0.35
    anomaly_map[mask] = 0

    # Конвертація в 8-біт
    anomaly_map_uint8 = (anomaly_map * 255).astype(np.uint8)

    # Ресайз
    anomaly_map_resized = cv2.resize(anomaly_map_uint8, (image.shape[1], image.shape[0]))

    # Розфарбовування
    heatmap = cv2.applyColorMap(anomaly_map_resized, cv2.COLORMAP_JET)

    mask_resized = cv2.resize(mask.astype(np.uint8), (image.shape[1], image.shape[0]))

    # Створюємо фінальну картинку
    overlay = image.copy()
    cv2.addWeighted(heatmap, 0.6, image, 0.4, 0, overlay)

    final_image = np.where(mask_resized[..., None] == 1, image, overlay)
    return final_image

def benchmark_and_visualize(category="screw"):
    print(f"🚀 Старт тесту: {category} (OpenVINO INT8)")

    model_path = Path(f"./Quantized_Models/OpenVINO_INT8/{category}/model.xml")
    output_dir = Path("./Results_Images")
    output_dir.mkdir(exist_ok=True)

    # OpenVINO
    core = ov.Core()
    model = core.read_model(model_path)
    compiled_model = core.compile_model(model, "CPU")

    output_map_layer = None
    output_score_layer = None

    for output in compiled_model.outputs:
        shape = output.partial_shape
        if len(shape) == 4:
            output_map_layer = output
        elif len(shape) <= 2:
            output_score_layer = output

    if output_map_layer is None:
        output_map_layer = compiled_model.output(0)

    # Дані
    datamodule = MVTecAD(root="./data", category=category, eval_batch_size=1, num_workers=0)
    datamodule.setup()
    dataloader = datamodule.test_dataloader()
    auroc = BinaryAUROC()

    print("📸 Генерація (з фільтрацією шуму)...")
    count = 0

    for batch in dataloader:
        image_tensor = batch["image"]
        label = batch["gt_label"]
        image_path = batch["image_path"][0]

        if image_tensor.shape[-1] != 256:
            image_tensor = F.interpolate(image_tensor, size=(256, 256), mode='bilinear')

        start = time.perf_counter()
        results = compiled_model([image_tensor.numpy()])
        raw_map = results[output_map_layer]

        if output_score_layer:
            pred_score = torch.tensor([results[output_score_layer].item()])
        else:
            pred_score = torch.tensor([raw_map.max()])

        auroc.update(pred_score, label)

        # Візуалізація: зберігаємо перші 5 дефектів і 5 нормальних
        is_defect = label.item() == 1

        # Логіка збереження: хочемо бачити приклади і того, і того
        if count < 15:
            orig_img = cv2.imread(image_path)
            orig_img = cv2.resize(orig_img, (256, 256))

            # Накладаємо "розумну" карту
            vis_img = apply_heatmap(orig_img, raw_map)

            status = "DEFECT" if is_defect else "GOOD"
            color = (0, 0, 255) if is_defect else (0, 255, 0)

            # Додаємо рамку для наочності
            cv2.rectangle(vis_img, (0,0), (256,256), color, 4)

            text = f"{status} ({pred_score.item():.2f})"
            cv2.putText(vis_img, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            save_path = output_dir / f"{count}_{status}.jpg"
            cv2.imwrite(str(save_path), vis_img)
            print(f"  Saved: {save_path.name}")
            count += 1

    print("\n" + "="*40)
    try:
        print(f"🎯 ROC-AUC: {auroc.compute().item():.4f}")
    except: pass
    print(f"🖼️  Папка: {output_dir.absolute()}")
    print("="*40)

if __name__ == "__main__":
    benchmark_and_visualize("wood")