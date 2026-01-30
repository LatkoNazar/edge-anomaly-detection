import time
import cv2
import numpy as np
import openvino as ov
import torch
import torch.nn.functional as F
from pathlib import Path
from anomalib.data import MVTecAD
from torchmetrics.classification import BinaryAUROC

THRESHOLD = 0.78

def create_comparison_image(image, gt_mask, anomaly_map, score):
    """Створює колаж: Оригінал | Маска (Істина) | Прогноз моделі"""

    if image.shape[0] != 256:
        image = cv2.resize(image, (256, 256))

    if gt_mask is None:
        gt_mask = np.zeros((256, 256), dtype=np.uint8)
    elif hasattr(gt_mask, 'numpy'):
        gt_mask = gt_mask.numpy()

    gt_mask = np.squeeze(gt_mask)

    gt_mask = cv2.resize(gt_mask.astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST)
    gt_mask_vis = (gt_mask * 255).astype(np.uint8)
    gt_mask_vis = cv2.cvtColor(gt_mask_vis, cv2.COLOR_GRAY2BGR)

    # Додаємо червоний контур до маски
    contours, _ = cv2.findContours(gt_mask_vis[:,:,0], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(gt_mask_vis, contours, -1, (0, 0, 255), 2)

    # Обробка ПРОГНОЗУ (Heatmap)
    if hasattr(anomaly_map, 'numpy'):
        anomaly_map = anomaly_map.numpy()
    anomaly_map = np.squeeze(anomaly_map)

    anomaly_map = anomaly_map / THRESHOLD
    anomaly_map = np.clip(anomaly_map, 0, 1)

    # Фільтрація шуму
    mask_noise = anomaly_map < 0.35
    anomaly_map[mask_noise] = 0

    anomaly_map_uint8 = (anomaly_map * 255).astype(np.uint8)
    anomaly_map_resized = cv2.resize(anomaly_map_uint8, (256, 256))
    heatmap = cv2.applyColorMap(anomaly_map_resized, cv2.COLORMAP_JET)

    # Накладання
    overlay = cv2.addWeighted(image, 0.6, heatmap, 0.4, 0)

    # СКЛЕЮВАННЯ
    separator = np.ones((256, 5, 3), dtype=np.uint8) * 255
    combined = np.hstack([image, separator, gt_mask_vis, separator, overlay])

    # ТЕКСТ
    cv2.putText(combined, "Original", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.putText(combined, "Ground Truth", (270, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    pred_text = f"Pred: {score:.2f}"
    color = (0, 0, 255) if score > 0.45 else (0, 255, 0)
    cv2.putText(combined, pred_text, (530, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return combined


def benchmark_masks(category="screw"):
    print(f"🚀 Порівняння з масками для: {category}...")

    model_path = Path(f"./Quantized_Models/OpenVINO_INT8/{category}/model.xml")
    output_dir = Path("./Results_Masks_Comparison")
    output_dir.mkdir(exist_ok=True)

    # OpenVINO setup
    core = ov.Core()
    if not model_path.exists():
        print(f"❌ Модель не знайдена: {model_path}")
        return
    compiled_model = core.compile_model(model_path, "CPU")

    # Знаходимо Output layers
    output_map_layer = None
    output_score_layer = None
    for output in compiled_model.outputs:
        shape = output.partial_shape
        if len(shape) == 4: output_map_layer = output
        elif len(shape) <= 2: output_score_layer = output

    if output_map_layer is None:
        output_map_layer = compiled_model.output(0)

    # Data setup
    datamodule = MVTecAD(root="./data", category=category, eval_batch_size=1, num_workers=0)
    datamodule.setup()
    dataloader = datamodule.test_dataloader()

    count = 0
    print("📸 Генерація порівнянь...")

    for batch in dataloader:
        image_tensor = batch["image"]
        label = batch["gt_label"]
        image_path = batch["image_path"][0]

        try:
            mask_tensor = batch["gt_mask"]
        except KeyError:
            mask_tensor = torch.zeros((1, 1, image_tensor.shape[2], image_tensor.shape[3]))

        if label.item() == 0:
             continue

        # Resize Input
        if image_tensor.shape[-1] != 256:
            image_tensor = F.interpolate(image_tensor, size=(256, 256), mode='bilinear')

        # Inference
        results = compiled_model([image_tensor.numpy()])
        raw_map = results[output_map_layer]

        # Score
        if output_score_layer:
            pred_score = results[output_score_layer].item()
        else:
            pred_score = raw_map.max()

        # Візуалізація
        if count < 20:
            orig_img = cv2.imread(image_path)

            # Створюємо колаж
            combo_img = create_comparison_image(orig_img, mask_tensor, raw_map, pred_score)

            save_name = output_dir / f"{category}_{count}_comparison.jpg"
            cv2.imwrite(str(save_name), combo_img)
            print(f"  Saved: {save_name.name}")
            count += 1
        else:
            break

    print(f"\n✅ Готово! Результати в папці: {output_dir.absolute()}")

if __name__ == "__main__":
    benchmark_masks("pill")