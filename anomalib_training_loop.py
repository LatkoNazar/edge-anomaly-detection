import torch
from anomalib.data import MVTecAD
from anomalib.models import EfficientAd
from anomalib.engine import Engine
from lightning.pytorch.callbacks import ModelCheckpoint, TQDMProgressBar
from tqdm import tqdm
from lightning.pytorch.loggers import CSVLogger

# Вимикаємо зайві попередження
import os
import warnings

torch.set_float32_matmul_precision('medium')
os.environ["ANOMALIB_LOG_LEVEL"] = "ERROR"
warnings.filterwarnings("ignore")

def dummy_symlink(source, link_name, target_is_directory=False):
    pass

os.symlink = dummy_symlink
warnings.filterwarnings("ignore")

def train_category(category_name, lr=0.0001, epochs=70):
    datamodule = MVTecAD(
        root="./data",
        category=category_name,
        train_batch_size=1,
        eval_batch_size=16,
        num_workers=4
    )

    model = EfficientAd(lr=lr)

    engine = Engine(
        max_epochs=epochs,
        devices=1,
        accelerator="gpu",
        default_root_dir=os.path.join(os.getcwd(), "training_outputs", category_name),
        callbacks=[
            ModelCheckpoint(
                dirpath=f"checkpoints/{category_name}",
                monitor="train_loss",
                mode="min",
                save_top_k=1,
                filename="best_model"
            ),
            TQDMProgressBar(refresh_rate=10)
        ],
        logger=False,
        enable_checkpointing=True
    )

    engine.fit(model=model, datamodule=datamodule)
    return engine.test(model=model, datamodule=datamodule)

# Основний цикл
categories = ["bottle", "cable", "capsule", "carpet", "grid"]
categories = [
    # Об'єкти (10)

    # "bottle", "cable",
    "screw", "capsule", "hazelnut", "metal_nut",
    "pill", "toothbrush", "transistor", "zipper",
    # Текстури (5)
    "carpet", "grid", "leather", "tile", "wood"
]

for cat in tqdm(categories, desc="Overall Progress"):
    print(f"\n--- Training Category: {cat} ---")
    try:
        train_category(cat)
        print(f"✅ Successfully trained and saved: {cat}")
    except Exception as e:
        print(f"❌ Failed {cat}: {str(e)}")