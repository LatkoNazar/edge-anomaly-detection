import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2
from pathlib import Path


DATASET_ROOT_DIR = "data"

# АУГМЕНТАЦІЇ
train_transform = A.Compose([
    A.Resize(224, 224),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    A.RandomBrightnessContrast(p=0.2),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2(),
])

test_transform = A.Compose([
    A.Resize(224, 224),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2(),
])

# --- 3. КЛАС ДАТАСЕТУ ---
class MVTecDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = row['path']
        label = int(row['label'])
        category = row['category']

        image = cv2.imread(img_path)
        if image is None:
            image = cv2.imread(img_path.replace('\\', '/'))
            if image is None:
                raise FileNotFoundError(f"Image not found: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']

        return {
            "image": image,
            "label": torch.tensor(label, dtype=torch.long),
            "path": img_path
        }

# СКАНЕР ВСІХ КАТЕГОРІЙ
def collect_all_mvtec_data(root_dir):
    root_path = Path(root_dir)
    if not root_path.exists():
        print(f"❌ Error: Root path '{root_dir}' does not exist!")
        return pd.DataFrame()

    data = []
    valid_extensions = {'*.png', '*.jpg', '*.jpeg', '*.bmp', '*.tiff', '*.PNG'}

    # Отримуємо список папок (класів), ігноруємо файли
    categories = [p for p in root_path.iterdir() if p.is_dir()]

    print(f"📂 Found {len(categories)} categories in '{root_dir}':")
    print(f"   {[c.name for c in categories]}")

    for cat_path in categories:
        category_name = cat_path.name
        print(f"   Processing: {category_name}...")

        # TRAIN
        train_dir = cat_path / 'train'
        if train_dir.exists():
            for ext in valid_extensions:
                for file_path in train_dir.rglob(ext):
                    data.append({
                        'path': str(file_path),
                        'label': 0,
                        'split': 'train',
                        'category': category_name
                    })

        # TEST
        test_dir = cat_path / 'test'
        if test_dir.exists():
            for sub_dir in test_dir.iterdir():
                if sub_dir.is_dir():
                    label = 0 if sub_dir.name == 'good' else 1

                    for ext in valid_extensions:
                        for file_path in sub_dir.glob(ext):
                            data.append({
                                'path': str(file_path),
                                'label': label,
                                'split': 'test',
                                'category': category_name
                            })

    df = pd.DataFrame(data)

    # Перемішуємо
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    print("-" * 30)
    print(f"✅ Total collection complete!")
    print(f"   Total images: {len(df)}")
    if not df.empty:
        print(f"   Unique categories: {df['category'].unique()}")
    print("-" * 30)
    return df

full_dataset = collect_all_mvtec_data(DATASET_ROOT_DIR)
print(f"Кількість записів: {len(full_dataset)}")

full_dataset.to_csv("dataset_unsupervised.csv", index=False)