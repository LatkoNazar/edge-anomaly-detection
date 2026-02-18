import torch
from anomalib.models import EfficientAd

def load_model(weights_path, device='cuda'):
    """
    Завантажує 'голу' модель EfficientAD і чистить ваги від сміття Lightning.
    """
    print(f"🔄 Loading architecture from {weights_path}...")
    model = EfficientAd()

    ckpt = torch.load(weights_path, map_location=device)

    raw_state = ckpt.get('state_dict', ckpt.get('model_state_dict', ckpt))
    clean_state = {k.replace('model.', ''): v for k, v in raw_state.items()}

    model.load_state_dict(clean_state, strict=False)
    model.to(device)
    model.eval()
    return model