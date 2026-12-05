"""Pre-processing and training-time augmentation (Section 2.3)."""
import albumentations as A
from albumentations.pytorch import ToTensorV2

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def train_transforms(img_size: int) -> A.Compose:
    return A.Compose([
        A.Resize(img_size, img_size),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.RandomRotate90(p=0.5),
        A.HorizontalFlip(p=0.5),
        A.Normalize(MEAN, STD),
        ToTensorV2(),
    ])


def eval_transforms(img_size: int) -> A.Compose:
    return A.Compose([A.Resize(img_size, img_size), A.Normalize(MEAN, STD), ToTensorV2()])


def denormalize(t):
    """CHW normalised tensor -> HWC uint8 RGB array."""
    import numpy as np
    x = t.detach().cpu().numpy().transpose(1, 2, 0) * STD + MEAN
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)
