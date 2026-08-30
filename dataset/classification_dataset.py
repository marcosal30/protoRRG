import json
import os

import torch
from PIL import Image, ImageFile
from torch.utils.data import Dataset

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None


class ClassificationDataset(Dataset):
    """
    Image -> per-label per-state classification only (Phase 1: ProtoPNet-only,
    no decoder, no captions, no RAG).

    Same MIMIC-CXR-style annotation schema as dataset/medical_dataset.py
    (ann["image_path"][0], ann["labels"]), split by top-level key in ann_path
    ("train" / "val" / "test").

    Returns:
        image:      Tensor [C, H, W]
        cls_labels: LongTensor [num_classes]
    """

    def __init__(self, transform, image_root, ann_path, split, num_classes=14):
        with open(ann_path, "r") as f:
            annotation = json.load(f)
        self.ann = annotation[split]
        self.transform = transform
        self.image_root = image_root
        self.num_classes = num_classes

    def __len__(self):
        return len(self.ann)

    def __getitem__(self, index):
        ann = self.ann[index]

        image_path = ann["image_path"]
        image = Image.open(os.path.join(self.image_root, image_path[0])).convert("RGB")
        image = self.transform(image)

        cls_labels = ann["labels"][: self.num_classes]
        cls_labels = torch.tensor(cls_labels, dtype=torch.long)

        return image, cls_labels
