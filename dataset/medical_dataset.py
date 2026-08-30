import json
import os
import torch
import numpy as np

from torch.utils.data import Dataset
from PIL import Image, ImageFile

from .utils import my_pre_caption

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None


CONDITIONS = [
    "enlarged cardiomediastinum",
    "cardiomegaly",
    "lung opacity",
    "lung lesion",
    "edema",
    "consolidation",
    "pneumonia",
    "atelectasis",
    "pneumothorax",
    "pleural effusion",
    "pleural other",
    "fracture",
    "support devices",
    "no finding",
]

SCORES = ["[BLA]", "[POS]", "[NEG]", "[UNC]"]


def _load_txt_crossattn_data(args, split):
    """
    Load decoder-side retrieval annotations and text embeddings.

    Returns:
        txt_ann: list of annotation dicts for the requested split
        txt_embeddings: np.ndarray [N, D]
        or (None, None) if decoder RAG is disabled / unavailable
    """
    if not getattr(args, "use_txt_crossattn", False):
        return None, None

    ann_path = getattr(args, "ann_path", None)
    faiss_dir = getattr(args, "faiss_index_dir", None)

    if ann_path is None or faiss_dir is None:
        print(
            "[DATASET] use_txt_crossattn=True but ann_path or "
            "faiss_index_dir is missing. Decoder RAG disabled."
        )
        return None, None

    if not os.path.exists(ann_path):
        print(f"[DATASET] ann_path not found: {ann_path}. Decoder RAG disabled.")
        return None, None

    with open(ann_path, "r") as f:
        txt_annotation = json.load(f)

    if split in txt_annotation:
        txt_ann = txt_annotation[split]
    elif split == "val" and "validate" in txt_annotation:
        txt_ann = txt_annotation["validate"]
    elif split == "validate" and "val" in txt_annotation:
        txt_ann = txt_annotation["val"]
    else:
        print(
            f"[DATASET] Split '{split}' not found in {ann_path}. "
            "Decoder RAG disabled for this split."
        )
        return None, None

    txt_emb_path = os.path.join(faiss_dir, "text_embeddings.npy")
    if not os.path.exists(txt_emb_path):
        print(
            f"[DATASET] text_embeddings.npy not found in {faiss_dir}. "
            "Decoder RAG disabled."
        )
        return None, None

    txt_embeddings = np.load(txt_emb_path)
    print(
        f"[DATASET] Loaded decoder-RAG data for split='{split}': "
        f"{len(txt_ann)} samples, text_embeddings shape={txt_embeddings.shape}"
    )

    return txt_ann, txt_embeddings


class generation_train(Dataset):
    """
    Training dataset for:
        image -> ProtoPNet classification + BLIP generation
    with optional decoder-side RAG.

    Returns:
        image:       Tensor [C, H, W]
        caption:     str
        cls_labels:  LongTensor [num_classes]
        text_memory: FloatTensor [K_text, D]
        text_mask:   LongTensor [K_text], 1 valid / 0 padding
    """

    def __init__(
        self,
        transform,
        image_root,
        ann_root,
        tokenizer,
        max_words=100,
        dataset="mimic_cxr",
        args=None,
    ):
        self.annotation = json.load(open(os.path.join(ann_root), "r"))
        self.ann = self.annotation["train"]
        self.transform = transform
        self.image_root = image_root
        self.tokenizer = tokenizer
        self.max_words = max_words
        self.dataset = dataset
        self.args = args

        self.num_classes = getattr(args, "num_classes", 14)
        self.use_ddp = getattr(args, "use_ddp", True)
        self.k_text = getattr(args, "k_text", 5)
        self.embed_dim = getattr(args, "clip_embed_dim", 512)

        # Decoder-side RAG only
        self.txt_ann, self.txt_embeddings = _load_txt_crossattn_data(args, split="train")
        if self.txt_ann is not None:
            assert len(self.txt_ann) == len(self.ann), (
                f"Mismatch: main annotation has {len(self.ann)} train samples, "
                f"but ann_path has {len(self.txt_ann)}. They must be aligned."
            )

    def __len__(self):
        return len(self.ann)

    def _build_text_memory(self, index):
        """
        Build fixed-size [K_text, D] memory + [K_text] mask.

        If retrieval is unavailable:
            returns zeros.
        """
        if self.txt_ann is None or self.txt_embeddings is None:
            text_memory = torch.zeros(self.k_text, self.embed_dim, dtype=torch.float32)
            text_mask = torch.zeros(self.k_text, dtype=torch.long)
            return text_memory, text_mask

        txt_indices = self.txt_ann[index].get("clip_indices", [])
        txt_indices = txt_indices[: self.k_text]

        valid_k = len(txt_indices)
        text_memory = torch.zeros(self.k_text, self.embed_dim, dtype=torch.float32)
        text_mask = torch.zeros(self.k_text, dtype=torch.long)

        if valid_k > 0:
            retrieved = self.txt_embeddings[txt_indices]
            retrieved = torch.from_numpy(retrieved).float()
            text_memory[:valid_k] = retrieved
            text_mask[:valid_k] = 1

        return text_memory, text_mask

    def __getitem__(self, index):
        ann = self.ann[index]

        # Image
        image_path = ann["image_path"]
        image = Image.open(os.path.join(self.image_root, image_path[0])).convert("RGB")
        image = self.transform(image)

        # Classification labels
        cls_labels = ann["labels"][: self.num_classes]
        cls_labels = torch.tensor(cls_labels, dtype=torch.long)

        # Ground-truth prompt for teacher forcing if DDP is enabled
        report = my_pre_caption(ann["report"], self.max_words)
        if self.use_ddp:
            prompt = " ".join([SCORES[s] for s in cls_labels.tolist()]) + " "
            caption = prompt + report
        else:
            caption = report

        # Decoder-side text memory
        text_memory, text_mask = self._build_text_memory(index)

        return image, caption, cls_labels, text_memory, text_mask


class generation_eval(Dataset):
    """
    Eval dataset for:
        image -> ProtoPNet classification + BLIP generation
    with optional decoder-side RAG.

    Returns:
        image:       Tensor [C, H, W]
        caption:     str   (ground-truth report only, no prompt)
        cls_labels:  LongTensor [num_classes]
        text_memory: FloatTensor [K_text, D]
        text_mask:   LongTensor [K_text], 1 valid / 0 padding
    """

    def __init__(
        self,
        transform,
        image_root,
        ann_root,
        tokenizer,
        max_words=100,
        split="val",
        dataset="mimic_cxr",
        args=None,
    ):
        self.annotation = json.load(open(os.path.join(ann_root), "r"))
        if dataset == "mimic_cxr":
            self.ann = self.annotation[split]
        else:
            self.ann = self.annotation

        self.transform = transform
        self.max_words = max_words
        self.image_root = image_root
        self.tokenizer = tokenizer
        self.dataset = dataset
        self.args = args

        self.num_classes = getattr(args, "num_classes", 14)
        self.k_text = getattr(args, "k_text", 5)
        self.embed_dim = getattr(args, "clip_embed_dim", 512)

        # Decoder-side RAG only
        self.txt_ann, self.txt_embeddings = _load_txt_crossattn_data(args, split=split)
        if self.txt_ann is not None:
            assert len(self.txt_ann) == len(self.ann), (
                f"Mismatch: main annotation has {len(self.ann)} {split} samples, "
                f"but ann_path has {len(self.txt_ann)}. They must be aligned."
            )

    def __len__(self):
        return len(self.ann)

    def _build_text_memory(self, index):
        if self.txt_ann is None or self.txt_embeddings is None:
            text_memory = torch.zeros(self.k_text, self.embed_dim, dtype=torch.float32)
            text_mask = torch.zeros(self.k_text, dtype=torch.long)
            return text_memory, text_mask

        txt_indices = self.txt_ann[index].get("clip_indices", [])
        txt_indices = txt_indices[: self.k_text]

        valid_k = len(txt_indices)
        text_memory = torch.zeros(self.k_text, self.embed_dim, dtype=torch.float32)
        text_mask = torch.zeros(self.k_text, dtype=torch.long)

        if valid_k > 0:
            retrieved = self.txt_embeddings[txt_indices]
            retrieved = torch.from_numpy(retrieved).float()
            text_memory[:valid_k] = retrieved
            text_mask[:valid_k] = 1

        return text_memory, text_mask

    def __getitem__(self, index):
        ann = self.ann[index]

        # Image
        image_path = ann["image_path"]
        image = Image.open(os.path.join(self.image_root, image_path[0])).convert("RGB")
        image = self.transform(image)

        # Ground-truth report only for evaluation
        caption = my_pre_caption(ann["report"], self.max_words)

        # Labels still needed for Proto classification metrics/loss bookkeeping
        cls_labels = ann["labels"][: self.num_classes]
        cls_labels = torch.tensor(cls_labels, dtype=torch.long)

        # Decoder-side text memory
        text_memory, text_mask = self._build_text_memory(index)

        return image, caption, cls_labels, text_memory, text_mask