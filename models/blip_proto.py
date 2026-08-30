import warnings
warnings.filterwarnings("ignore")

from typing import Dict, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from models.med import BertConfig, BertLMHeadModel
from features.resnet_features import resnet101_features


# =============================================================================
# CONSTANTS
# =============================================================================

STATE_BLANK = 0
STATE_POSITIVE = 1
STATE_NEGATIVE = 2
STATE_UNCERTAIN = 3
NUM_STATES = 4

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

SIMILARITY_TARGETS = {
    STATE_BLANK: -1.0,
    STATE_POSITIVE: 1.0,
    STATE_NEGATIVE: -1.0,
    STATE_UNCERTAIN: 0.0,
}


# =============================================================================
# OPTIONAL METRIC HELPER
# =============================================================================

def compute_example_based_f1(
    pred_bin: torch.Tensor,
    true_bin: torch.Tensor,
) -> Tuple[float, float, float]:
    """
    Example-based precision / recall / F1 for multilabel binary predictions.

    Args:
        pred_bin: (N, C) binary predictions
        true_bin: (N, C) binary targets

    Returns:
        precision, recall, f1
    """
    pred = pred_bin.float()
    true = true_bin.float()

    tp = (pred * true).sum(dim=1)
    fp = (pred * (1.0 - true)).sum(dim=1)
    fn = ((1.0 - pred) * true).sum(dim=1)

    eps = 1e-8
    precision = (tp / (tp + fp + eps)).mean().item()
    recall = (tp / (tp + fn + eps)).mean().item()
    f1 = (tp / (tp + 0.5 * (fp + fn) + eps)).mean().item()

    return precision, recall, f1


# =============================================================================
# LABEL COUNTS / ALPHA-GAMMA
# =============================================================================

def compute_label_class_counts(
    data_list: list,
    num_labels: int = 14,
    num_classes_per_label: int = 4,
    label_key: str = "labels",
) -> torch.Tensor:
    """
    Count occurrences of each (label, state) pair in the dataset.

    Returns:
        counts: (num_labels, num_classes_per_label) LongTensor
    """
    counts = torch.zeros(num_labels, num_classes_per_label, dtype=torch.long)

    for item in data_list:
        y = item[label_key][:num_labels]
        for l_idx, c in enumerate(y):
            if 0 <= c < num_classes_per_label:
                counts[l_idx, c] += 1

    return counts


def class_balanced_weights_effective_num(
    counts: torch.Tensor,
    beta: float = 0.9999,
    eps: float = 1e-12,
) -> torch.Tensor:
    """
    Effective-number class-balanced weights (Cui et al., 2019),
    applied independently for each label over its states.
    """
    counts_f = counts.float().clamp_min(1.0)
    eff_num = 1.0 - torch.pow(beta, counts_f)
    w = (1.0 - beta) / (eff_num + eps)
    w = w / (w.mean(dim=1, keepdim=True) + eps)
    return w


def compute_alpha_gamma_from_counts(
    counts: torch.Tensor,
    present_class: int = 1,
    alpha_beta: float = 0.9999,
    alpha_boost_present: float = 2.0,
    alpha_down_uncertain: float = 1.0,
    gamma_min: float = 0.0,
    gamma_max: float = 2.0,
    gamma_present: float = 0.5,
    eps: float = 1e-12,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute per-label, per-state alpha weights and target gamma values.

    Returns:
        alpha:        (C, S)
        gamma_target: (C, S)
    """
    alpha = class_balanced_weights_effective_num(counts, beta=alpha_beta, eps=eps)

    alpha[:, present_class] *= float(alpha_boost_present)
    if counts.size(1) > 3:
        alpha[:, STATE_UNCERTAIN] *= float(alpha_down_uncertain)

    alpha = alpha / (alpha.mean(dim=1, keepdim=True) + eps)

    total = counts.sum(dim=1, keepdim=True).float().clamp_min(1.0)
    freq = counts.float() / total
    f_min = freq.min(dim=1, keepdim=True).values
    f_max = freq.max(dim=1, keepdim=True).values
    denom = (f_max - f_min).clamp_min(eps)
    freq_norm = (freq - f_min) / denom

    gamma_target = gamma_min + (gamma_max - gamma_min) * freq_norm
    gamma_target[:, present_class] = float(gamma_present)

    return alpha, gamma_target


# =============================================================================
# CLASSIFICATION LOSS (ASL)
# =============================================================================

class AsymmetricFocalSoftmaxLoss(nn.Module):
    """
    ASL-like loss with per-label, per-state alpha and gamma.
    """

    def __init__(
        self,
        alpha_lk: torch.Tensor,
        gamma_lk_target: torch.Tensor,
        eps: float = 1e-12,
        reduction: str = "mean",
    ):
        super().__init__()
        self.register_buffer("alpha_lk", alpha_lk.float())
        self.register_buffer("gamma_lk", gamma_lk_target.float())
        self.eps = eps
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits:  (B, C, S)
            targets: (B, C) with values in {0, 1, 2, 3}
        """
        bsz, num_labels, num_states = logits.shape

        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()

        t = targets.unsqueeze(-1)  # (B, C, 1)

        pt = probs.gather(-1, t).squeeze(-1)
        logpt = log_probs.gather(-1, t).squeeze(-1)

        alpha = self.alpha_lk.unsqueeze(0).expand(bsz, -1, -1)
        gamma = self.gamma_lk.unsqueeze(0).expand(bsz, -1, -1)

        alpha_t = alpha.gather(-1, t).squeeze(-1)
        gamma_t = gamma.gather(-1, t).squeeze(-1)

        focal = torch.pow((1.0 - pt).clamp_min(0.0), gamma_t)
        loss = -alpha_t * focal * logpt

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


class ClusterLossPerLabel(nn.Module):
    """
    Push max similarity toward state-dependent targets.
    """

    def __init__(self, targets_map: Optional[Dict[int, float]] = None):
        super().__init__()
        self.targets_map = targets_map or SIMILARITY_TARGETS

    def forward(self, similarities: torch.Tensor, cls_labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            similarities: (B, C, M)
            cls_labels:   (B, C)
        """
        max_sim = similarities.max(dim=-1).values
        target_sim = torch.zeros_like(max_sim)

        for state, val in self.targets_map.items():
            mask = cls_labels == state
            target_sim[mask] = val

        return F.mse_loss(max_sim, target_sim)


class CombinedClassificationLoss(nn.Module):
    """
    Total classification loss:
      ASL + Cluster
    """

    def __init__(
        self,
        alpha_lk: torch.Tensor,
        gamma_lk_target: torch.Tensor,
        coefs: Optional[Dict[str, float]] = None,
    ):
        super().__init__()
        self.coefs = coefs or {"asl": 1.0, "cluster": 0.1}

        self.asl_loss = AsymmetricFocalSoftmaxLoss(
            alpha_lk=alpha_lk,
            gamma_lk_target=gamma_lk_target,
        )
        self.cluster_loss = ClusterLossPerLabel()

    def forward(
        self,
        logits_cs: torch.Tensor,
        targets: torch.Tensor,
        similarities: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Args:
            logits_cs:    (B, C, S)
            targets:      (B, C)
            similarities: (B, C, M)

        Returns:
            total_loss, dict_of_scalar_logs
        """
        asl = self.asl_loss(logits_cs, targets)
        cluster = self.cluster_loss(similarities, targets)

        total = (
            self.coefs["asl"] * asl
            + self.coefs["cluster"] * cluster
        )

        return total, {
            "asl": asl.item(),
            "cluster": cluster.item(),
            "total": total.item(),
        }


# =============================================================================
# DECODER-SIDE TEXT CROSS-ATTENTION
# =============================================================================

class TextCrossAttention(nn.Module):
    """
    Decoder-side RAG module.

    Query:     image features  [B, L, vision_dim]
    Key/Value: text features   [B, K, embed_dim]
    Output:    enhanced image features [B, L, embed_dim]
    """

    def __init__(
        self,
        vision_dim: int = 2048,
        embed_dim: int = 512,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.vision_proj = nn.Linear(vision_dim, embed_dim)
        self.text_proj = nn.Linear(embed_dim, embed_dim)

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout),
        )

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.vision_proj.weight)
        nn.init.zeros_(self.vision_proj.bias)
        nn.init.xavier_uniform_(self.text_proj.weight)
        nn.init.zeros_(self.text_proj.bias)

    def _sanitize_text_mask(
        self,
        text_features: torch.Tensor,
        text_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Avoid invalid all-masked rows for MultiheadAttention.
        """
        if text_mask is None:
            return text_features, None

        text_mask = text_mask.clone()
        no_valid = text_mask.sum(dim=1) == 0

        if no_valid.any():
            text_features = text_features.clone()
            text_features[no_valid, 0, :] = 0.0
            text_mask[no_valid, 0] = 1

        return text_features, text_mask

    def forward(
        self,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
        text_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            image_features: (B, L, vision_dim)
            text_features:  (B, K, embed_dim)
            text_mask:      (B, K), 1 for valid, 0 for padding
        """
        text_features, text_mask = self._sanitize_text_mask(text_features, text_mask)

        image_proj = self.vision_proj(image_features)
        text_proj = self.text_proj(text_features)

        key_padding_mask = None
        if text_mask is not None:
            key_padding_mask = (text_mask == 0)

        attn_output, _ = self.cross_attn(
            query=image_proj,
            key=text_proj,
            value=text_proj,
            key_padding_mask=key_padding_mask,
        )

        image_proj = self.norm1(image_proj + self.dropout(attn_output))
        ffn_output = self.ffn(image_proj)
        enhanced = self.norm2(image_proj + ffn_output)

        return enhanced


# =============================================================================
# PROTOPNET VISUAL ENCODER (VISUAL-ONLY CLASSIFICATION)
# =============================================================================

class ProtoPNetEncoder(nn.Module):
    """
    ProtoPNet per-label encoder with visual-only classification.

    Returns:
        logits_sc:    (B, S, C)
        feature_map:  (B, 2048, H, W)
        similarities: (B, C, M)
    """

    def __init__(
        self,
        num_classes: int = 14,
        num_states: int = NUM_STATES,
        num_prototypes_per_class: int = 10,
        prototype_dim: int = 256,
    ):
        super().__init__()

        self.features = resnet101_features()
        self.vision_width = 2048

        self.num_classes = num_classes
        self.num_states = num_states
        self.num_prototypes_per_class = num_prototypes_per_class
        self.prototype_dim = prototype_dim

        self.add_on_layers = self._build_add_on_layers()

        self.prototype_vectors = nn.Parameter(
            torch.randn(num_classes, num_prototypes_per_class, prototype_dim),
            requires_grad=True,
        )

        self.class_layers = nn.ModuleList([
            nn.Linear(num_prototypes_per_class, num_states)
            for _ in range(num_classes)
        ])

        self._initialize_weights()

    def _build_add_on_layers(self) -> nn.Module:
        d = self.prototype_dim
        w = self.vision_width

        return nn.Sequential(
            nn.Conv2d(w, d, kernel_size=1),
            nn.BatchNorm2d(d),
            nn.ReLU(inplace=True),
            nn.Conv2d(d, d, kernel_size=1),
            nn.BatchNorm2d(d),
        )

    def _initialize_weights(self):
        for m in self.add_on_layers.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        with torch.no_grad():
            nn.init.xavier_normal_(
                self.prototype_vectors.data.view(-1, self.prototype_dim)
            )

        for layer in self.class_layers:
            nn.init.xavier_normal_(layer.weight)
            if layer.bias is not None:
                nn.init.constant_(layer.bias, 0)

    def compute_similarities(self, conv_features: torch.Tensor) -> torch.Tensor:
        """
        Cosine similarity + spatial max-pooling.

        Args:
            conv_features: (B, D, H, W)

        Returns:
            similarities: (B, C, M) in [-1, 1]
        """
        bsz, dim, _, _ = conv_features.shape
        num_classes, num_protos, _ = self.prototype_vectors.shape

        feats_norm = F.normalize(conv_features, p=2, dim=1)
        protos_norm = F.normalize(self.prototype_vectors, p=2, dim=2)
        protos_conv = protos_norm.view(num_classes * num_protos, dim, 1, 1)

        sim_maps = F.conv2d(feats_norm, protos_conv)
        similarities = F.adaptive_max_pool2d(sim_maps, 1).view(bsz, num_classes, num_protos)

        return similarities

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, 3, H, W)

        Returns:
            logits_sc:    (B, S, C)
            feature_map:  (B, 2048, H, W)
            similarities: (B, C, M)
        """
        feature_map = self.features(x)
        conv = self.add_on_layers(feature_map)

        similarities = self.compute_similarities(conv)

        outputs = []
        for c in range(self.num_classes):
            outputs.append(self.class_layers[c](similarities[:, c, :]))

        logits_cs = torch.stack(outputs, dim=1)       # (B, C, S)
        logits_sc = logits_cs.permute(0, 2, 1).contiguous()

        return logits_sc, feature_map, similarities


# =============================================================================
# BLIP DECODER WITH PROTOPNET ENCODER
# =============================================================================

class BLIP_Decoder(nn.Module):
    """
    ProtoPNet visual encoder + BERT decoder + optional decoder-side RAG.

    Classification:
        visual-only ProtoPNet branch

    Generation:
        BLIP/BERT decoder
        optionally enhanced with retrieved text embeddings
    """

    def __init__(
        self,
        args,
        tokenizer=None,
        image_size=224,
        prompt="",
        num_classes: int = 14,
        num_states: int = NUM_STATES,
    ):
        super().__init__()
        self.args = args
        self.tokenizer = tokenizer
        self.num_classes = num_classes
        self.num_states = num_states

        self.visual_encoder = ProtoPNetEncoder(
            num_classes=num_classes,
            num_states=num_states,
            num_prototypes_per_class=args.num_prototypes_per_class,
            prototype_dim=args.prototype_dim,
        )
        self.vision_width = self.visual_encoder.vision_width

        # ---------------------------------------------------------------------
        # Decoder-side RAG
        # ---------------------------------------------------------------------
        self.use_txt_crossattn = getattr(args, "use_txt_crossattn", False)
        self.clip_embed_dim = getattr(args, "clip_embed_dim", 512)
        self.gen_num_heads = getattr(args, "gen_num_heads", 8)
        self.gen_dropout = getattr(args, "gen_crossattn_dropout", 0.1)

        if self.use_txt_crossattn:
            self.txt_cross_attn = TextCrossAttention(
                vision_dim=self.vision_width,
                embed_dim=self.clip_embed_dim,
                num_heads=self.gen_num_heads,
                dropout=self.gen_dropout,
            )
            bert_encoder_width = self.clip_embed_dim
        else:
            self.txt_cross_attn = None
            bert_encoder_width = self.vision_width

        print(
            f"[MODEL] use_txt_crossattn={self.use_txt_crossattn}, "
            f"BERT encoder_width={bert_encoder_width}"
        )

        # ---------------------------------------------------------------------
        # Decoder
        # ---------------------------------------------------------------------
        decoder_config = BertConfig.from_json_file(
            getattr(args, "bert_config_path", "configs/bert_config.json")
        )
        decoder_config.encoder_width = bert_encoder_width
        decoder_config.add_cross_attention = True
        decoder_config.is_decoder = True

        self.text_decoder = BertLMHeadModel.from_pretrained(
            "bert-base-uncased",
            config=decoder_config,
            cache_dir="./pretrained_models",
        )
        self.text_decoder.resize_token_embeddings(len(self.tokenizer))

        self.prompt = prompt if prompt is not None else ""
        self.prompt_length = (
            len(self.tokenizer(self.prompt).input_ids) - 1 if self.prompt else 0
        )

    def _prepare_encoder_hidden_states(
        self,
        image_embeds: torch.Tensor,
        text_memory: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            image_embeds: (B, L, 2048)
            text_memory:  (B, K, D) or None
            text_mask:    (B, K) or None
        """
        if not self.use_txt_crossattn or text_memory is None:
            return image_embeds

        return self.txt_cross_attn(
            image_embeds,
            text_memory,
            text_mask=text_mask,
        )

    def forward(
        self,
        image: torch.Tensor,
        caption,
        cls_labels: torch.Tensor,
        criterion_cls: nn.Module,
        text_memory: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        """
        Training forward.

        Args:
            image:         (B, 3, H, W)
            caption:       list[str]
            cls_labels:    (B, C)
            criterion_cls: CombinedClassificationLoss
            text_memory:   (B, K, D) or None
            text_mask:     (B, K) or None

        Returns:
            loss_lm, loss_cls, loss_dict
        """
        device = image.device

        logits_sc, feature_map, similarities = self.visual_encoder(image)

        # Classification loss
        logits_cs = logits_sc.permute(0, 2, 1).contiguous()  # (B, C, S)
        loss_cls, loss_dict = criterion_cls(
            logits_cs=logits_cs,
            targets=cls_labels,
            similarities=similarities,
        )

        # Prepare decoder encoder states
        bsz, ch, h, w = feature_map.shape
        image_embeds = feature_map.view(bsz, ch, h * w).permute(0, 2, 1).contiguous()

        encoder_hidden_states = self._prepare_encoder_hidden_states(
            image_embeds=image_embeds,
            text_memory=text_memory,
            text_mask=text_mask,
        )

        encoder_atts = torch.ones(
            encoder_hidden_states.size()[:-1],
            dtype=torch.long,
            device=device,
        )

        # Teacher forcing
        text = self.tokenizer(
            caption,
            padding="longest",
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(device)

        text.input_ids[:, 0] = self.tokenizer.bos_token_id

        decoder_targets = text.input_ids.masked_fill(
            text.input_ids == self.tokenizer.pad_token_id,
            -100,
        )
        if self.prompt_length > 0:
            decoder_targets[:, :self.prompt_length] = -100

        decoder_output = self.text_decoder(
            text.input_ids,
            attention_mask=text.attention_mask,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_atts,
            labels=decoder_targets,
            return_dict=True,
        )

        loss_lm = decoder_output.loss
        return loss_lm, loss_cls, loss_dict

    @torch.no_grad()
    def generate(
        self,
        image: torch.Tensor,
        sample: bool = False,
        num_beams: int = 3,
        max_length: int = 100,
        min_length: int = 10,
        top_p: float = 0.9,
        repetition_penalty: float = 1.0,
        text_memory: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
    ):
        """
        Inference forward.

        Returns:
            captions:         list[str]
            cls_preds_list:   list[list[int]]
            cls_preds_logits: (B, C) positive-state probabilities
        """
        device = image.device

        logits_sc, feature_map, _ = self.visual_encoder(image)

        cls_probs = F.softmax(logits_sc, dim=1)           # (B, S, C)
        cls_preds_logits = cls_probs[:, STATE_POSITIVE, :]  # (B, C)
        cls_preds = torch.argmax(cls_probs, dim=1)        # (B, C)
        cls_preds_list = cls_preds.cpu().numpy().tolist()

        bsz, ch, h, w = feature_map.shape
        image_embeds = feature_map.view(bsz, ch, h * w).permute(0, 2, 1).contiguous()

        encoder_hidden_states = self._prepare_encoder_hidden_states(
            image_embeds=image_embeds,
            text_memory=text_memory,
            text_mask=text_mask,
        )

        image_atts = torch.ones(
            encoder_hidden_states.size()[:-1],
            dtype=torch.long,
            device=device,
        )

        model_kwargs = {
            "encoder_hidden_states": encoder_hidden_states,
            "encoder_attention_mask": image_atts,
        }

        if getattr(self.args, "use_ddp", True):
            prompts = []
            for states in cls_preds_list:
                prompt = " ".join([SCORES[s] for s in states]) + " "
                prompts.append(prompt)

            text = self.tokenizer(prompts, return_tensors="pt")
            input_ids = text.input_ids.to(device)
            attn_masks = text.attention_mask.to(device)
            input_ids[:, 0] = self.tokenizer.bos_token_id
            input_ids = input_ids[:, :-1]
            attn_masks = attn_masks[:, :-1]
        else:
            prompts = [""] * bsz
            input_ids = torch.full(
                (bsz, 1),
                self.tokenizer.bos_token_id,
                dtype=torch.long,
                device=device,
            )
            attn_masks = torch.ones_like(input_ids)

        outputs = self.text_decoder.generate(
            input_ids=input_ids,
            min_length=min_length,
            max_new_tokens=max_length,
            num_beams=num_beams,
            eos_token_id=self.tokenizer.sep_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
            repetition_penalty=repetition_penalty,
            attention_mask=attn_masks,
            **model_kwargs,
        )

        captions = []
        for i, output in enumerate(outputs):
            caption = self.tokenizer.decode(output, skip_special_tokens=True)
            if getattr(self.args, "use_ddp", True):
                captions.append(caption[len(prompts[i]):])
            else:
                captions.append(caption)

        return captions, cls_preds_list, cls_preds_logits


def blip_decoder(args, tokenizer, **kwargs):
    return BLIP_Decoder(args, tokenizer, **kwargs)


# =============================================================================
# CHECKPOINT HELPERS
# =============================================================================

def _extract_state_dict(ckpt_obj):
    if isinstance(ckpt_obj, dict):
        if "state_dict" in ckpt_obj:
            return ckpt_obj["state_dict"]
        if "model" in ckpt_obj:
            return ckpt_obj["model"]
        return ckpt_obj
    if hasattr(ckpt_obj, "state_dict"):
        return ckpt_obj.state_dict()
    raise TypeError(f"Unsupported checkpoint type: {type(ckpt_obj)}")


def load_ppnet_encoder_into_blip(blip_model, checkpoint_path, verbose=True):
    """
    Load only the ProtoPNet visual encoder weights into blip_model.visual_encoder.

    Expected Phase-1 keys:
      - features.*
      - add_on_layers.*
      - prototype_vectors
      - class_layers.*
    """
    if checkpoint_path is None:
        return blip_model

    if verbose:
        print(f"[LOAD] ProtoPNet encoder checkpoint: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location="cpu")
    sd = _extract_state_dict(ckpt)

    remapped = {}
    skipped = 0
    for k, v in sd.items():
        nk = k[7:] if k.startswith("module.") else k

        if "num_batches_tracked" in nk:
            skipped += 1
            continue

        # Legacy classification-branch cross-attention keys: unsupported, ignored.
        if nk.startswith("text_cross_attn"):
            continue

        if (
            nk.startswith("features.")
            or nk.startswith("add_on_layers.")
            or nk == "prototype_vectors"
            or nk.startswith("class_layers.")
        ):
            remapped["visual_encoder." + nk] = v

    msg = blip_model.load_state_dict(remapped, strict=False)

    if verbose:
        ve_missing = [k for k in msg.missing_keys if k.startswith("visual_encoder.")]
        ve_unexp = [k for k in msg.unexpected_keys if k.startswith("visual_encoder.")]
        print(f"[LOAD] visual_encoder remapped keys: {len(remapped)} (skipped={skipped})")
        print(f"[LOAD] visual_encoder missing: {len(ve_missing)}")
        if ve_missing:
            print("  sample missing:", ve_missing[:10])
        print(f"[LOAD] visual_encoder unexpected: {len(ve_unexp)}")
        if ve_unexp:
            print("  sample unexpected:", ve_unexp[:10])

    return blip_model