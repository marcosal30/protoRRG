import os
import argparse

import numpy as np
import torch
from torch import nn

from modules.config_utils import load_yaml, expand_env_vars
from models.blip_proto import (
    ProtoPNetEncoder,
    compute_label_class_counts,
    compute_alpha_gamma_from_counts,
    compute_example_based_f1,
    STATE_POSITIVE,
    NUM_STATES,
)
from features.resnet_features import load_resnet_backbone_from_checkpoint
from dataset import create_classification_dataset, create_loader
from main_train import build_criterion_cls

os.environ["TOKENIZERS_PARALLELISM"] = "True"


# =============================================================================
# ARGUMENTS
# =============================================================================

def parse_args():
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to a phase-specific YAML file overriding the defaults below.",
    )
    pre_args, _ = pre_parser.parse_known_args()

    parser = argparse.ArgumentParser(parents=[pre_parser])

    # Data
    parser.add_argument("--image_dir", type=str, default="", help="Path to the image directory.")
    parser.add_argument("--ann_path", type=str, default="", help="Path to the annotation file.")
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=64)

    # ProtoPNet encoder
    parser.add_argument("--num_classes", type=int, default=14)
    parser.add_argument("--num_states", type=int, default=NUM_STATES)
    parser.add_argument("--num_prototypes_per_class", type=int, default=10)
    parser.add_argument("--prototype_dim", type=int, default=256)

    # Backbone init: a BLIP_Decoder/blip_resnet-style checkpoint (e.g. Phase 0),
    # loaded via features.resnet_features.load_resnet_backbone_from_checkpoint.
    # None => backbone stays randomly initialized.
    parser.add_argument("--ppnet_init_checkpoint", type=str, default=None)

    # Classification loss (ASL + Cluster)
    parser.add_argument("--alpha_beta", type=float, default=0.9999)
    parser.add_argument("--alpha_boost_present", type=float, default=2.0)
    parser.add_argument("--alpha_down_uncertain", type=float, default=1.0)
    parser.add_argument("--gamma_min", type=float, default=0.0)
    parser.add_argument("--gamma_max", type=float, default=2.0)
    parser.add_argument("--gamma_present", type=float, default=0.5)
    parser.add_argument("--coef_asl", type=float, default=1.0)
    parser.add_argument("--coef_clst", type=float, default=0.4)

    # Training
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--num_warm_epochs", type=int, default=5, help="Epochs with the backbone frozen (warm-only).")
    parser.add_argument("--save_dir", type=str, default="results/phase1_ppnet")
    parser.add_argument("--monitor_metric", type=str, default="cls_example_f1")

    # Learning rates
    parser.add_argument("--lr_features", type=float, default=5e-5)
    parser.add_argument("--lr_add_on", type=float, default=1e-4)
    parser.add_argument("--lr_prototypes", type=float, default=1e-4)
    parser.add_argument("--lr_last_layer", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.001)

    # Misc
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")

    merged = expand_env_vars(load_yaml(pre_args.config))
    if merged:
        parser.set_defaults(**merged)

    return parser.parse_args()


# =============================================================================
# WARM / JOINT MODE
# =============================================================================

def set_warm_mode(model: nn.Module, warm: bool):
    """Freeze (warm=True) or unfreeze (warm=False) the ResNet backbone."""
    for p in model.features.parameters():
        p.requires_grad = not warm
    for p in model.add_on_layers.parameters():
        p.requires_grad = True
    model.prototype_vectors.requires_grad = True
    for layer in model.class_layers:
        for p in layer.parameters():
            p.requires_grad = True


def create_optimizer_phase1(model: nn.Module, args, warm: bool):
    param_groups = []

    if not warm:
        param_groups.append({
            "params": list(model.features.parameters()),
            "lr": args.lr_features,
            "weight_decay": args.weight_decay,
            "name": "features",
        })

    param_groups.append({
        "params": list(model.add_on_layers.parameters()),
        "lr": args.lr_add_on,
        "weight_decay": args.weight_decay,
        "name": "add_on_layers",
    })

    param_groups.append({
        "params": [model.prototype_vectors],
        "lr": args.lr_prototypes,
        "weight_decay": 0.0,
        "name": "prototype_vectors",
    })

    param_groups.append({
        "params": list(model.class_layers.parameters()),
        "lr": args.lr_last_layer,
        "weight_decay": args.weight_decay,
        "name": "class_layers",
    })

    return torch.optim.Adam(param_groups)


# =============================================================================
# TRAIN / EVAL LOOPS
# =============================================================================

def train_one_epoch(model, loader, criterion_cls, optimizer, device):
    model.train()
    total_loss = 0.0
    n_batches = 0

    for images, cls_labels in loader:
        images = images.to(device)
        cls_labels = cls_labels.to(device)

        logits_sc, _, similarities = model(images)
        logits_cs = logits_sc.permute(0, 2, 1).contiguous()

        loss, _ = criterion_cls(logits_cs=logits_cs, targets=cls_labels, similarities=similarities)

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_value_(model.parameters(), 0.9)
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return {"train_loss": total_loss / max(n_batches, 1)}


@torch.no_grad()
def evaluate(model, loader, criterion_cls, device):
    model.eval()
    total_loss = 0.0
    n_batches = 0
    all_preds = []
    all_labels = []

    for images, cls_labels in loader:
        images = images.to(device)
        cls_labels = cls_labels.to(device)

        logits_sc, _, similarities = model(images)
        logits_cs = logits_sc.permute(0, 2, 1).contiguous()

        loss, _ = criterion_cls(logits_cs=logits_cs, targets=cls_labels, similarities=similarities)
        total_loss += loss.item()
        n_batches += 1

        preds = torch.argmax(logits_sc, dim=1)  # (B, C)
        all_preds.append(preds.cpu())
        all_labels.append(cls_labels.cpu())

    preds_t = torch.cat(all_preds, dim=0)
    labels_t = torch.cat(all_labels, dim=0)

    pred_bin = (preds_t == STATE_POSITIVE).long()
    true_bin = (labels_t == STATE_POSITIVE).long()
    precision, recall, f1 = compute_example_based_f1(pred_bin, true_bin)

    return {
        "val_loss": total_loss / max(n_batches, 1),
        "cls_example_precision": precision,
        "cls_example_recall": recall,
        "cls_example_f1": f1,
    }


# =============================================================================
# MAIN
# =============================================================================

def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True

    print("Creating dataset...")
    train_dataset, val_dataset, test_dataset = create_classification_dataset(args)
    print(f"Training samples:   {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Testing samples:    {len(test_dataset)}")

    train_loader, val_loader, test_loader = create_loader(
        [train_dataset, val_dataset, test_dataset],
        [None, None, None],
        batch_size=[args.batch_size] * 3,
        num_workers=[args.num_workers] * 3,
        is_trains=[True, False, False],
        collate_fns=[None, None, None],
    )

    print("\nBuilding model...")
    model = ProtoPNetEncoder(
        num_classes=args.num_classes,
        num_states=args.num_states,
        num_prototypes_per_class=args.num_prototypes_per_class,
        prototype_dim=args.prototype_dim,
    )

    if args.ppnet_init_checkpoint:
        load_resnet_backbone_from_checkpoint(model.features, args.ppnet_init_checkpoint)
    else:
        print("[INFO] No --ppnet_init_checkpoint provided. Backbone stays at ImageNet initialization.")

    model = model.to(device)

    print("\n" + "=" * 60)
    print("CLASSIFICATION LOSS SETUP")
    print("=" * 60)
    counts_lk = compute_label_class_counts(
        train_dataset.ann,
        num_labels=args.num_classes,
        num_classes_per_label=args.num_states,
    )
    alpha_lk, gamma_lk_target = compute_alpha_gamma_from_counts(
        counts_lk,
        present_class=STATE_POSITIVE,
        alpha_beta=args.alpha_beta,
        alpha_boost_present=args.alpha_boost_present,
        alpha_down_uncertain=args.alpha_down_uncertain,
        gamma_min=args.gamma_min,
        gamma_max=args.gamma_max,
        gamma_present=args.gamma_present,
    )
    criterion_cls = build_criterion_cls(args, alpha_lk, gamma_lk_target, device)

    warm_optimizer = create_optimizer_phase1(model, args, warm=True)
    joint_optimizer = create_optimizer_phase1(model, args, warm=False)

    best_metric = -1.0
    for epoch in range(1, args.epochs + 1):
        print(f"\n{'=' * 60}\nEPOCH {epoch}/{args.epochs}\n{'=' * 60}")

        warm = epoch <= args.num_warm_epochs
        set_warm_mode(model, warm=warm)
        optimizer = warm_optimizer if warm else joint_optimizer
        print(f"\tMode: {'warm (backbone frozen)' if warm else 'joint (backbone trainable)'}")

        train_log = train_one_epoch(model, train_loader, criterion_cls, optimizer, device)
        val_log = evaluate(model, val_loader, criterion_cls, device)
        print(f"\ttrain_loss={train_log['train_loss']:.4f}  val_loss={val_log['val_loss']:.4f}  "
              f"val_{args.monitor_metric}={val_log[args.monitor_metric]:.4f}")

        torch.save(model.state_dict(), os.path.join(args.save_dir, "model_latest.pth"))

        if val_log[args.monitor_metric] >= best_metric:
            best_metric = val_log[args.monitor_metric]
            torch.save(model.state_dict(), os.path.join(args.save_dir, "model_best.pth"))
            print(f"\tNew best {args.monitor_metric}={best_metric:.4f} -> saved model_best.pth")

    print("\nFinal test evaluation...")
    test_log = evaluate(model, test_loader, criterion_cls, device)
    print(f"\ttest_loss={test_log['val_loss']:.4f}  test_cls_example_f1={test_log['cls_example_f1']:.4f}")


if __name__ == "__main__":
    main()
