import os
import argparse
import numpy as np
import torch
from torch import nn

from transformers import BertTokenizer

from modules.metrics import compute_scores
from modules.trainer import Trainer
from modules.config_utils import load_yaml, expand_env_vars
from models.blip_proto import (#
    blip_decoder,
    CombinedClassificationLoss,
    compute_label_class_counts,
    compute_alpha_gamma_from_counts,
    load_ppnet_encoder_into_blip,
    NUM_STATES,
)
from dataset import create_dataset, create_sampler, create_loader
from modules import utils

os.environ["TOKENIZERS_PARALLELISM"] = "True"


# =============================================================================
# ARGUMENTS
# =============================================================================

def parse_args():
    # --config is pre-parsed separately so its value can seed the defaults
    # of the main parser below, while remaining fully overridable from the CLI.
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to a phase-specific YAML file overriding the defaults below.",
    )
    pre_args, _ = pre_parser.parse_known_args()

    parser = argparse.ArgumentParser(parents=[pre_parser])

    # =========================
    # Data
    # =========================
    parser.add_argument(
        "--image_dir",
        type=str,
        default="/mimer/NOBACKUP/groups/naiss2023-6-336/msalme/ReportGenerationData/mimic-cxr-jpg/files_shorter_side512",
        help="Path to the image directory.",
    )
    parser.add_argument(
        "--ann_path",
        type=str,
        default="/mimer/NOBACKUP/groups/naiss2023-6-336/msalme/protoRRG/XraySiglip/mimic_annotation_biomedclipcxr.json",
        help="Path to the main annotation file.",
    )
    parser.add_argument(
        "--image_size",
        type=int,
        default=224,
        help="Input image size.",
    )

    # =========================
    # Data loader
    # =========================
    parser.add_argument(
        "--dataset_name",
        type=str,
        default="mimic_cxr",
        choices=["iu_xray", "mimic_cxr"],
        help="Dataset name.",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=10,
        help="Legacy arg kept for compatibility.",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Number of dataloader workers.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Batch size.",
    )

    # =========================
    # ProtoPNet encoder
    # =========================
    parser.add_argument(
        "--num_classes",
        type=int,
        default=14,
        help="Number of conditions.",
    )
    parser.add_argument(
        "--num_states",
        type=int,
        default=NUM_STATES,
        help="Number of states per condition.",
    )
    parser.add_argument(
        "--num_prototypes_per_class",
        type=int,
        default=10,
        help="Number of prototypes per class.",
    )
    parser.add_argument(
        "--prototype_dim",
        type=int,
        default=256,
        help="Prototype dimensionality.",
    )
    parser.add_argument(
        "--ppnet_checkpoint",
        type=str,
        default="/mimer/NOBACKUP/groups/naiss2023-6-336/msalme/protoRRG/PPNetBiomedclipcxr/saved_models/resnet101/protopnet_resnet101_M10_ASL_no_xattn_20260407_104342/epoch_5.pth",
        help="Checkpoint from ProtoPNet Phase 1 used to initialize visual_encoder.",
    )

    # =========================
    # Decoder initialization
    # =========================
    parser.add_argument(
        "--bert_config_path",
        type=str,
        default="configs/bert_config.json",
        help="Path to the BERT decoder config JSON.",
    )

    # =========================
    # Generation
    # =========================
    parser.add_argument(
        "--use_ddp",
        action="store_true",
        default=True,
        help="Use diagnosis-driven prompts built from predicted states.",
    )
    parser.add_argument(
        "--beam_size",
        type=int,
        default=3,
        help="Beam size for generation.",
    )
    parser.add_argument(
        "--gen_max_len",
        type=int,
        default=150,
        help="Maximum generated length.",
    )
    parser.add_argument(
        "--gen_min_len",
        type=int,
        default=100,
        help="Minimum generated length.",
    )

    # =========================
    # Decoder RAG only
    # =========================
    parser.add_argument(
        "--use_txt_crossattn",
        action="store_true",
        default=True,
        help="Enable text cross-attention on the generation branch.",
    )
    parser.add_argument(
        "--clip_embed_dim",
        type=int,
        default=512,
        help="Dimension of retrieved text embeddings for decoder RAG.",
    )
    parser.add_argument(
        "--faiss_index_dir",
        type=str,
        default="/mimer/NOBACKUP/groups/naiss2023-6-336/msalme/protoRRG/XraySiglip/faiss_index_biomedcxrclip",
        help="Directory containing text embeddings for decoder RAG.",
    )
    parser.add_argument(
        "--k_text",
        type=int,
        default=3,
        help="Number of retrieved text embeddings for decoder RAG.",
    )

    # =========================
    # Classification loss (ASL + Cluster)
    # =========================
    parser.add_argument(
        "--alpha_beta",
        type=float,
        default=0.9999,
        help="Beta for effective-number alpha weights.",
    )
    parser.add_argument(
        "--alpha_boost_present",
        type=float,
        default=2.0,
        help="Multiplier for alpha on present state.",
    )
    parser.add_argument(
        "--alpha_down_uncertain",
        type=float,
        default=1.0,
        help="Multiplier for alpha on uncertain state.",
    )
    parser.add_argument(
        "--gamma_min",
        type=float,
        default=0.0,
        help="Minimum gamma value.",
    )
    parser.add_argument(
        "--gamma_max",
        type=float,
        default=2.0,
        help="Maximum gamma value.",
    )
    parser.add_argument(
        "--gamma_present",
        type=float,
        default=0.5,
        help="Fixed gamma for present state.",
    )
    parser.add_argument(
        "--cls_weight",
        type=float,
        default=4.0,
        help="Weight of classification loss vs LM loss.",
    )
    parser.add_argument(
        "--coef_asl",
        type=float,
        default=1.0,
        help="Main ASL loss coefficient.",
    )
    parser.add_argument(
        "--coef_clst",
        type=float,
        default=0.4,
        help="Cluster loss coefficient.",
    )

    # =========================
    # Training
    # =========================
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default="results/proto_decoder_rag_124",
        help="Directory to save checkpoints.",
    )
    parser.add_argument(
        "--monitor_metric",
        type=str,
        default="ce_f1",
        help="Validation metric to monitor.",
    )

    # =========================
    # Learning rates
    # =========================
    parser.add_argument(
        "--init_lr",
        type=float,
        default=5e-5,
        help="Base LR used by scheduler.",
    )
    parser.add_argument(
        "--lr_features",
        type=float,
        default=5e-5,
        help="LR for ResNet feature extractor.",
    )
    parser.add_argument(
        "--lr_add_on",
        type=float,
        default=1e-4,
        help="LR for ProtoPNet add-on layers.",
    )
    parser.add_argument(
        "--lr_prototypes",
        type=float,
        default=1e-4,
        help="LR for prototype vectors.",
    )
    parser.add_argument(
        "--lr_last_layer",
        type=float,
        default=1e-4,
        help="LR for per-class classification layers.",
    )
    parser.add_argument(
        "--lr_decoder",
        type=float,
        default=5e-5,
        help="LR for BERT decoder.",
    )
    parser.add_argument(
        "--lr_gen_crossattn",
        type=float,
        default=5e-5,
        help="LR for decoder-side text cross-attention.",
    )

    # =========================
    # Optimization
    # =========================
    parser.add_argument(
        "--min_lr",
        type=float,
        default=5e-6,
        help="Minimum LR.",
    )
    parser.add_argument(
        "--warmup_lr",
        type=float,
        default=5e-7,
        help="Warmup start LR.",
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=0.001,
        help="Weight decay.",
    )
    parser.add_argument(
        "--warmup_steps",
        type=int,
        default=2000,
        help="Warmup steps.",
    )

    # =========================
    # Misc
    # =========================
    parser.add_argument(
        "--chexbert_checkpoint_path",
        type=str,
        default=None,
        help="Path to the CheXbert checkpoint (see https://github.com/stanfordmlgroup/CheXbert).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=9233,
        help="Random seed.",
    )
    parser.add_argument(
        "--distributed",
        default=False,
        type=bool,
        help="Use distributed training.",
    )
    parser.add_argument(
        "--dist_url",
        default="env://",
        help="URL used to set up distributed training.",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="Device to use.",
    )
    parser.add_argument(
        "--n_gpu",
        type=int,
        default=1,
        help="Number of GPUs.",
    )

    # --config (if given) overrides the defaults below; CLI flags still
    # override everything, including --config.
    merged = expand_env_vars(load_yaml(pre_args.config))
    if merged:
        parser.set_defaults(**merged)

    return parser.parse_args()


# =============================================================================
# OPERATING CONDITIONS PRINT
# =============================================================================

def print_operating_conditions(args, tokenizer=None):
    """
    Print the actual operating conditions of the run.
    Useful for quick sanity checks and for having a self-contained log header.
    """
    print("\n" + "=" * 80)
    print("OPERATING CONDITIONS")
    print("=" * 80)

    # Data
    print("[DATA]")
    print(f"  dataset_name           : {args.dataset_name}")
    print(f"  image_size             : {args.image_size}")
    print(f"  batch_size             : {args.batch_size}")
    print(f"  num_workers            : {args.num_workers}")
    print(f"  ann_path               : {args.ann_path}")

    # Model
    print("[MODEL]")
    print(f"  num_classes            : {args.num_classes}")
    print(f"  num_states             : {args.num_states}")
    print(f"  num_prototypes/class   : {args.num_prototypes_per_class}")
    print(f"  prototype_dim          : {args.prototype_dim}")

    # Init
    print("[INIT]")
    print(f"  ppnet_checkpoint       : {args.ppnet_checkpoint}")

    # Generation / DDP prompts
    print("[GENERATION]")
    print(f"  use_ddp (prompts)      : {args.use_ddp}")
    print(f"  beam_size              : {args.beam_size}")
    print(f"  gen_min_len            : {args.gen_min_len}")
    print(f"  gen_max_len            : {args.gen_max_len}")

    # Decoder-side RAG
    print("[RAG]")
    print(f"  use_txt_crossattn      : {args.use_txt_crossattn}")
    if args.use_txt_crossattn:
        print(f"  clip_embed_dim         : {args.clip_embed_dim}")
        print(f"  k_text                 : {args.k_text}")
        print(f"  faiss_index_dir        : {args.faiss_index_dir}")
    else:
        print("  (text cross-attention disabled)")

    # Classification loss
    print("[CLS LOSS]")
    print(f"  cls_weight (vs LM)     : {args.cls_weight}")
    print(f"  coef_asl/clst          : {args.coef_asl} / {args.coef_clst}")
    print(f"  alpha_beta             : {args.alpha_beta}")
    print(f"  alpha_boost_present    : {args.alpha_boost_present}")
    print(f"  alpha_down_uncertain   : {args.alpha_down_uncertain}")
    print(f"  gamma_min/max/present  : {args.gamma_min} / {args.gamma_max} / {args.gamma_present}")

    # Training / optim
    print("[TRAIN]")
    print(f"  epochs                 : {args.epochs}")
    print(f"  save_dir               : {args.save_dir}")
    print(f"  monitor_metric         : {args.monitor_metric}")
    print(f"  seed                   : {args.seed}")

    print("[OPTIM]")
    print(f"  init_lr / min_lr       : {args.init_lr} / {args.min_lr}")
    print(f"  warmup_lr / steps      : {args.warmup_lr} / {args.warmup_steps}")
    print(f"  weight_decay           : {args.weight_decay}")
    print(f"  lr_features            : {args.lr_features}")
    print(f"  lr_add_on              : {args.lr_add_on}")
    print(f"  lr_prototypes          : {args.lr_prototypes}")
    print(f"  lr_last_layer          : {args.lr_last_layer}")
    print(f"  lr_decoder             : {args.lr_decoder}")
    print(f"  lr_gen_crossattn       : {args.lr_gen_crossattn}")

    # Runtime
    print("[RUNTIME]")
    print(f"  device                 : {args.device}")
    print(f"  distributed            : {args.distributed}")
    print(f"  n_gpu                  : {args.n_gpu}")
    if torch.cuda.is_available():
        print(f"  torch                  : {torch.__version__}")
        print(f"  cuda device 0          : {torch.cuda.get_device_name(0)}")
        print(f"  cuda cap 0             : {torch.cuda.get_device_capability(0)}")

    # Tokenizer
    if tokenizer is not None:
        print("[TOKENIZER]")
        print(f"  vocab_size             : {len(tokenizer)}")
        print(
            f"  bos / eos / pad        : "
            f"{tokenizer.bos_token}({tokenizer.bos_token_id}) / "
            f"{tokenizer.sep_token}({tokenizer.sep_token_id}) / "
            f"{tokenizer.pad_token}({tokenizer.pad_token_id})"
        )

    print("=" * 80 + "\n")


# =============================================================================
# OPTIMIZER
# =============================================================================

def create_optimizer(model: nn.Module, args):
    """
    Component-specific optimizer:
      - ProtoPNet visual encoder
      - Optional decoder-side txt cross-attn
      - BERT decoder
    """
    param_groups = []

    param_groups.append({
        "params": list(model.visual_encoder.features.parameters()),
        "lr": args.lr_features,
        "weight_decay": args.weight_decay,
        "name": "features",
    })

    param_groups.append({
        "params": list(model.visual_encoder.add_on_layers.parameters()),
        "lr": args.lr_add_on,
        "weight_decay": args.weight_decay,
        "name": "add_on_layers",
    })

    param_groups.append({
        "params": [model.visual_encoder.prototype_vectors],
        "lr": args.lr_prototypes,
        "weight_decay": 0.0,
        "name": "prototype_vectors",
    })

    param_groups.append({
        "params": list(model.visual_encoder.class_layers.parameters()),
        "lr": args.lr_last_layer,
        "weight_decay": args.weight_decay,
        "name": "class_layers",
    })

    if getattr(model, "txt_cross_attn", None) is not None:
        param_groups.append({
            "params": list(model.txt_cross_attn.parameters()),
            "lr": args.lr_gen_crossattn,
            "weight_decay": args.weight_decay,
            "name": "txt_cross_attn_gen",
        })

    param_groups.append({
        "params": list(model.text_decoder.parameters()),
        "lr": args.lr_decoder,
        "weight_decay": args.weight_decay,
        "name": "text_decoder",
    })

    print("\nOptimizer parameter groups:")
    total_params = 0
    for pg in param_groups:
        num_params = sum(p.numel() for p in pg["params"])
        total_params += num_params
        print(f"  {pg['name']}: lr={pg['lr']:.2e}, wd={pg['weight_decay']}, params={num_params:,}")
    print(f"  TOTAL: {total_params:,} parameters")

    return torch.optim.AdamW(param_groups)


# =============================================================================
# CLS LOSS BUILDER
# =============================================================================

def build_criterion_cls(args, alpha_lk, gamma_lk_target, device):
    """
    Build the classification loss module: ASL + Cluster.
    """
    coefs = {
        "asl": args.coef_asl,
        "cluster": args.coef_clst,
    }

    criterion_cls = CombinedClassificationLoss(
        alpha_lk=alpha_lk,
        gamma_lk_target=gamma_lk_target,
        coefs=coefs,
    ).to(device)
    print(
        "[CLS LOSS] Using ASL (focal softmax with per-(label,state) alpha/gamma) "
        "+ Cluster"
    )

    return criterion_cls


# =============================================================================
# MAIN
# =============================================================================

def main():
    args = parse_args()

    # -------------------------
    # Distributed setup
    # -------------------------
    utils.init_distributed_mode(args)
    device = torch.device(args.device)

    # -------------------------
    # Reproducibility
    # -------------------------
    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = True

    # -------------------------
    # Tokenizer
    # -------------------------
    tokenizer = BertTokenizer.from_pretrained(
        "bert-base-uncased",
        cache_dir="./pretrained_models",
    )
    tokenizer.add_special_tokens({"bos_token": "[DEC]"})
    tokenizer.add_tokens(["[BLA]", "[POS]", "[NEG]", "[UNC]"])

    # -------------------------
    # Operating conditions
    # -------------------------
    print_operating_conditions(args, tokenizer=tokenizer)

    # -------------------------
    # Dataset
    # -------------------------
    print("Creating dataset...")
    train_dataset, val_dataset, test_dataset = create_dataset(
        f"generation_{args.dataset_name}",
        tokenizer,
        args,
    )
    print(f"Training samples:   {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Testing samples:    {len(test_dataset)}")

    # -------------------------
    # Build class counts for Proto loss
    # -------------------------
    print("\n" + "=" * 60)
    print("CLASSIFICATION LOSS SETUP")
    print("=" * 60)

    train_ann_list = train_dataset.ann
    counts_lk = compute_label_class_counts(
        train_ann_list,
        num_labels=args.num_classes,
        num_classes_per_label=args.num_states,
    )
    print(f"Label-class counts shape: {counts_lk.shape}")
    print(f"Counts:\n{counts_lk}")

    alpha_lk, gamma_lk_target = compute_alpha_gamma_from_counts(
        counts_lk,
        present_class=1,
        alpha_beta=args.alpha_beta,
        alpha_boost_present=args.alpha_boost_present,
        alpha_down_uncertain=args.alpha_down_uncertain,
        gamma_min=args.gamma_min,
        gamma_max=args.gamma_max,
        gamma_present=args.gamma_present,
    )
    print(f"\nAlpha (C x S):\n{alpha_lk}")
    print(f"\nGamma TARGET (C x S):\n{gamma_lk_target}")
    print("=" * 60)

    # -------------------------
    # Samplers / loaders
    # -------------------------
    if args.distributed:
        num_tasks = utils.get_world_size()
        global_rank = utils.get_rank()
        samplers = create_sampler(
            [train_dataset, val_dataset, test_dataset],
            [True, False, False],
            num_tasks,
            global_rank,
        )
        samplers = [samplers[0], None, None]
    else:
        samplers = [None, None, None]

    train_dataloader, val_dataloader, test_dataloader = create_loader(
        [train_dataset, val_dataset, test_dataset],
        samplers,
        batch_size=[args.batch_size] * 3,
        num_workers=[args.num_workers] * 3,
        is_trains=[True, False, False],
        collate_fns=[None, None, None],
    )

    # -------------------------
    # Prompt template
    # -------------------------
    if args.use_ddp:
        labels_temp = ["[BLA]"] * args.num_classes
        prompt_temp = " ".join(labels_temp) + " "
    else:
        prompt_temp = ""

    # -------------------------
    # Model
    # -------------------------
    print("\nBuilding model...")
    model = blip_decoder(
        args,
        tokenizer,
        image_size=args.image_size,
        prompt=prompt_temp,
        num_classes=args.num_classes,
        num_states=args.num_states,
    )

    # Visual encoder init from ProtoPNet Phase 1
    if args.ppnet_checkpoint:
        model = load_ppnet_encoder_into_blip(
            model,
            args.ppnet_checkpoint,
            verbose=True,
        )
    else:
        print("[INFO] No --ppnet_checkpoint provided. Backbone stays at ImageNet initialization.")

    model = model.to(device)

    # -------------------------
    # Optimizer
    # -------------------------
    optimizer = create_optimizer(model, args)

    # -------------------------
    # Classification loss
    # -------------------------
    criterion_cls = build_criterion_cls(args, alpha_lk, gamma_lk_target, device)

    metrics = compute_scores

    # -------------------------
    # DDP
    # -------------------------
    model_without_ddp = model
    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[args.gpu],
            find_unused_parameters=True,
        )
        model_without_ddp = model.module

    # -------------------------
    # Trainer
    # -------------------------
    trainer = Trainer(
        model=model,
        criterion_cls=criterion_cls,
        metric_ftns=metrics,
        args=args,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        test_dataloader=test_dataloader,
        device=device,
        is_main_process=utils.is_main_process,
        optimizer=optimizer,
    )
    trainer.train()


if __name__ == "__main__":
    main()