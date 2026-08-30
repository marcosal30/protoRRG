"""
Test script for protoRRG.
Dataset selected via --config (configs/test_mimic_cxr.yaml, configs/test_iu_xray.yaml).
"""

import os
import argparse
import numpy as np
import torch
from torch import nn

from transformers import BertTokenizer

from modules.metrics import compute_scores
from modules.tester import Tester
from modules.config_utils import load_yaml, expand_env_vars
from models.blip_proto import (
    blip_decoder,
    load_ppnet_encoder_into_blip,
    NUM_STATES,
)
from dataset import create_dataset_test, create_sampler, create_loader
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
        help="Path to a dataset-specific YAML file overriding the defaults below "
             "(e.g. configs/test_mimic_cxr.yaml or configs/test_iu_xray.yaml).",
    )
    pre_args, _ = pre_parser.parse_known_args()

    parser = argparse.ArgumentParser(parents=[pre_parser])

    # ============== DATA INPUT SETTINGS ==============
    parser.add_argument('--image_dir', type=str, default="/mimer/NOBACKUP/groups/naiss2023-6-336/msalme/ReportGenerationData/mimic-cxr-jpg/files_shorter_side512", help='the path to the directory containing the data.')
    parser.add_argument('--ann_path', type=str, default="/mimer/NOBACKUP/groups/naiss2023-6-336/msalme/protoRRG/XraySiglip/mimic_annotation_biomedclipcxr.json", help='the path to the directory containing the data.')

    parser.add_argument("--image_size", type=int, default=224)

    # ============== DATA LOADER SETTINGS ==============
    parser.add_argument("--dataset_name", type=str, default="mimic_cxr",
                        choices=["iu_xray", "mimic_cxr"])
    parser.add_argument("--threshold", type=int, default=10)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=16)

    # ============== MODEL SETTINGS ==============
    parser.add_argument('--load_pretrained', type=str, default='/mimer/NOBACKUP/groups/naiss2023-6-336/msalme/protoRRG/PPNet_RAG_ASL_promptMRG_RAG/results/proto_noclassRag_asl_decoder_rag_provacluster/model_best.pth', help='pretrained path if any')

    # ============== PROTOPNET HYPERPARAMS ==============
    parser.add_argument("--num_prototypes_per_class", type=int, default=10)
    parser.add_argument("--prototype_dim", type=int, default=256)

    # ============== TEXT CROSS-ATTENTION (Generation branch) ==============
    parser.add_argument("--use_txt_crossattn", action="store_true", default=True,
                        help="Enable text cross-attention on the generation branch.")
    parser.add_argument("--clip_embed_dim", type=int, default=512,
                        help="Dimension of retrieved text embeddings for decoder RAG.")
    parser.add_argument("--gen_num_heads", type=int, default=8,
                        help="Number of MHA heads in generation cross-attention.")
    parser.add_argument("--gen_crossattn_dropout", type=float, default=0.1,
                        help="Dropout rate in generation cross-attention.")
    parser.add_argument("--k_text", type=int, default=3,
                        help="Number of retrieved text embeddings for decoder RAG.")
    parser.add_argument("--lr_gen_crossattn", type=float, default=5e-5,
                        help="LR for generation-branch text cross-attention module.")
    parser.add_argument(
        "--faiss_index_dir", type=str,
        default="/mimer/NOBACKUP/groups/naiss2023-6-336/msalme/protoRRG/XraySiglip/faiss_index_biomedcxrclip",
        help="Directory containing text embeddings for decoder RAG.",
    )

    # ============== PPNet Phase 1 Checkpoint ==============
    parser.add_argument(
        "--ppnet_checkpoint", type=str,
        default=None,
        help="Path to Phase-1 ProtoPNetCrossAttn checkpoint.",
    )

    # ============== ASL LOSS PARAMETERS (unused at test) ==============
    parser.add_argument("--alpha_beta", type=float, default=0.9999)
    parser.add_argument("--alpha_boost_present", type=float, default=2.0)
    parser.add_argument("--alpha_down_uncertain", type=float, default=1.0)
    parser.add_argument("--gamma_min", type=float, default=0.0)
    parser.add_argument("--gamma_max", type=float, default=2.0)
    parser.add_argument("--gamma_present", type=float, default=0.5)

    # ============== LOSS COEFFICIENTS ==============
    parser.add_argument("--cls_weight", type=float, default=4.0)
    parser.add_argument("--coef_asl", type=float, default=1.0)
    parser.add_argument("--coef_clst", type=float, default=0.1)

    # ============== DDP (Diagnosis-Driven Prompts) ==============
    parser.add_argument("--use_ddp", action="store_true", default=True)

    # ============== MULTISTATE SETTINGS ==============
    parser.add_argument("--num_states", type=int, default=NUM_STATES)

    # ============== GENERATION SETTINGS ==============
    parser.add_argument("--beam_size", type=int, default=3)
    parser.add_argument("--gen_max_len", type=int, default=150)
    parser.add_argument("--gen_min_len", type=int, default=100)

    # ============== TRAINING SETTINGS (unused at test) ==============
    parser.add_argument("--n_gpu", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--num_warm_epochs", type=int, default=0)
    parser.add_argument("--save_dir", type=str, default="results/test_proto_noclassRag_asl_decoder_rag_provacluster2")
    parser.add_argument("--monitor_metric", type=str, default="ce_f1")

    # ============== LEARNING RATES (unused at test) ==============
    parser.add_argument("--init_lr", type=float, default=5e-5)
    parser.add_argument("--lr_features", type=float, default=5e-5)
    parser.add_argument("--lr_add_on", type=float, default=1e-4)
    parser.add_argument("--lr_prototypes", type=float, default=1e-4)
    parser.add_argument("--lr_last_layer", type=float, default=1e-4)
    parser.add_argument("--lr_cross_attn", type=float, default=1e-4)
    parser.add_argument("--lr_decoder", type=float, default=5e-5)

    # ============== OPTIMIZATION (unused at test) ==============
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--warmup_steps", type=int, default=2000)
    parser.add_argument("--warmup_lr", type=float, default=1e-6)
    parser.add_argument("--min_lr", type=float, default=5e-6)

    # ============== OTHERS ==============
    parser.add_argument("--chexbert_checkpoint_path", type=str, default=None,
                        help="Path to the CheXbert checkpoint (see https://github.com/stanfordmlgroup/CheXbert).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--distributed", default=False, type=bool)
    parser.add_argument("--dist_url", default="env://")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num_classes", type=int, default=14)

    # --config (if given) overrides the defaults below; CLI flags still
    # override everything, including --config.
    merged = expand_env_vars(load_yaml(pre_args.config))
    if merged:
        parser.set_defaults(**merged)

    return parser.parse_args()


# =============================================================================
# MAIN
# =============================================================================

def main():
    args = parse_args()

    print("=" * 70)
    print("PROTO-CROSSATTN-ASL TEST")
    print("=" * 70)
    print(f"Dataset:                {args.dataset_name}")
    print(f"CLIP embed dim:         {args.clip_embed_dim}")
    print(f"--- Generation Branch RAG ---")
    print(f"use_txt_crossattn:      {args.use_txt_crossattn}")
    print(f"gen_num_heads:          {args.gen_num_heads}")
    print(f"k_text:                 {args.k_text}")
    print(f"faiss_index_dir:        {args.faiss_index_dir}")
    print(f"Use DDP:                {args.use_ddp}")
    print(f"Num states:             {args.num_states}")
    print(f"Num classes:            {args.num_classes}")
    print(f"Load pretrained:        {args.load_pretrained}")
    print(f"PPNet checkpoint:       {args.ppnet_checkpoint}")
    print(f"max len:       {args.gen_max_len}")
    print(f"min len:       {args.gen_min_len}")
    print("=" * 70)

    # Initialize distributed mode
    utils.init_distributed_mode(args)
    device = torch.device(args.device)

    # Fix random seeds
    seed = args.seed + utils.get_rank()
    torch.manual_seed(args.seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = True

    # Tokenizer
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased", cache_dir="./pretrained_models")
    tokenizer.add_special_tokens({"bos_token": "[DEC]"})
    tokenizer.add_tokens(["[BLA]", "[POS]", "[NEG]", "[UNC]"])

    # Create test dataset
    print("\nCreating dataset...")
    test_dataset = create_dataset_test(f"generation_{args.dataset_name}", tokenizer, args)
    print(f"Testing samples: {len(test_dataset)}")

    samplers = [None]
    test_dataloader = create_loader(
        [test_dataset], samplers,
        batch_size=[args.batch_size],
        num_workers=[args.num_workers],
        is_trains=[False],
        collate_fns=[None],
    )[0]

    # Prompt template (DDP)
    if args.use_ddp:
        labels_temp = ["[BLA]"] * args.num_classes
        prompt_temp = " ".join(labels_temp) + " "
    else:
        prompt_temp = ""

    # Build model
    print("\nBuilding model...")
    model = blip_decoder(
        args, tokenizer,
        image_size=args.image_size,
        prompt=prompt_temp,
        num_classes=args.num_classes,
        num_states=args.num_states,
    )

    # Load full BLIP checkpoint
    if args.load_pretrained:
        print(f"\n--- Loading checkpoint: {args.load_pretrained} ---")
        state_dict = torch.load(args.load_pretrained, map_location="cpu")
        msg = model.load_state_dict(state_dict, strict=False)
        print(f"  Missing:    {len(msg.missing_keys)}")
        print(f"  Unexpected: {len(msg.unexpected_keys)}")
        if msg.missing_keys:
            print(f"  Missing keys: {msg.missing_keys[:10]}{'...' if len(msg.missing_keys) > 10 else ''}")
        if msg.unexpected_keys:
            print(f"  Unexpected keys: {msg.unexpected_keys[:10]}{'...' if len(msg.unexpected_keys) > 10 else ''}")
    elif args.ppnet_checkpoint:
        # If no full BLIP checkpoint, try loading Phase-1 PPNet into visual_encoder
        print(f"\n--- Loading Phase-1 PPNet into visual_encoder ---")
        model = load_ppnet_encoder_into_blip(model, args.ppnet_checkpoint, verbose=True)

    model = model.to(device)

    # DDP wrap
    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[args.gpu], find_unused_parameters=True,
        )

    # Criterion and metrics
    criterion_cls = nn.CrossEntropyLoss()
    metrics = compute_scores

    # Build tester and run
    tester = Tester(model, criterion_cls, metrics, args, device, test_dataloader)
    log = tester.test_blip()

    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)
    for key, value in log.items():
        if isinstance(value, float):
            print(f"  {key:40s}: {value:.4f}")
        else:
            print(f"  {key:40s}: {value}")


if __name__ == "__main__":
    main()
