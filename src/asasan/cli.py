"""Command-line flags shared by the training scripts."""
import argparse

from .config import Config

ATTENTIONS = ["dpca", "se", "eca", "cbam", "coord"]


def add_common_args(ap: argparse.ArgumentParser) -> argparse.ArgumentParser:
    d = Config()
    ap.add_argument("--data_root", default=d.data_root)
    ap.add_argument("--out_dir", default=d.out_dir)
    ap.add_argument("--attention", default=d.attention, choices=ATTENTIONS)
    ap.add_argument("--no_attention", action="store_true", help="plain Swin (no attention module)")
    ap.add_argument("--no_dual_stream", action="store_true")
    ap.add_argument("--seg_only_head", action="store_true")
    ap.add_argument("--epochs", type=int, default=d.epochs)
    ap.add_argument("--batch_size", type=int, default=d.batch_size)
    ap.add_argument("--lr", type=float, default=d.lr)
    ap.add_argument("--weight_decay", type=float, default=d.weight_decay)
    ap.add_argument("--img_size", type=int, default=d.img_size)
    ap.add_argument("--seed", type=int, default=d.seed)
    ap.add_argument("--num_workers", type=int, default=d.num_workers)
    ap.add_argument("--patience", type=int, default=d.early_stop_patience)
    ap.add_argument("--no_pretrained", action="store_true")
    ap.add_argument("--no_amp", action="store_true")
    return ap


def cfg_from_args(args) -> Config:
    cfg = Config()
    cfg.data_root = args.data_root
    cfg.out_dir = args.out_dir
    cfg.attention = args.attention
    cfg.use_attention = not args.no_attention
    cfg.use_dual_stream = not args.no_dual_stream
    cfg.seg_only_head = args.seg_only_head
    cfg.epochs = args.epochs
    cfg.batch_size = args.batch_size
    cfg.lr = args.lr
    cfg.weight_decay = args.weight_decay
    cfg.img_size = args.img_size
    cfg.seed = args.seed
    cfg.num_workers = args.num_workers
    cfg.early_stop_patience = args.patience
    cfg.pretrained = not args.no_pretrained
    cfg.amp = not args.no_amp
    return cfg
