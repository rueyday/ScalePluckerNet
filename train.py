#!/usr/bin/env python3
"""Train the matcher (lib/model.py).  The defaults ARE the shipped recipe (v113/v114):

    python train.py --dataset <dataset> --name <run> [--gpu_mem_frac 0.7]

Data: the split written by synthetic_gen.py, <data_dir>/<dataset>_train (each epoch samples train_epoch_size
pairs from it) and <data_dir>/<dataset>_valid.  Resume a run with
--resume output/<dataset>/<run>/checkpoint.pth; warm-start the weights only with --init_from <ckpt>.
"""
import argparse
import logging
import os
import random
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib.dataloader import BucketBatchSampler, PairData, collate  # noqa: E402
from lib.trainer import Trainer  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', required=True)
    p.add_argument('--name', required=True, help='run name: output/<dataset>/<name>/')
    p.add_argument('--data_dir', default='./dataset')
    p.add_argument('--out_dir', default='output')
    p.add_argument('--resume', help='checkpoint to resume (weights, optimizer, schedule, epoch)')
    p.add_argument('--init_from', help='checkpoint to take the weights from, with a fresh optimizer and schedule')
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--train_epoch_size', type=int, default=32000, help='pairs per epoch (0 = the whole split)')
    p.add_argument('--lr', type=float, default=5e-4)
    p.add_argument('--schedule', default='cosine', choices=['cosine', 'exp'],
                   help='cosine: lr -> 1e-6 over the run (shipped); exp: lr x gamma per epoch (PlueckerNet\'s)')
    p.add_argument('--gamma', type=float, default=0.99, help='per-epoch decay for --schedule exp')
    p.add_argument('--iter_size', type=int, default=32, help='samples per optimizer step')
    p.add_argument('--max_lines', type=int, default=4000, help='uniform cap per cloud (as inference), GT matches of the dropped lines removed')
    p.add_argument('--batch_budget', type=int, default=16384, help='bucket batch <= budget // n')
    p.add_argument('--max_bucket', type=int, default=32, help='bucket batch <= max_bucket')
    p.add_argument('--mem_budget', type=int, default=8400000, help='bucket batch <= mem_budget // n^2 (0 = off)')
    p.add_argument('--workers', type=int, default=2, help='DataLoader workers')
    p.add_argument('--val_epoch_freq', type=int, default=1)
    p.add_argument('--val_max_iter', type=int, default=-1, help='validation pairs per epoch (-1 = all)')
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--gpu_mem_frac', type=float, default=0.0, help='cap this process at this share of GPU memory')
    p.add_argument('--seed', type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(format='%(asctime)s %(message)s', datefmt='%m/%d %H:%M:%S', level=logging.INFO,
                        handlers=[logging.StreamHandler(sys.stdout)])
    if args.gpu_mem_frac > 0:
        torch.cuda.set_per_process_memory_fraction(args.gpu_mem_frac, args.gpu)
    # NO TF32: the networks run in bf16 anyway, and TF32 in the fp32 geometry (the cdist behind the neighbour
    # ordering) changed 16% of nearest neighbours vs inference (2026-11-06; v113-v116 were trained with it on)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    random.seed(args.seed)
    np.random.seed(args.seed)                       # cap_cloud's draw when --workers 0
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True

    train = PairData(os.path.join(args.data_dir, f'{args.dataset}_train'), args.max_lines)
    sampler = BucketBatchSampler(train, args.train_epoch_size, args.batch_budget, args.max_bucket, args.mem_budget,
                                 args.seed)
    train_loader = DataLoader(train, batch_sampler=sampler, num_workers=args.workers, pin_memory=True,
                              persistent_workers=args.workers > 0, collate_fn=collate)
    val = PairData(os.path.join(args.data_dir, f'{args.dataset}_valid'), args.max_lines)
    val_loader = DataLoader(val, batch_size=1, num_workers=2, pin_memory=True, persistent_workers=True,
                            collate_fn=collate)
    logging.info(f'{args.name}: {sampler.epoch_size} pairs/epoch, {len(set(sampler.shapes))} shapes, '
                 f'{args.epochs} epochs')
    Trainer(args, train_loader, val_loader, sampler.epoch_size).train()


if __name__ == '__main__':
    main()
