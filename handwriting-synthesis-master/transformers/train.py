"""
Training script for Transformer-based Handwriting Synthesis.

Usage:
    python train.py                          # train with default settings
    python train.py --epochs 200 --lr 0.0003 # custom hyperparameters
    python train.py --resume checkpoint.pt   # resume from checkpoint
"""

from __future__ import print_function
import argparse
import os
import sys
import time
import math
from collections import deque
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from model import create_model, compute_nll_loss
from dataset import create_data_loaders


def get_args():
    parser = argparse.ArgumentParser(description='Train Handwriting Transformer')

    # Data
    parser.add_argument('--data-dir', type=str, default='../data/processed/',
                        help='Directory containing preprocessed .npy files')

    # Model architecture
    parser.add_argument('--d-model', type=int, default=256,
                        help='Model hidden dimension')
    parser.add_argument('--n-heads', type=int, default=4,
                        help='Number of self-attention heads')
    parser.add_argument('--n-decoder-layers', type=int, default=4,
                        help='Number of decoder layers')
    parser.add_argument('--n-encoder-layers', type=int, default=2,
                        help='Number of text encoder layers')
    parser.add_argument('--d-ff', type=int, default=512,
                        help='Feed-forward dimension')
    parser.add_argument('--n-gaussian', type=int, default=10,
                        help='Gaussian attention mixture components')
    parser.add_argument('--n-mixture', type=int, default=20,
                        help='MDN output mixture components')
    parser.add_argument('--dropout', type=float, default=0.1,
                        help='Dropout rate')

    # Training
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Training batch size')
    parser.add_argument('--val-batch-size', type=int, default=32,
                        help='Validation batch size')
    parser.add_argument('--lr', type=float, default=0.0002,
                        help='Initial learning rate')
    parser.add_argument('--lr-decay', type=float, default=0.98,
                        help='LR decay factor per epoch')
    parser.add_argument('--min-lr', type=float, default=0.00001,
                        help='Minimum learning rate')
    parser.add_argument('--grad-clip', type=float, default=10.0,
                        help='Gradient clipping norm')
    parser.add_argument('--weight-decay', type=float, default=0.0,
                        help='Weight decay (L2 regularization)')

    # Checkpointing
    parser.add_argument('--checkpoint-dir', type=str, default='checkpoints_transformer',
                        help='Directory to save checkpoints')
    parser.add_argument('--log-dir', type=str, default='logs_transformer',
                        help='Directory to save logs')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--save-every', type=int, default=5,
                        help='Save checkpoint every N epochs')
    parser.add_argument('--log-interval', type=int, default=50,
                        help='Log every N training steps')

    # System
    parser.add_argument('--device', type=str, default='auto',
                        help="Device: 'cpu', 'cuda', or 'auto'")
    parser.add_argument('--seed', type=int, default=2018,
                        help='Random seed')

    # Patience / early stopping
    parser.add_argument('--patience', type=int, default=15,
                        help='Early stopping patience (epochs without improvement)')

    return parser.parse_args()


class Trainer:
    """Training loop manager for HandwritingTransformer."""

    def __init__(self, args):
        self.args = args

        # Device
        if args.device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(args.device)
        print(f"Using device: {self.device}")

        # Seed
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        if self.device.type == 'cuda':
            torch.cuda.manual_seed_all(args.seed)

        # Data
        print("Loading data...")
        self.train_loader, self.val_loader = create_data_loaders(
            data_dir=args.data_dir,
            batch_size=args.batch_size,
            val_batch_size=args.val_batch_size,
            seed=args.seed,
        )

        # Model
        print("Creating model...")
        self.model = create_model(
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_decoder_layers=args.n_decoder_layers,
            n_encoder_layers=args.n_encoder_layers,
            d_ff=args.d_ff,
            n_gaussian_components=args.n_gaussian,
            n_mixture_components=args.n_mixture,
            dropout=args.dropout,
            device=self.device,
        )

        # Optimizer
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
            betas=(0.9, 0.999),
            eps=1e-8,
        )

        # LR Scheduler — exponential decay per epoch
        self.scheduler = optim.lr_scheduler.ExponentialLR(
            self.optimizer, gamma=args.lr_decay
        )

        # State
        self.start_epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')
        self.epochs_without_improvement = 0

        # Logging
        os.makedirs(args.checkpoint_dir, exist_ok=True)
        os.makedirs(args.log_dir, exist_ok=True)

        date_str = datetime.now().strftime('%Y-%m-%d_%H-%M')
        self.log_file = os.path.join(args.log_dir, f'train_{date_str}.log')

        # Resume
        if args.resume:
            self._load_checkpoint(args.resume)

    def _log(self, msg):
        """Log message to console and file."""
        print(msg)
        with open(self.log_file, 'a') as f:
            f.write(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n")

    def _save_checkpoint(self, epoch, is_best=False):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'args': self.args,
        }

        path = os.path.join(self.args.checkpoint_dir, f'checkpoint_epoch_{epoch}.pt')
        torch.save(checkpoint, path)
        self._log(f"Saved checkpoint: {path}")

        if is_best:
            best_path = os.path.join(self.args.checkpoint_dir, 'best_model.pt')
            torch.save(checkpoint, best_path)
            self._log(f"Saved best model: {best_path}")

    def _load_checkpoint(self, path):
        """Load model from checkpoint."""
        self._log(f"Loading checkpoint: {path}")
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.start_epoch = checkpoint['epoch'] + 1
        self.global_step = checkpoint.get('global_step', 0)
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        self._log(f"Resumed from epoch {self.start_epoch}, best_val_loss={self.best_val_loss:.6f}")

    def train_epoch(self, epoch):
        """Run one training epoch."""
        self.model.train()
        loss_history = deque(maxlen=100)
        epoch_loss = 0.0
        n_batches = 0
        t_start = time.time()

        for batch_idx, batch in enumerate(self.train_loader):
            # Move to device
            x = batch['x'].to(self.device)
            y = batch['y'].to(self.device)
            x_len = batch['x_len'].to(self.device)
            c = batch['c'].to(self.device)
            c_len = batch['c_len'].to(self.device)

            # Forward
            pis, mus, sigmas, rhos, es, phi_list = self.model(x, c, c_len, x_len)

            # Loss
            loss = compute_nll_loss(y, x_len, pis, mus, sigmas, rhos, es)

            if torch.isnan(loss) or torch.isinf(loss):
                self._log(f"WARNING: NaN/Inf loss at step {self.global_step}, skipping batch")
                continue

            # Backward
            self.optimizer.zero_grad()
            loss.backward()

            # Gradient clipping
            grad_norm = nn.utils.clip_grad_norm_(
                self.model.parameters(), self.args.grad_clip
            )

            self.optimizer.step()

            # Logging
            loss_val = loss.item()
            loss_history.append(loss_val)
            epoch_loss += loss_val
            n_batches += 1
            self.global_step += 1

            if self.global_step % self.args.log_interval == 0:
                avg_loss = sum(loss_history) / len(loss_history)
                lr = self.optimizer.param_groups[0]['lr']
                elapsed = time.time() - t_start
                self._log(
                    f"  [step {self.global_step:>7}]  "
                    f"loss: {avg_loss:.6f}  "
                    f"grad_norm: {grad_norm:.4f}  "
                    f"lr: {lr:.6f}  "
                    f"time: {elapsed:.1f}s"
                )

        avg_epoch_loss = epoch_loss / max(n_batches, 1)
        return avg_epoch_loss

    @torch.no_grad()
    def validate(self):
        """Run validation and return average loss."""
        self.model.eval()
        total_loss = 0.0
        n_batches = 0

        for batch in self.val_loader:
            x = batch['x'].to(self.device)
            y = batch['y'].to(self.device)
            x_len = batch['x_len'].to(self.device)
            c = batch['c'].to(self.device)
            c_len = batch['c_len'].to(self.device)

            pis, mus, sigmas, rhos, es, _ = self.model(x, c, c_len, x_len)
            loss = compute_nll_loss(y, x_len, pis, mus, sigmas, rhos, es)

            if not (torch.isnan(loss) or torch.isinf(loss)):
                total_loss += loss.item()
                n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
        return avg_loss

    def train(self):
        """Full training loop."""
        self._log("=" * 70)
        self._log("Starting training")
        self._log(f"  Epochs: {self.args.epochs}")
        self._log(f"  Batch size: {self.args.batch_size}")
        self._log(f"  Learning rate: {self.args.lr}")
        self._log(f"  Device: {self.device}")
        self._log(f"  Patience: {self.args.patience}")
        self._log("=" * 70)

        for epoch in range(self.start_epoch, self.args.epochs):
            t_epoch = time.time()
            self._log(f"\n{'='*30} Epoch {epoch+1}/{self.args.epochs} {'='*30}")

            # Train
            train_loss = self.train_epoch(epoch)

            # Validate
            val_loss = self.validate()

            # LR scheduling
            current_lr = self.optimizer.param_groups[0]['lr']
            if current_lr > self.args.min_lr:
                self.scheduler.step()

            epoch_time = time.time() - t_epoch
            self._log(
                f"\n  Epoch {epoch+1} summary:  "
                f"train_loss={train_loss:.6f}  "
                f"val_loss={val_loss:.6f}  "
                f"lr={current_lr:.6f}  "
                f"time={epoch_time:.1f}s"
            )

            # Checkpointing
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
                self.epochs_without_improvement = 0
                self._log(f"  *** New best validation loss: {val_loss:.6f} ***")
            else:
                self.epochs_without_improvement += 1
                self._log(
                    f"  No improvement for {self.epochs_without_improvement}/{self.args.patience} epochs"
                )

            if (epoch + 1) % self.args.save_every == 0 or is_best:
                self._save_checkpoint(epoch, is_best=is_best)

            # Early stopping
            if self.epochs_without_improvement >= self.args.patience:
                self._log(f"\nEarly stopping after {epoch+1} epochs (patience={self.args.patience})")
                self._save_checkpoint(epoch, is_best=False)
                break

        self._log(f"\nTraining complete. Best validation loss: {self.best_val_loss:.6f}")
        return self.best_val_loss


def main():
    args = get_args()
    trainer = Trainer(args)
    trainer.train()


if __name__ == '__main__':
    main()
