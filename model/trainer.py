import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from typing import Tuple
import numpy as np

from model import TTSModel
from config import Config


class TTSTrainer:
    """Класс для обучения TTS модели"""
    def __init__(self, model: TTSModel, config: Config, device: str = "cuda"):
        self.model = model.to(device)
        self.config = config
        self.device = device

        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config.learning_rate,
            betas=(0.9, 0.999),
            eps=1e-8
        )

        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            # verbose=True
        )

        self.mse_loss = nn.MSELoss()
        self.bce_loss = nn.BCELoss()

        os.makedirs(config.checkpoint_dir, exist_ok=True)
        os.makedirs(config.log_dir, exist_ok=True)

        self.train_losses = []
        self.val_losses = []
        self.learning_rates = []

    def compute_loss(self, mel_pred: torch.Tensor, mel_target: torch.Tensor,
                     stop_tokens: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        """Вычисление потерь"""
        target_len = min(mel_pred.size(1), mel_target.size(1))
        mel_pred = mel_pred[:, :target_len, :]
        mel_target = mel_target[:, :target_len, :]

        mel_loss = self.mse_loss(mel_pred, mel_target)

        stop_target = torch.zeros_like(stop_tokens[:, :target_len])
        stop_target[:, -1] = 1.0
        stop_loss = self.bce_loss(stop_tokens[:, :target_len], stop_target)

        loss = mel_loss + stop_loss

        loss_details = {
            'total': loss.item(),
            'mel': mel_loss.item(),
            'stop': stop_loss.item()
        }

        return loss, loss_details

    def train_epoch(self, train_loader: DataLoader, epoch: int,
                    teacher_forcing_ratio: float = 0.5) -> float:
        """Обучение на одной эпохе"""
        self.model.train()
        total_loss = 0
        total_mel_loss = 0
        total_stop_loss = 0

        for batch_idx, (text, mel) in enumerate(train_loader):
            text = text.to(self.device)
            mel = mel.to(self.device)

            self.optimizer.zero_grad()

            mel_pred, _, stop_tokens = self.model(
                text,
                mel,
                teacher_forcing_ratio=teacher_forcing_ratio
            )

            loss, loss_details = self.compute_loss(mel_pred, mel, stop_tokens)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config.grad_clip
            )

            self.optimizer.step()

            total_loss += loss_details['total']
            total_mel_loss += loss_details['mel']
            total_stop_loss += loss_details['stop']

            if batch_idx % 10 == 0:
                print(f"Epoch {epoch}, Batch {batch_idx}, "
                      f"Loss: {loss_details['total']:.4f}, "
                      f"Mel Loss: {loss_details['mel']:.4f}, "
                      f"Stop Loss: {loss_details['stop']:.4f}")

        avg_loss = total_loss / len(train_loader)
        avg_mel_loss = total_mel_loss / len(train_loader)
        avg_stop_loss = total_stop_loss / len(train_loader)

        self.train_losses.append({
            'total': avg_loss,
            'mel': avg_mel_loss,
            'stop': avg_stop_loss
        })

        return avg_loss

    def validate(self, val_loader: DataLoader) -> float:
        """Валидация модели"""
        self.model.eval()
        total_loss = 0

        with torch.no_grad():
            for text, mel in val_loader:
                text = text.to(self.device)
                mel = mel.to(self.device)

                mel_pred, _, stop_tokens = self.model(text, mel, teacher_forcing_ratio=0.0)

                loss, _ = self.compute_loss(mel_pred, mel, stop_tokens)
                total_loss += loss.item()

        avg_loss = total_loss / len(val_loader)
        self.val_losses.append(avg_loss)

        return avg_loss

    def train(self, train_loader: DataLoader, val_loader: DataLoader):
        """Полный цикл обучения"""
        print("Начало обучения TTS модели...")
        print(f"Используется устройство: {self.device}")
        print(f"Размер батча: {self.config.batch_size}")
        print(f"Количество эпох: {self.config.max_epochs}")

        best_val_loss = float('inf')

        for epoch in range(self.config.max_epochs):
            teacher_forcing_ratio = max(0.5, 0.9 - epoch * 0.02)

            train_loss = self.train_epoch(train_loader, epoch, teacher_forcing_ratio)

            val_loss = self.validate(val_loader)

            self.scheduler.step(val_loss)
            self.learning_rates.append(self.optimizer.param_groups[0]['lr'])

            print(f"Epoch {epoch}: Train Loss: {train_loss:.4f}, "
                  f"Val Loss: {val_loss:.4f}, "
                  f"LR: {self.learning_rates[-1]:.6f}, "
                  f"Teacher Forcing: {teacher_forcing_ratio:.2f}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self.save_checkpoint(epoch, train_loss, val_loss, is_best=True)

            if epoch % 10 == 0:
                self.save_checkpoint(epoch, train_loss, val_loss, is_best=False)

            if epoch % 5 == 0:
                self.save_loss_plot()

    def save_checkpoint(self, epoch: int, train_loss: float, val_loss: float,
                        is_best: bool = False):
        """Сохранение чекпоинта"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'learning_rates': self.learning_rates,
            'config': self.config
        }

        if is_best:
            path = os.path.join(self.config.checkpoint_dir, "best_model.pt")
            print(f"Сохранена лучшая модель: {path}")
        else:
            path = os.path.join(self.config.checkpoint_dir, f"checkpoint_epoch_{epoch}.pt")

        torch.save(checkpoint, path)

    def load_checkpoint(self, path: str):
        """Загрузка чекпоинта"""
        checkpoint = torch.load(path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        self.train_losses = checkpoint['train_losses']
        self.val_losses = checkpoint['val_losses']
        self.learning_rates = checkpoint['learning_rates']

        print(f"Загружен чекпоинт эпохи {checkpoint['epoch']}")

    def save_loss_plot(self):
        """Сохранение графика потерь"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        train_total = [loss['total'] for loss in self.train_losses]
        axes[0, 0].plot(train_total, label='Train Loss')
        axes[0, 0].plot(self.val_losses, label='Val Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Total Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)

        train_mel = [loss['mel'] for loss in self.train_losses]
        axes[0, 1].plot(train_mel, label='Train Mel Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].set_title('Mel Loss')
        axes[0, 1].grid(True)

        train_stop = [loss['stop'] for loss in self.train_losses]
        axes[1, 0].plot(train_stop, label='Train Stop Loss')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Loss')
        axes[1, 0].set_title('Stop Token Loss')
        axes[1, 0].grid(True)

        if self.learning_rates:
            axes[1, 1].plot(self.learning_rates)
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Learning Rate')
            axes[1, 1].set_title('Learning Rate Schedule')
            axes[1, 1].grid(True)

        plt.tight_layout()
        plt.savefig(os.path.join(self.config.log_dir, 'training_plots.png'))
        plt.close()