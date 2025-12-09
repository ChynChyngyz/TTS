#!/usr/bin/env python3
import argparse
import torch
import os
import sys
import json

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import Config
from model import TTSModel
from dataset import TTSDataset
from trainer import TTSTrainer
from torch.utils.data import DataLoader


def parse_args():
    """Парсинг аргументов командной строки"""
    parser = argparse.ArgumentParser(description='Обучение TTS модели на полном датасете')
    parser.add_argument('--train_dir', type=str, required=True,
                        help='Директория с тренировочными данными')
    parser.add_argument('--val_dir', type=str, required=True,
                        help='Директория с валидационными данными')
    parser.add_argument('--vocab_path', type=str, required=True,
                        help='Путь к словарю (vocab.json)')
    parser.add_argument('--save_path', type=str, default='trained_model.pt',
                        help='Путь для сохранения обученной модели')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Количество эпох обучения')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='Размер батча')
    parser.add_argument('--learning_rate', type=float, default=1e-3,
                        help='Learning rate')
    parser.add_argument('--device', type=str, default='cuda',
                        choices=['cuda', 'cpu', 'mps'],
                        help='Устройство для обучения')

    return parser.parse_args()


def create_dataloader(data_dir, config, shuffle=True):
    """Создание DataLoader для директории с данными"""
    dataset = TTSDataset(data_dir, config)

    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=shuffle,
        collate_fn=TTSDataset.collate_fn,
        num_workers=2,
        pin_memory=True if torch.cuda.is_available() else False
    )

    return loader, dataset


def main():
    """Основная функция обучения"""
    args = parse_args()

    for dir_path in [args.train_dir, args.val_dir]:
        if not os.path.exists(dir_path):
            print(f"Ошибка: директория {dir_path} не существует")
            return

    if not os.path.exists(args.vocab_path):
        print(f"Ошибка: файл словаря {args.vocab_path} не найден")
        return

    with open(args.vocab_path, 'r', encoding='utf-8') as f:
        vocab_data = json.load(f)

    vocab_size = vocab_data['vocab_size']
    print(f"Загружен словарь, размер: {vocab_size}")

    device = args.device
    if device == 'cuda' and not torch.cuda.is_available():
        print("CUDA не доступна, используется CPU")
        device = 'cpu'

    print(f"Используется устройство: {device}")

    config = Config()
    config.batch_size = args.batch_size
    config.learning_rate = args.learning_rate
    config.max_epochs = args.epochs
    config.vocab_size = vocab_size

    config.embed_dim = 256
    config.encoder_hidden_dim = 256
    config.decoder_hidden_dim = 512
    config.n_mels = 80  # Из конфига VITS

    os.makedirs(config.checkpoint_dir, exist_ok=True)
    os.makedirs(config.log_dir, exist_ok=True)

    print("Создание модели...")
    model = TTSModel(config)
    print(f"Модель создана, количество параметров: {sum(p.numel() for p in model.parameters()):,}")

    print("Создание загрузчиков данных...")
    train_loader, train_dataset = create_dataloader(args.train_dir, config, shuffle=True)
    val_loader, val_dataset = create_dataloader(args.val_dir, config, shuffle=False)

    print(f"Тренировочный датасет: {len(train_dataset)} примеров")
    print(f"Валидационный датасет: {len(val_dataset)} примеров")

    print("\nПроверка данных...")
    for text, mel in train_loader:
        print(f"Размер батча текста: {text.shape}")
        print(f"Размер батча мель-спектрограммы: {mel.shape}")
        print(f"Диапазон текстовых индексов: {text.min().item()} - {text.max().item()}")
        break

    trainer = TTSTrainer(model, config, device=device)

    print("\n" + "=" * 50)
    print("Начало обучения...")
    print("=" * 50)

    try:
        trainer.train(train_loader, val_loader)

        print(f"Сохранение модели в {args.save_path}")
        model.save(args.save_path)

        checkpoint = {
            'model_state_dict': model.state_dict(),
            'config': config,
            'vocab': vocab_data
        }
        torch.save(checkpoint, args.save_path)

        print("\n" + "=" * 50)
        print("Обучение завершено успешно!")
        print("=" * 50)
        print(f"Модель сохранена: {args.save_path}")
        print(f"Словарь сохранен в модели")

    except Exception as e:
        print(f"Ошибка при обучении: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()