import json
import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, List, Optional
from config import Config


class TTSDataset(Dataset):
    """Датасет для TTS из реальных данных"""

    def __init__(self, data_dir: str, config: Config):
        self.data_dir = data_dir
        self.config = config

        metadata_path = os.path.join(data_dir, 'metadata.json')
        if os.path.exists(metadata_path):
            try:
                with open(metadata_path, 'r', encoding='utf-8') as f:
                    self.metadata = json.load(f)
            except UnicodeDecodeError:
                try:
                    with open(metadata_path, 'r', encoding='utf-8-sig') as f:
                        self.metadata = json.load(f)
                except:
                    with open(metadata_path, 'r', encoding='cp1251') as f:
                        self.metadata = json.load(f)
            print(f"Loaded metadata with {len(self.metadata)} entries from {metadata_path}")
        else:
            print(f"Warning: metadata.json not found in {data_dir}. Scanning for .npy files...")
            self.metadata = []
            npy_files = [f for f in os.listdir(data_dir) if f.endswith('.npy')]

            text_files = [f for f in npy_files if '_text' in f]

            for text_file in text_files:
                base_name = text_file.replace('_text.npy', '')
                mel_file = f"{base_name}_mel.npy"

                if mel_file in npy_files:
                    self.metadata.append({
                        'text_path': text_file,
                        'mel_path': mel_file
                    })

            print(f"Found {len(self.metadata)} text-mel pairs")

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        item = self.metadata[idx]

        try:
            text_path = os.path.join(self.data_dir, item['text_path'])
            mel_path = os.path.join(self.data_dir, item['mel_path'])

            text = np.load(text_path)
            mel = np.load(mel_path)

            text = torch.from_numpy(text).long()
            mel = torch.from_numpy(mel).float()

            if self.config.max_text_len > 0:
                text = text[:self.config.max_text_len]
            if self.config.max_mel_len > 0:
                mel = mel[:self.config.max_mel_len, :]

            return text, mel

        except Exception as e:
            print(f"Error loading item {idx}: {e}")
            return torch.zeros(1, dtype=torch.long), torch.zeros(1, self.config.n_mels, dtype=torch.float32)

    @staticmethod
    def collate_fn(batch):
        """Функция для объединения данных в батч"""
        texts, mels = zip(*batch)

        valid_indices = [i for i, (t, m) in enumerate(zip(texts, mels))
                         if t.numel() > 0 and m.numel() > 0 and t.size(0) > 0 and m.size(0) > 0]

        if not valid_indices:
            return torch.zeros(0, 1, dtype=torch.long), torch.zeros(0, 1, 80, dtype=torch.float32)

        texts = [texts[i] for i in valid_indices]
        mels = [mels[i] for i in valid_indices]

        max_text_len = max(len(t) for t in texts)
        text_batch = torch.zeros(len(texts), max_text_len, dtype=torch.long)
        for i, text in enumerate(texts):
            text_len = len(text)
            text_batch[i, :text_len] = text

        max_mel_len = max(m.shape[0] for m in mels)
        n_mels = mels[0].shape[1] if mels[0].shape[0] > 0 else 80
        mel_batch = torch.zeros(len(mels), max_mel_len, n_mels)
        for i, mel in enumerate(mels):
            mel_len = mel.shape[0]
            if mel_len > 0:
                mel_batch[i, :mel_len, :] = mel

        return text_batch, mel_batch


class TTSSyntheticDataset(Dataset):
    """Синтетический датасет для демонстрации работы TTS"""

    def __init__(self, config: Config, num_samples: int = 100):
        self.config = config
        self.num_samples = num_samples
        self.vocab_size = config.vocab_size

        self.texts = []
        self.mels = []

        for i in range(num_samples):
            text_len = np.random.randint(5, config.max_text_len) if config.max_text_len > 0 else 20
            text = torch.randint(1, self.vocab_size, (text_len,))
            self.texts.append(text)

            mel_len = np.random.randint(50, config.max_mel_len) if config.max_mel_len > 0 else 100
            mel = torch.randn(mel_len, config.n_mels)
            self.mels.append(mel)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return self.texts[idx], self.mels[idx]

    @staticmethod
    def collate_fn(batch):
        """Функция для объединения данных в батч"""
        return TTSDataset.collate_fn(batch)


def create_dataloaders(data_dir: str, config: Config, use_synthetic: bool = False):
    """Создание загрузчиков данных"""
    if use_synthetic or not os.path.exists(data_dir):
        print("Используем синтетические данные")
        dataset = TTSSyntheticDataset(config, num_samples=100)
    else:
        print(f"Загрузка данных из {data_dir}")
        dataset = TTSDataset(data_dir, config)

    if len(dataset) == 0:
        print(f"Внимание: датасет пуст! Используем синтетические данные.")
        dataset = TTSSyntheticDataset(config, num_samples=100)

    dataset_size = len(dataset)
    val_size = min(int(config.validation_split * dataset_size), dataset_size - 1)
    train_size = dataset_size - val_size

    if train_size <= 0 or val_size <= 0:
        print(f"Внимание: недостаточно данных. Используем весь датасет для обучения.")
        train_dataset = dataset
        val_dataset = dataset
    else:
        train_dataset, val_dataset = torch.utils.data.random_split(
            dataset, [train_size, val_size]
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=TTSDataset.collate_fn,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=TTSDataset.collate_fn,
        num_workers=0
    )

    return train_loader, val_loader