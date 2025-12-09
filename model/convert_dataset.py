#!/usr/bin/env python3
import os
import json
import numpy as np
import librosa
import librosa.display
from tqdm import tqdm
import argparse
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')


def load_vits_config(config_path: str):
    """Загрузка конфигурации VITS"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)
    return config


def create_vocab(texts):
    """Создание словаря из всех текстов"""
    chars = set()
    for text in texts:
        chars.update(text)

    char_to_idx = {char: i + 1 for i, char in enumerate(sorted(chars))}
    char_to_idx['<pad>'] = 0
    char_to_idx['<unk>'] = len(char_to_idx)

    idx_to_char = {i: c for c, i in char_to_idx.items()}

    return char_to_idx, idx_to_char


def text_to_indices(text, char_to_idx):
    """Преобразование текста в индексы"""
    return [char_to_idx.get(char, char_to_idx['<unk>']) for char in text]


def extract_melspectrogram(audio_path, config):
    """Извлечение мель-спектрограммы из аудио файла"""
    try:
        y, sr = librosa.load(audio_path, sr=config['sample_rate'])

        mel = librosa.feature.melspectrogram(
            y=y,
            sr=sr,
            n_mels=config['num_mels'],
            n_fft=config['num_freq'],
            hop_length=config['hop_size'],
            win_length=config['win_length'],
            fmin=config['mel_fmin'],
            fmax=config['mel_fmax']
        )

        mel = librosa.power_to_db(mel, ref=np.max)

        mel = mel.T

        if config.get('normalize_mel', True):
            mel = (mel - mel.mean()) / (mel.std() + 1e-8)

        return mel.astype(np.float32)

    except Exception as e:
        print(f"Ошибка при обработке {audio_path}: {e}")
        return None


def convert_dataset(input_dir, output_dir, vits_config_path):
    """Конвертация датасета в формат для нашей модели"""
    config = load_vits_config(vits_config_path)

    train_dir = os.path.join(output_dir, "train")
    val_dir = os.path.join(output_dir, "val")
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)

    txt_files = sorted([f for f in os.listdir(input_dir) if f.endswith('.txt')])

    print(f"Найдено {len(txt_files)} текстовых файлов")

    print("Чтение текстов для создания словаря...")
    all_texts = []
    file_pairs = []

    for txt_file in tqdm(txt_files):
        txt_path = os.path.join(input_dir, txt_file)

        base_name = os.path.splitext(txt_file)[0]
        wav_file = f"{base_name}.wav"
        wav_path = os.path.join(input_dir, wav_file)

        if not os.path.exists(wav_path):
            print(f"Предупреждение: {wav_file} не найден для {txt_file}")
            continue

        try:
            with open(txt_path, 'r', encoding='utf-8') as f:
                text = f.read().strip()

            if text:
                all_texts.append(text)
                file_pairs.append((txt_path, wav_path, text))
        except Exception as e:
            print(f"Ошибка при чтении {txt_path}: {e}")

    print(f"Успешно прочитано {len(file_pairs)} пар файлов")

    print("Создание словаря...")
    char_to_idx, idx_to_char = create_vocab(all_texts)

    vocab_path = os.path.join(output_dir, "vocab.json")
    with open(vocab_path, 'w', encoding='utf-8') as f:
        json.dump({
            'char_to_idx': char_to_idx,
            'idx_to_char': idx_to_char,
            'vocab_size': len(char_to_idx)
        }, f, ensure_ascii=False, indent=2)

    print(f"Словарь создан, размер: {len(char_to_idx)}")
    print(f"Словарь сохранен: {vocab_path}")

    np.random.seed(42)
    indices = np.arange(len(file_pairs))
    np.random.shuffle(indices)

    split_idx = int(0.8 * len(file_pairs))
    train_indices = indices[:split_idx]
    val_indices = indices[split_idx:]

    print(f"Разделение: {len(train_indices)} тренировочных, {len(val_indices)} валидационных")

    print("\nОбработка тренировочных данных...")
    train_metadata = []

    for i, idx in enumerate(tqdm(train_indices)):
        txt_path, wav_path, text = file_pairs[idx]

        text_indices = text_to_indices(text, char_to_idx)

        mel = extract_melspectrogram(wav_path, config)
        if mel is None:
            continue

        text_filename = f"train_{i:04d}_text.npy"
        mel_filename = f"train_{i:04d}_mel.npy"

        text_save_path = os.path.join(train_dir, text_filename)
        mel_save_path = os.path.join(train_dir, mel_filename)

        np.save(text_save_path, np.array(text_indices, dtype=np.int64))
        np.save(mel_save_path, mel)

        train_metadata.append({
            "text_path": text_filename,
            "mel_path": mel_filename,
            "text": text,
            "text_length": len(text_indices),
            "mel_length": mel.shape[0]
        })

    print("\nОбработка валидационных данных...")
    val_metadata = []

    for i, idx in enumerate(tqdm(val_indices)):
        txt_path, wav_path, text = file_pairs[idx]

        text_indices = text_to_indices(text, char_to_idx)

        mel = extract_melspectrogram(wav_path, config)
        if mel is None:
            continue

        text_filename = f"val_{i:04d}_text.npy"
        mel_filename = f"val_{i:04d}_mel.npy"

        text_save_path = os.path.join(val_dir, text_filename)
        mel_save_path = os.path.join(val_dir, mel_filename)

        np.save(text_save_path, np.array(text_indices, dtype=np.int64))
        np.save(mel_save_path, mel)

        val_metadata.append({
            "text_path": text_filename,
            "mel_path": mel_filename,
            "text": text,
            "text_length": len(text_indices),
            "mel_length": mel.shape[0]
        })

    train_metadata_path = os.path.join(train_dir, "metadata.json")
    val_metadata_path = os.path.join(val_dir, "metadata.json")

    with open(train_metadata_path, 'w', encoding='utf-8') as f:
        json.dump(train_metadata, f, ensure_ascii=False, indent=2)

    with open(val_metadata_path, 'w', encoding='utf-8') as f:
        json.dump(val_metadata, f, ensure_ascii=False, indent=2)

    model_config = {
        "vocab_size": len(char_to_idx),
        "n_mels": config['num_mels'],
        "sample_rate": config['sample_rate'],
        "hop_length": config['hop_size'],
        "win_length": config['win_length'],
        "n_fft": config['num_freq'],
        "mel_fmin": config['mel_fmin'],
        "mel_fmax": config['mel_fmax'],
        "train_samples": len(train_metadata),
        "val_samples": len(val_metadata)
    }

    config_path = os.path.join(output_dir, "model_config.json")
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(model_config, f, indent=2)

    print("\n" + "=" * 50)
    print("Конвертация завершена!")
    print("=" * 50)
    print(f"Входной датасет: {input_dir}")
    print(f"Выходной датасет: {output_dir}")
    print(f"Тренировочные данные: {len(train_metadata)} файлов")
    print(f"Валидационные данные: {len(val_metadata)} файлов")
    print(f"Размер словаря: {len(char_to_idx)}")
    return output_dir

def main():
    parser = argparse.ArgumentParser(description='Конвертация датасета TTS')
    parser.add_argument('--input_dir', type=str, required=True,
                        help='Директория с исходными файлами (.txt и .wav)')
    parser.add_argument('--output_dir', type=str, default='converted_dataset',
                        help='Директория для конвертированных данных')
    parser.add_argument('--config', type=str, default='vits_config.json',
                        help='Путь к конфигурационному файлу VITS')

    args = parser.parse_args()

    if not os.path.exists(args.input_dir):
        print(f"Ошибка: директория {args.input_dir} не существует")
        return

    if not os.path.exists(args.config):
        print(f"Ошибка: конфигурационный файл {args.config} не найден")
        return

    print(f"Конвертация датасета...")
    print(f"Входная директория: {args.input_dir}")
    print(f"Выходная директория: {args.output_dir}")
    print(f"Конфиг: {args.config}")

    convert_dataset(args.input_dir, args.output_dir, args.config)


if __name__ == "__main__":
    main()