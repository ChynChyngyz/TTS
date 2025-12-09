#!/usr/bin/env python3
# inference.py
import argparse
import torch
import numpy as np
import json
import soundfile as sf
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from model import TTSModel
from tester import TTSTester


def load_model_and_vocab(model_path, device='cpu'):
    """Загрузка модели и словаря"""
    checkpoint = torch.load(model_path, map_location=device)

    config = checkpoint['config']
    vocab_data = checkpoint.get('vocab', None)

    if vocab_data is None:
        print("Внимание: словарь не найден в модели")
        vocab_data = {'char_to_idx': {}, 'idx_to_char': {}}

    model = TTSModel(config)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    return model, config, vocab_data


def text_to_indices(text, char_to_idx):
    """Преобразование текста в индексы"""
    if not char_to_idx:
        unique_chars = sorted(set(text))
        char_to_idx = {char: i + 1 for i, char in enumerate(unique_chars)}
        char_to_idx['<unk>'] = 0

    indices = []
    for char in text:
        if char in char_to_idx:
            indices.append(char_to_idx[char])
        else:
            indices.append(char_to_idx.get('<unk>', 0))

    return indices


def synthesize_text(model, text, vocab_data, device='cpu', max_len=1000):
    """Синтез речи из текста"""
    char_to_idx = vocab_data.get('char_to_idx', {})
    text_indices = text_to_indices(text, char_to_idx)

    text_tensor = torch.tensor(text_indices, dtype=torch.long).unsqueeze(0).to(device)

    tester = TTSTester(model, device=device)
    mel = tester.test_synthesis(text_tensor, max_len=max_len)

    return mel, text_indices


def mel_to_audio_griffinlim(mel, sample_rate=22050, n_fft=1024, hop_length=256, n_iter=32):
    """Преобразование мель-спектрограммы в аудио через Griffin-Lim"""
    try:
        import librosa

        mel_power = librosa.db_to_power(mel.T)

        audio = librosa.feature.inverse.mel_to_audio(
            mel_power,
            sr=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=n_fft,
            n_iter=n_iter
        )
        audio = audio / np.max(np.abs(audio))

        return audio

    except Exception as e:
        print(f"Ошибка при преобразовании в аудио: {e}")
        # Возвращаем простой сигнал в случае ошибки
        duration = mel.shape[0] * hop_length / sample_rate
        t = np.linspace(0, duration, int(sample_rate * duration))
        audio = 0.1 * np.sin(2 * np.pi * 440 * t)
        return audio


def main():
    parser = argparse.ArgumentParser(description='Синтез речи с помощью обученной TTS модели')
    parser.add_argument('--model', type=str, required=True,
                        help='Путь к обученной модели')
    parser.add_argument('--text', type=str, required=True,
                        help='Текст для синтеза')
    parser.add_argument('--output', type=str, default='output.wav',
                        help='Путь для сохранения аудио файла')
    parser.add_argument('--device', type=str, default='cpu',
                        choices=['cuda', 'cpu', 'mps'],
                        help='Устройство для синтеза')

    args = parser.parse_args()

    if not os.path.exists(args.model):
        print(f"Ошибка: файл модели {args.model} не найден")
        return

    device = args.device
    if device == 'cuda' and not torch.cuda.is_available():
        print("CUDA не доступна, используется CPU")
        device = 'cpu'

    print(f"Используется устройство: {device}")

    print(f"Загрузка модели из {args.model}...")
    model, config, vocab_data = load_model_and_vocab(args.model, device)

    print(f"Модель загружена")
    print(f"Размер словаря: {len(vocab_data.get('char_to_idx', {}))}")
    print(f"Текст для синтеза: {args.text}")

    # Синтез
    print("\nСинтез речи...")
    mel, text_indices = synthesize_text(model, args.text, vocab_data, device)

    print(f"Сгенерирована мель-спектрограмма: {mel.shape}")
    print(f"Длительность: {mel.shape[0] * config.hop_length / config.sample_rate:.2f} сек")

    print("Преобразование в аудио...")
    audio = mel_to_audio_griffinlim(
        mel,
        sample_rate=config.sample_rate,
        n_fft=config.n_fft,
        hop_length=config.hop_length
    )

    sf.write(args.output, audio, config.sample_rate)
    print(f"Аудио сохранено: {args.output}")

    mel_output = args.output.replace('.wav', '_mel.npy')
    np.save(mel_output, mel)
    print(f"Мель-спектрограмма сохранена: {mel_output}")

    print("\nГотово!")


if __name__ == "__main__":
    main()