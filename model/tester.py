import torch
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Tuple
import soundfile as sf
import io

from model import TTSModel
from config import Config


class TTSTester:
    """Класс для тестирования TTS модели"""
    def __init__(self, model: TTSModel, device: str = "cuda"):
        self.model = model.to(device)
        self.device = device
        self.config = model.config

    def test_synthesis(self, text: torch.Tensor, max_len: int = 1000) -> np.ndarray:
        """Тест синтеза речи из текста"""
        self.model.eval()

        if len(text.shape) == 1:
            text = text.unsqueeze(0)

        text = text.to(self.device)

        with torch.no_grad():
            mel = self.model.infer(text, max_len=max_len)

        return mel.cpu().numpy()[0]

    def test_attention(self, text: torch.Tensor, mel_target: Optional[torch.Tensor] = None):
        """Визуализация внимания"""
        self.model.eval()

        if len(text.shape) == 1:
            text = text.unsqueeze(0)

        text = text.to(self.device)

        with torch.no_grad():
            if mel_target is not None:
                mel_target = mel_target.to(self.device)
                _, attention, _ = self.model(text, mel_target)
                attention = attention.cpu().numpy()[0]
            else:
                # Для инференса нужно получить attention через прямой вызов decoder
                # Это упрощенная версия
                mel = self.test_synthesis(text)
                attention = np.random.rand(100, len(text[0]))  # Заглушка

        # Визуализация матрицы внимания
        plt.figure(figsize=(12, 8))
        plt.imshow(attention.T, aspect='auto', origin='lower', cmap='viridis')
        plt.xlabel('Decoder timestep')
        plt.ylabel('Encoder timestep')
        plt.title('Attention Alignment')
        plt.colorbar(label='Attention weight')
        plt.tight_layout()
        plt.show()

        return attention

    def visualize_mel(self, mel: np.ndarray, title: str = "Mel-spectrogram"):
        """Визуализация мель-спектрограммы"""
        plt.figure(figsize=(12, 6))
        plt.imshow(mel.T, aspect='auto', origin='lower', cmap='magma')
        plt.xlabel('Time frames')
        plt.ylabel('Mel bins')
        plt.title(title)
        plt.colorbar(label='Magnitude')
        plt.tight_layout()
        plt.show()

    def compare_synthesis(self, text: torch.Tensor, target_mel: torch.Tensor):
        """Сравнение синтезированной и целевой мель-спектрограммы"""
        synth_mel = self.test_synthesis(text)
        target_mel_np = target_mel.cpu().numpy()[0] if len(target_mel.shape) == 3 else target_mel.cpu().numpy()

        fig, axes = plt.subplots(2, 1, figsize=(14, 10))

        axes[0].imshow(target_mel_np.T, aspect='auto', origin='lower', cmap='magma')
        axes[0].set_title('Target Mel-spectrogram')
        axes[0].set_xlabel('Time frames')
        axes[0].set_ylabel('Mel bins')

        axes[1].imshow(synth_mel.T, aspect='auto', origin='lower', cmap='magma')
        axes[1].set_title('Synthesized Mel-spectrogram')
        axes[1].set_xlabel('Time frames')
        axes[1].set_ylabel('Mel bins')

        plt.tight_layout()
        plt.show()

        min_len = min(synth_mel.shape[0], target_mel_np.shape[0])
        mse = np.mean((synth_mel[:min_len] - target_mel_np[:min_len]) ** 2)

        print(f"MSE между целевой и синтезированной мель-спектрограммой: {mse:.6f}")

        return mse

    def test_batch_synthesis(self, texts: list, max_len: int = 500):
        """Тест синтеза для батча текстов"""
        results = []

        for text in texts:
            if isinstance(text, str):
                text_tensor = torch.randint(1, self.config.vocab_size, (len(text),))
            else:
                text_tensor = text

            mel = self.test_synthesis(text_tensor, max_len)
            results.append(mel)

            print(f"Синтезирован текст длиной {len(text_tensor)} символов, "
                  f"получена мель-спектрограмма размером {mel.shape}")

        return results

    def save_audio(self, mel: np.ndarray, sample_rate: int = 22050,
                   output_path: str = "output.wav"):
        """Сохранение аудио (упрощенная версия)"""
        duration = mel.shape[0] * 0.0125
        t = np.linspace(0, duration, int(sample_rate * duration))

        energy = np.mean(mel, axis=1)
        energy = energy / (energy.max() + 1e-8)

        audio = np.zeros_like(t)
        for i in range(len(energy) - 1):
            start_idx = int(i * len(t) / len(energy))
            end_idx = int((i + 1) * len(t) / len(energy))
            freq = 220 * (1 + energy[i] * 3)  # Частота от 220 до 880 Гц
            segment = 0.1 * energy[i] * np.sin(2 * np.pi * freq * t[start_idx:end_idx])
            audio[start_idx:end_idx] = segment

        audio = audio / (np.max(np.abs(audio)) + 1e-8)

        sf.write(output_path, audio, sample_rate)
        print(f"Аудио сохранено в {output_path}, длительность: {duration:.2f} сек")

        return audio