import torch
import numpy as np
import matplotlib.pyplot as plt
from model import TTSModel
from config import Config


def test_model():
    print("Тестирование TTS модели...")

    config = Config()
    config.vocab_size = 50
    config.embed_dim = 128
    config.encoder_hidden_dim = 256
    config.decoder_hidden_dim = 512
    config.n_mels = 40
    config.reduction_factor = 3

    model = TTSModel(config)

    batch_size = 2
    text_len = 20
    test_text = torch.randint(1, config.vocab_size, (batch_size, text_len))

    print(f"Размер тестового текста: {test_text.shape}")

    print("\nТестирование forward pass...")
    try:
        mel_len = 100
        test_mel = torch.randn(batch_size, mel_len, config.n_mels)

        mel_pred, attention, stop_tokens = model(test_text, test_mel, teacher_forcing_ratio=0.5)

        print(f"Входной текст: {test_text.shape}")
        print(f"Входная мель-спектрограмма: {test_mel.shape}")
        print(f"Выходная мель-спектрограмма: {mel_pred.shape}")
        print(f"Матрица внимания: {attention.shape}")
        print(f"Stop tokens: {stop_tokens.shape}")

        print("\n✓ Forward pass прошел успешно!")

    except Exception as e:
        print(f"✗ Ошибка в forward pass: {e}")
        import traceback
        traceback.print_exc()
        return

    print("\nТестирование инференса...")
    try:
        model.eval()
        with torch.no_grad():
            mel_synth = model.infer(test_text, max_len=50)
            print(f"Синтезированная мель-спектрограмма: {mel_synth.shape}")
            print("✓ Инференс прошел успешно!")
    except Exception as e:
        print(f"✗ Ошибка при инференсе: {e}")

    print("\nИнформация о модели:")
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Всего параметров: {total_params:,}")
    print(f"Обучаемых параметров: {trainable_params:,}")

    print("\nАрхитектура модели:")
    for name, module in model.named_children():
        num_params = sum(p.numel() for p in module.parameters())
        print(f"  {name}: {num_params:,} параметров")


if __name__ == "__main__":
    test_model()