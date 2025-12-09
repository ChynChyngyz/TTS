import json
import argparse
from config import Config


def update_model_config(vocab_path, output_config_path):
    """Обновление конфигурации модели на основе словаря"""

    with open(vocab_path, 'r', encoding='utf-8') as f:
        vocab_data = json.load(f)

    vocab_size = vocab_data['vocab_size']

    config = Config()

    config.vocab_size = vocab_size

    config_dict = {
        "vocab_size": config.vocab_size,
        "embed_dim": config.embed_dim,
        "encoder_hidden_dim": config.encoder_hidden_dim,
        "decoder_hidden_dim": config.decoder_hidden_dim,
        "n_mels": config.n_mels,
        "reduction_factor": config.reduction_factor,
        "dropout": config.dropout,
        "batch_size": config.batch_size,
        "learning_rate": config.learning_rate,
        "max_epochs": config.max_epochs,
        "grad_clip": config.grad_clip
    }

    with open(output_config_path, 'w', encoding='utf-8') as f:
        json.dump(config_dict, f, indent=2)

    print(f"Конфигурация обновлена:")
    print(f"Размер словаря: {vocab_size}")
    print(f"Конфиг сохранен: {output_config_path}")

    return config_dict


def main():
    parser = argparse.ArgumentParser(description='Обновление конфигурации модели')
    parser.add_argument('--vocab', type=str, required=True,
                        help='Путь к vocab.json')
    parser.add_argument('--output', type=str, default='updated_config.json',
                        help='Путь для сохранения обновленного конфига')

    args = parser.parse_args()

    update_model_config(args.vocab, args.output)


if __name__ == "__main__":
    main()