from dataclasses import dataclass
from typing import Optional


@dataclass
class Config:
    """Конфигурация модели TTS"""
    vocab_size: int = 100
    embed_dim: int = 256
    encoder_hidden_dim: int = 256
    decoder_hidden_dim: int = 512
    n_mels: int = 80
    reduction_factor: int = 5
    dropout: float = 0.1

    batch_size: int = 32
    learning_rate: float = 1e-3
    max_epochs: int = 100
    grad_clip: float = 1.0
    validation_split: float = 0.1

    max_text_len: int = 200
    max_mel_len: int = 1000

    checkpoint_dir: str = "checkpoints"
    log_dir: str = "logs"

    @classmethod
    def from_args(cls, args):
        config = cls()

        if hasattr(args, 'batch_size') and args.batch_size:
            config.batch_size = args.batch_size
        if hasattr(args, 'learning_rate') and args.learning_rate:
            config.learning_rate = args.learning_rate
        if hasattr(args, 'epochs') and args.epochs:
            config.max_epochs = args.epochs

        return config