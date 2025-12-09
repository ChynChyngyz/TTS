# model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class TextEncoder(nn.Module):
    """Энкодер текста"""

    def __init__(self, vocab_size, embed_dim, encoder_hidden_dim, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.conv1d = nn.Sequential(
            nn.Conv1d(embed_dim, 512, kernel_size=5, padding=2),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(512, 512, kernel_size=5, padding=2),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(512, encoder_hidden_dim, kernel_size=5, padding=2),
            nn.BatchNorm1d(encoder_hidden_dim),
        )
        self.lstm = nn.LSTM(
            encoder_hidden_dim,
            encoder_hidden_dim // 2,
            bidirectional=True,
            batch_first=True
        )

    def forward(self, text: torch.Tensor) -> torch.Tensor:
        # text: [B, T]
        embedded = self.embedding(text).transpose(1, 2)  # [B, embed_dim, T]
        conv_out = self.conv1d(embedded).transpose(1, 2)  # [B, T, encoder_hidden_dim]
        outputs, _ = self.lstm(conv_out)  # [B, T, encoder_hidden_dim]
        return outputs


class Attention(nn.Module):
    """Механизм внимания с совместимыми размерностями"""

    def __init__(self, query_dim: int, key_dim: int, hidden_dim: int):
        super().__init__()
        self.query_layer = nn.Linear(query_dim, hidden_dim, bias=False)
        self.key_layer = nn.Linear(key_dim, hidden_dim, bias=False)
        self.value_layer = nn.Linear(key_dim, hidden_dim, bias=False)
        self.score_layer = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, query: torch.Tensor, keys: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[
        torch.Tensor, torch.Tensor]:
        # query: [B, query_dim] - выход декодера
        # keys: [B, T, key_dim] - выходы энкодера

        # Проекция в общее пространство
        query_proj = self.query_layer(query)  # [B, hidden_dim]
        keys_proj = self.key_layer(keys)  # [B, T, hidden_dim]
        values = self.value_layer(keys)  # [B, T, hidden_dim]

        # Вычисление скоров внимания (через additive attention)
        query_proj_expanded = query_proj.unsqueeze(1)  # [B, 1, hidden_dim]

        # Additive attention
        scores = torch.tanh(query_proj_expanded + keys_proj)  # [B, T, hidden_dim]
        scores = self.score_layer(scores).squeeze(-1)  # [B, T]

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        attention_weights = F.softmax(scores, dim=-1)  # [B, T]

        # Контекстный вектор
        context = torch.bmm(attention_weights.unsqueeze(1), values).squeeze(1)  # [B, hidden_dim]

        return context, attention_weights


class Decoder(nn.Module):
    """Декодер с вниманием"""

    def __init__(self, encoder_hidden_dim, decoder_hidden_dim, n_mels, reduction_factor, dropout):
        super().__init__()
        self.encoder_hidden_dim = encoder_hidden_dim
        self.decoder_hidden_dim = decoder_hidden_dim
        self.n_mels = n_mels
        self.reduction_factor = reduction_factor

        self.prenet = nn.Sequential(
            nn.Linear(n_mels, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.5)
        )

        # Исправленный attention с правильными размерностями
        self.attention = Attention(
            query_dim=decoder_hidden_dim,
            key_dim=encoder_hidden_dim,
            hidden_dim=256  # Промежуточная размерность
        )

        self.lstm1 = nn.LSTMCell(
            128 + 256,  # 128 (prenet) + 256 (context)
            decoder_hidden_dim
        )
        self.lstm2 = nn.LSTMCell(
            decoder_hidden_dim,
            decoder_hidden_dim
        )

        # Линейные слои для проекции
        self.mel_proj = nn.Linear(
            decoder_hidden_dim + 256,  # h2 + context
            n_mels * reduction_factor
        )

        self.stop_proj = nn.Linear(
            decoder_hidden_dim + 256,  # h2 + context
            1
        )

    def forward(self, encoder_outputs: torch.Tensor, mel_target: Optional[torch.Tensor] = None,
                teacher_forcing_ratio: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size = encoder_outputs.size(0)
        encoder_len = encoder_outputs.size(1)
        device = encoder_outputs.device

        # Маска для внимания (все позиции валидны)
        mask = torch.ones(batch_size, encoder_len).to(device)

        # Инициализация состояний LSTM
        h1 = torch.zeros(batch_size, self.decoder_hidden_dim).to(device)
        c1 = torch.zeros(batch_size, self.decoder_hidden_dim).to(device)
        h2 = torch.zeros(batch_size, self.decoder_hidden_dim).to(device)
        c2 = torch.zeros(batch_size, self.decoder_hidden_dim).to(device)

        # GO frame (нулевой кадр)
        prev_mel = torch.zeros(batch_size, self.n_mels).to(device)

        mels = []
        attentions = []
        stop_tokens = []

        # Определяем максимальную длину
        if mel_target is not None:
            max_len = mel_target.size(1)
        else:
            max_len = 500  # Максимальная длина при инференсе

        for i in range(max_len):
            # Teacher forcing
            use_teacher_forcing = mel_target is not None and torch.rand(1).item() < teacher_forcing_ratio
            if use_teacher_forcing and i > 0:
                prev_mel = mel_target[:, i - 1, :]

            # Prenet
            prenet_out = self.prenet(prev_mel)  # [B, 128]

            # Attention
            context, attention_weights = self.attention(h2, encoder_outputs, mask)

            # LSTM1
            lstm1_input = torch.cat([prenet_out, context], dim=-1)
            h1, c1 = self.lstm1(lstm1_input, (h1, c1))

            # LSTM2
            h2, c2 = self.lstm2(h1, (h2, c2))

            # Проекции
            decoder_output = torch.cat([h2, context], dim=-1)

            # Мель-спектрограмма
            mel_pred = self.mel_proj(decoder_output)
            mel_pred = mel_pred.view(batch_size, self.reduction_factor, self.n_mels)
            mels.append(mel_pred)

            # Stop token
            stop_token = torch.sigmoid(self.stop_proj(decoder_output))
            stop_tokens.append(stop_token)

            attentions.append(attention_weights)

            # Обновление предыдущего мела для следующего шага
            if not use_teacher_forcing:
                # Берем последний сгенерированный кадр
                prev_mel = mel_pred[:, -1, :].detach()
            elif i < max_len - 1:
                # Для teacher forcing берем следующий целевой кадр
                prev_mel = mel_target[:, i, :]

        # Конкатенация всех выходов
        if mels:
            mels = torch.cat(mels, dim=1)  # [B, T, n_mels]
        else:
            mels = torch.zeros(batch_size, 0, self.n_mels).to(device)

        if attentions:
            attentions = torch.stack(attentions, dim=1)  # [B, T_dec, T_enc]
        else:
            attentions = torch.zeros(batch_size, 0, encoder_len).to(device)

        if stop_tokens:
            stop_tokens = torch.cat(stop_tokens, dim=1)  # [B, T_dec]
        else:
            stop_tokens = torch.zeros(batch_size, 0).to(device)

        return mels, attentions, stop_tokens


class TTSModel(nn.Module):
    """Полная TTS модель"""

    def __init__(self, config):
        super().__init__()
        self.config = config

        self.encoder = TextEncoder(
            vocab_size=config.vocab_size,
            embed_dim=config.embed_dim,
            encoder_hidden_dim=config.encoder_hidden_dim,
            dropout=config.dropout
        )

        self.decoder = Decoder(
            encoder_hidden_dim=config.encoder_hidden_dim,
            decoder_hidden_dim=config.decoder_hidden_dim,
            n_mels=config.n_mels,
            reduction_factor=config.reduction_factor,
            dropout=config.dropout
        )

    def forward(self, text: torch.Tensor, mel_target: Optional[torch.Tensor] = None,
                teacher_forcing_ratio: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        encoder_outputs = self.encoder(text)
        mels, attentions, stop_tokens = self.decoder(
            encoder_outputs,
            mel_target,
            teacher_forcing_ratio
        )
        return mels, attentions, stop_tokens

    def infer(self, text: torch.Tensor, max_len: int = 1000) -> torch.Tensor:
        """Инференс модели"""
        self.eval()
        with torch.no_grad():
            encoder_outputs = self.encoder(text)
            batch_size = encoder_outputs.size(0)
            device = encoder_outputs.device
            encoder_len = encoder_outputs.size(1)

            # Маска для внимания
            mask = torch.ones(batch_size, encoder_len).to(device)

            # Инициализация состояний декодера
            h1 = torch.zeros(batch_size, self.decoder.decoder_hidden_dim).to(device)
            c1 = torch.zeros(batch_size, self.decoder.decoder_hidden_dim).to(device)
            h2 = torch.zeros(batch_size, self.decoder.decoder_hidden_dim).to(device)
            c2 = torch.zeros(batch_size, self.decoder.decoder_hidden_dim).to(device)

            prev_mel = torch.zeros(batch_size, self.decoder.n_mels).to(device)

            mels = []
            max_frames = max_len * self.decoder.reduction_factor

            for i in range(max_len):
                prenet_out = self.decoder.prenet(prev_mel)
                context, _ = self.decoder.attention(h2, encoder_outputs, mask)

                lstm1_input = torch.cat([prenet_out, context], dim=-1)
                h1, c1 = self.decoder.lstm1(lstm1_input, (h1, c1))
                h2, c2 = self.decoder.lstm2(h1, (h2, c2))

                decoder_output = torch.cat([h2, context], dim=-1)
                mel_pred = self.decoder.mel_proj(decoder_output)
                mel_pred = mel_pred.view(batch_size, self.decoder.reduction_factor, self.decoder.n_mels)

                mels.append(mel_pred)

                # Обновление предыдущего мела
                prev_mel = mel_pred[:, -1, :]

                # Проверка stop token
                stop_token = torch.sigmoid(self.decoder.stop_proj(decoder_output))
                if stop_token.mean().item() > 0.5:
                    break

            if mels:
                mels = torch.cat(mels, dim=1)
            else:
                mels = torch.zeros(batch_size, 0, self.decoder.n_mels).to(device)

            return mels

    def save(self, path: str):
        """Сохранение модели"""
        torch.save({
            'model_state_dict': self.state_dict(),
            'config': self.config
        }, path)

    @classmethod
    def load(cls, path: str, device: str = 'cpu'):
        """Загрузка модели"""
        checkpoint = torch.load(path, map_location=device)
        model = cls(checkpoint['config'])
        model.load_state_dict(checkpoint['model_state_dict'])
        return model