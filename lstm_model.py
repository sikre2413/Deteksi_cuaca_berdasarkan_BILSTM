"""
lstm_model.py - Arsitektur BiLSTM + Temporal Attention (PyTorch) untuk klasifikasi 6 kategori cuaca.
"""
import torch
import torch.nn as nn


class WeatherLSTM(nn.Module):
    def __init__(self, n_features: int, n_classes: int, hidden: int = 64,
                 layers: int = 2, dropout: float = 0.4):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden,
            num_layers=layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.attn = nn.Linear(hidden * 2, 1)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden * 2),
            nn.Linear(hidden * 2, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        out, _ = self.lstm(x)                       # (batch, window, hidden*2)
        weights = torch.softmax(self.attn(out), 1)  # fokus pada hari-hari transisi cuaca
        context = (out * weights).sum(dim=1)        # (batch, hidden*2)
        return self.head(context)
