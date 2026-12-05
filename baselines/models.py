"""Self-contained baseline architectures: LSTM, Transformer, iTransformer, PatchTST, and History-only Transformer."""
from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from model.itf_net import AttentionPooling, PositionalEncoding, TimeEmbedding


class AllFeatureLSTM(nn.Module):
    def __init__(
        self,
        input_feature_dim: int,
        time_feature_dim: int,
        num_targets: int,
        horizon: int = 1,
        time_hidden_dim: int = 32,
        time_embedding_dim: int = 16,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        input_dropout: float = 0.0,
        bidirectional: bool = False,
    ) -> None:
        super().__init__()
        self.num_targets = num_targets
        self.horizon = horizon
        self.time_embedding = TimeEmbedding(time_feature_dim, time_hidden_dim, time_embedding_dim)
        self.input_dropout = nn.Dropout(input_dropout)
        self.lstm = nn.LSTM(
            input_size=input_feature_dim + time_embedding_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
            batch_first=True,
        )
        readout_dim = hidden_size * (2 if bidirectional else 1)
        self.head = nn.Sequential(
            nn.LayerNorm(readout_dim),
            nn.Dropout(dropout),
            nn.Linear(readout_dim, num_targets * horizon),
        )

    def forward(self, feature_seq: torch.Tensor, time_seq: torch.Tensor) -> torch.Tensor:
        fused = self.input_dropout(torch.cat([feature_seq, self.time_embedding(time_seq)], dim=-1))
        hidden, _ = self.lstm(fused)
        return self.head(hidden[:, -1]).view(feature_seq.size(0), self.num_targets, self.horizon)


class AllFeatureTransformer(nn.Module):
    def __init__(
        self,
        input_feature_dim: int,
        time_feature_dim: int,
        num_targets: int,
        horizon: int = 1,
        context_length: int = 60,
        time_hidden_dim: int = 32,
        time_embedding_dim: int = 16,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.2,
        input_dropout: float = 0.0,
        readout_mode: str = "attention",
    ) -> None:
        super().__init__()
        self.num_targets = num_targets
        self.horizon = horizon
        self.readout_mode = readout_mode
        self.time_embedding = TimeEmbedding(time_feature_dim, time_hidden_dim, time_embedding_dim)
        self.input_dropout = nn.Dropout(input_dropout)
        self.input_projection = nn.Linear(input_feature_dim + time_embedding_dim, d_model)
        self.positional_encoding = PositionalEncoding(d_model=d_model, max_len=context_length)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout, activation="gelu", batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.pool = AttentionPooling(d_model) if readout_mode == "attention" else None
        head_dim = context_length * d_model if readout_mode == "flatten" else d_model
        self.head = nn.Sequential(nn.LayerNorm(head_dim), nn.Dropout(dropout), nn.Linear(head_dim, num_targets * horizon))

    def forward(self, feature_seq: torch.Tensor, time_seq: torch.Tensor) -> torch.Tensor:
        fused = self.input_dropout(torch.cat([feature_seq, self.time_embedding(time_seq)], dim=-1))
        hidden = self.encoder(self.positional_encoding(self.input_projection(fused)))
        pooled = hidden.flatten(1) if self.readout_mode == "flatten" else (self.pool(hidden) if self.pool is not None else hidden[:, -1])
        return self.head(pooled).view(feature_seq.size(0), self.num_targets, self.horizon)


class AllFeatureITransformer(nn.Module):
    def __init__(
        self,
        input_feature_dim: int,
        time_feature_dim: int,
        num_targets: int,
        horizon: int = 1,
        context_length: int = 60,
        target_feature_indices: Sequence[int] = (),
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.2,
        input_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_targets = num_targets
        self.horizon = horizon
        self.register_buffer("target_feature_indices", torch.tensor([int(i) for i in target_feature_indices], dtype=torch.long))
        self.temporal_projection = nn.Linear(context_length, d_model)
        self.input_dropout = nn.Dropout(input_dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout, activation="gelu", batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(dropout), nn.Linear(d_model, horizon))

    def forward(self, feature_seq: torch.Tensor, time_seq: torch.Tensor) -> torch.Tensor:
        tokens = torch.cat([feature_seq.transpose(1, 2), time_seq.transpose(1, 2)], dim=1)
        hidden = self.encoder(self.input_dropout(self.temporal_projection(tokens)))
        return self.head(hidden.index_select(1, self.target_feature_indices))


class AllFeaturePatchTST(nn.Module):
    def __init__(
        self,
        input_feature_dim: int,
        time_feature_dim: int,
        num_targets: int,
        horizon: int = 1,
        context_length: int = 60,
        target_feature_indices: Sequence[int] = (),
        patch_length: int = 12,
        patch_stride: int = 6,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.2,
        input_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_targets = num_targets
        self.horizon = horizon
        self.patch_length = patch_length
        self.patch_stride = patch_stride
        self.num_patches = 1 + (context_length - patch_length) // patch_stride
        self.num_variables = input_feature_dim + time_feature_dim
        self.register_buffer("target_feature_indices", torch.tensor([int(i) for i in target_feature_indices], dtype=torch.long))

        self.patch_projection = nn.Linear(patch_length, d_model)
        self.patch_position = nn.Parameter(torch.empty(1, self.num_patches, d_model))
        self.variate_embedding = nn.Parameter(torch.empty(1, self.num_variables, d_model))
        nn.init.trunc_normal_(self.patch_position, std=0.02)
        nn.init.trunc_normal_(self.variate_embedding, std=0.02)
        self.input_dropout = nn.Dropout(input_dropout)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout, activation="gelu", batch_first=True
        )
        self.patch_encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.patch_pool = AttentionPooling(d_model)
        self.cross_variable_attention = nn.MultiheadAttention(embed_dim=d_model, num_heads=nhead, dropout=dropout, batch_first=True)
        self.cross_variable_dropout = nn.Dropout(dropout)
        self.cross_variable_norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(dropout), nn.Linear(d_model, horizon))

    def forward(self, feature_seq: torch.Tensor, time_seq: torch.Tensor) -> torch.Tensor:
        all_series = torch.cat([feature_seq.transpose(1, 2), time_seq.transpose(1, 2)], dim=1)
        patches = all_series.unfold(dimension=-1, size=self.patch_length, step=self.patch_stride)
        ph = self.patch_projection(patches) + self.patch_position
        bsz, n_var, n_patch, d_m = ph.shape
        ph = self.patch_encoder(self.input_dropout(ph.reshape(bsz * n_var, n_patch, d_m)))
        var_hidden = self.patch_pool(ph).reshape(bsz, n_var, d_m) + self.variate_embedding
        tgt_hidden = var_hidden.index_select(1, self.target_feature_indices)
        ctx, _ = self.cross_variable_attention(tgt_hidden, var_hidden, var_hidden, need_weights=False)
        tgt_hidden = self.cross_variable_norm(tgt_hidden + self.cross_variable_dropout(ctx))
        return self.head(tgt_hidden)


class TargetOwnHistoryTransformer(nn.Module):
    """Jointly trained 8-target Transformer where each passage sees only its own 60-day history and calendar encodings."""

    def __init__(
        self,
        num_targets: int = 8,
        context_length: int = 60,
        horizon: int = 1,
        time_feature_dim: int = 7,
        time_hidden_dim: int = 32,
        time_embedding_dim: int = 16,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.2,
        input_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_targets = num_targets
        self.context_length = context_length
        self.horizon = horizon
        self.time_embedding = TimeEmbedding(time_feature_dim, time_hidden_dim, time_embedding_dim)
        self.input_projection = nn.Linear(1 + time_embedding_dim, d_model)
        self.positional_encoding = PositionalEncoding(d_model, context_length)
        self.input_dropout = nn.Dropout(input_dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout, activation="gelu", batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.pool = AttentionPooling(d_model)
        self.output_norm = nn.LayerNorm(d_model)
        self.output_dropout = nn.Dropout(dropout)
        self.output_weight = nn.Parameter(torch.empty(num_targets, d_model, horizon))
        self.output_bias = nn.Parameter(torch.zeros(num_targets, horizon))
        nn.init.xavier_normal_(self.output_weight, gain=1e-2)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        for k in list(state_dict.keys()):
            if k.startswith(prefix + "log_variance_head."):
                del state_dict[k]
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)

    def forward(self, target_history: torch.Tensor, time_seq: torch.Tensor) -> torch.Tensor:
        bsz, ctx_len, n_tgt = target_history.shape
        own = target_history.permute(0, 2, 1).unsqueeze(-1)
        t_emb = self.time_embedding(time_seq).unsqueeze(1).expand(-1, n_tgt, -1, -1)
        enc_in = torch.cat([own, t_emb], dim=-1).reshape(bsz * n_tgt, ctx_len, -1)
        h = self.encoder(self.input_dropout(self.positional_encoding(self.input_projection(enc_in))))
        pooled = self.output_dropout(self.output_norm(self.pool(h).reshape(bsz, n_tgt, -1)))
        return torch.einsum("btd,tdh->bth", pooled, self.output_weight) + self.output_bias.unsqueeze(0)
