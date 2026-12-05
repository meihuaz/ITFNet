"""Self-contained masked cross-attention network (ITFNet) for passage transport forecasting."""
from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence
import math

import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.init import constant_, xavier_uniform_
from torch.nn.modules.linear import NonDynamicallyQuantizableLinear
from torch.nn.parameter import Parameter


def parse_lag_windows(spec: str | Sequence[tuple[int, int]] | None) -> list[tuple[int, int]]:
    if spec is None:
        return [(0, 3), (3, 7), (7, 14), (14, 30), (30, 60)]
    if isinstance(spec, str):
        windows: list[tuple[int, int]] = []
        for token in spec.split(","):
            start_s, end_s = token.strip().split(":")
            start, end = int(start_s), int(end_s)
            if start < 0 or end <= start:
                raise argparse.ArgumentTypeError(f"Invalid lag window {token!r}")
            windows.append((start, end))
        return windows
    return [(int(s), int(e)) for s, e in spec]


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int) -> None:
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        enc = torch.zeros(max_len, d_model)
        enc[:, 0::2] = torch.sin(pos * div)
        enc[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("encoding", enc.unsqueeze(0), persistent=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden + self.encoding[:, : hidden.size(1)]


class AttentionPooling(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.score = nn.Linear(d_model, 1)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.score(hidden), dim=1)
        return (hidden * weights).sum(dim=1)


class TimeEmbedding(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, time_seq: torch.Tensor) -> torch.Tensor:
        return self.encoder(time_seq)


class StandardMultiheadAttention(nn.Module):
    """Multi-head cross-attention supporting binary structural masks and legacy log-prior gates."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        bias: bool = True,
        gate_eps: float = 1e-8,
        gate_mode: str = "fixed_binary",
    ) -> None:
        super().__init__()
        if embed_dim <= 0 or num_heads <= 0 or embed_dim % num_heads != 0:
            raise ValueError(f"Invalid embed_dim={embed_dim}, num_heads={num_heads}")
        if gate_mode not in {"fixed_binary", "log_prior", "contribution", "none"}:
            raise ValueError(f"Unsupported gate_mode: {gate_mode}")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.dropout = dropout
        self.gate_eps = gate_eps
        self.gate_mode = gate_mode

        self.in_proj_weight = Parameter(torch.empty((3 * embed_dim, embed_dim)))
        self.in_proj_bias = Parameter(torch.empty(3 * embed_dim)) if bias else None
        self.out_proj = NonDynamicallyQuantizableLinear(embed_dim, embed_dim, bias=bias)
        xavier_uniform_(self.in_proj_weight)
        if self.in_proj_bias is not None:
            constant_(self.in_proj_bias, 0.0)
            constant_(self.out_proj.bias, 0.0)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        causal_gate: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, None]:
        bsz, tgt_len, embed_dim = query.shape
        src_len = key.size(1)

        q_w, k_w, v_w = self.in_proj_weight.chunk(3, dim=0)
        q_b, k_b, v_b = (None, None, None) if self.in_proj_bias is None else self.in_proj_bias.chunk(3, dim=0)
        q = F.linear(query, q_w, q_b).view(bsz, tgt_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = F.linear(key, k_w, k_b).view(bsz, src_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = F.linear(value, v_w, v_b).view(bsz, src_len, self.num_heads, self.head_dim).transpose(1, 2)

        attn_logits = torch.matmul(q * (self.head_dim ** -0.5), k.transpose(-2, -1))
        gate = None
        empty_rows = None
        if causal_gate is not None and self.gate_mode != "none":
            gate = causal_gate.to(device=attn_logits.device, dtype=attn_logits.dtype)
            if gate.dim() == 2:
                gate = gate.unsqueeze(0).unsqueeze(0)
            elif gate.dim() == 3:
                gate = gate.unsqueeze(1) if gate.size(0) == bsz else gate.unsqueeze(0)
            if self.gate_mode == "fixed_binary":
                attn_logits = attn_logits.masked_fill(gate == 0, float("-inf"))
                empty_rows = ~gate.bool().any(dim=-1, keepdim=True)
                attn_logits = attn_logits.masked_fill(empty_rows, 0.0)
            elif self.gate_mode == "log_prior":
                attn_logits = attn_logits + torch.log(gate.clamp_min(self.gate_eps))

        attn_weights = torch.softmax(attn_logits, dim=-1)
        if empty_rows is not None:
            attn_weights = attn_weights.masked_fill(empty_rows, 0.0)
        if gate is not None and self.gate_mode == "contribution":
            attn_weights = attn_weights * gate

        self.last_attention = attn_weights.detach()
        attn_drop = F.dropout(attn_weights, p=self.dropout, training=self.training)
        out = torch.matmul(attn_drop, v).transpose(1, 2).contiguous().view(bsz, tgt_len, embed_dim)
        out = self.out_proj(out)
        if empty_rows is not None:
            out = out.masked_fill(empty_rows.all(dim=1), 0.0)
        return out, None


class CrossAttentionBlock(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float, gate_mode: str = "fixed_binary") -> None:
        super().__init__()
        self.query_norm = nn.LayerNorm(d_model)
        self.source_norm = nn.LayerNorm(d_model)
        self.attn = StandardMultiheadAttention(d_model, nhead, dropout=dropout, gate_mode=gate_mode)
        self.attn_dropout = nn.Dropout(dropout)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, query_tokens: torch.Tensor, source_tokens: torch.Tensor, causal_gate: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.attn(self.query_norm(query_tokens), self.source_norm(source_tokens), self.source_norm(source_tokens), causal_gate)
        hidden = query_tokens + self.attn_dropout(attn_out)
        return hidden + self.ffn(self.ffn_norm(hidden))


class ITFNet(nn.Module):
    """Interpretable lag-window masked cross-attention network for ITF transport forecasting."""

    _LEGACY_IGNORED_PREFIXES = (
        "static_stat_projection.",
        "static_time_projection.",
        "static_source_embedding",
        "static_window_embedding",
        "static_group_source_positions",
        "static_group_window_starts",
        "static_group_window_ends",
        "static_target_mask",
        "static_attention_edge_gate_logit",
        "log_variance_head.",
    )

    def __init__(
        self,
        input_feature_dim: int,
        time_feature_dim: int,
        context_length: int,
        horizon: int,
        target_feature_indices: Sequence[int],
        source_indices: Sequence[int],
        source_lag_mask: Sequence[Sequence[float | bool]] | None = None,
        target_names: Sequence[str] | None = None,
        lag_windows: Sequence[tuple[int, int]] | None = None,
        time_hidden_dim: int = 32,
        time_embedding_dim: int = 16,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.10,
        input_dropout: float = 0.0,
        attention_edge_init: float = 0.0,
        attention_gate_mode: str = "fixed_binary",
        target_history_query: bool = True,
        temporal_encoder_type: str = "lstm",
        use_lag_stat_features: bool = True,
        target_head_mode: str = "target_specific",
    ) -> None:
        super().__init__()
        target_feature_indices = [int(i) for i in target_feature_indices]
        source_indices = list(dict.fromkeys(int(i) for i in source_indices))
        lag_windows = parse_lag_windows(lag_windows)

        self.input_feature_dim = input_feature_dim
        self.time_feature_dim = time_feature_dim
        self.context_length = context_length
        self.horizon = horizon
        self.lag_windows = lag_windows
        self.num_lags = len(lag_windows)
        self.num_sources = len(source_indices)
        self.num_targets = len(target_feature_indices)
        self.d_model = d_model
        self.use_target_history_query = bool(target_history_query)
        self.attention_gate_mode = attention_gate_mode
        self.gate_normalization = "fixed_binary" if attention_gate_mode == "fixed_binary" else "sigmoid"
        self.temporal_encoder_type = temporal_encoder_type
        self.use_lag_stat_features = bool(use_lag_stat_features)
        self.target_head_mode = target_head_mode
        self.target_names = list(target_names or [f"target_{i}" for i in range(self.num_targets)])

        self.register_buffer("source_indices", torch.tensor(source_indices, dtype=torch.long))
        self.register_buffer("target_feature_indices", torch.tensor(target_feature_indices, dtype=torch.long))
        lag_mask = (
            torch.ones(self.num_lags, self.num_sources, dtype=torch.float32)
            if source_lag_mask is None
            else torch.as_tensor(source_lag_mask, dtype=torch.float32).clamp(0.0, 1.0)
        )
        self.register_buffer("source_lag_mask", lag_mask.detach().clone())

        self.time_embedding = TimeEmbedding(time_feature_dim, time_hidden_dim, time_embedding_dim)
        self.temporal_input_projection = nn.Linear(1 + time_embedding_dim, d_model)
        self.temporal_positional_encoding = PositionalEncoding(d_model, context_length)
        if temporal_encoder_type == "transformer":
            self.temporal_encoder = self._build_transformer(d_model, nhead, num_layers, dim_feedforward, dropout)
        else:
            self.temporal_encoder = nn.LSTM(
                input_size=d_model,
                hidden_size=d_model,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
        self.temporal_pool = AttentionPooling(d_model)
        if self.use_lag_stat_features:
            self.lag_stat_projection = nn.Sequential(
                nn.LayerNorm(4),
                nn.Linear(4, d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
            )
            nn.init.xavier_normal_(self.lag_stat_projection[-1].weight, gain=0.1)
            nn.init.zeros_(self.lag_stat_projection[-1].bias)
        else:
            self.lag_stat_projection = None

        self.target_history_input_projection = nn.Linear(1 + time_embedding_dim, d_model)
        self.target_history_positional_encoding = PositionalEncoding(d_model, context_length)
        self.target_history_encoder = self._build_transformer(d_model, nhead, num_layers, dim_feedforward, dropout)
        self.target_history_pool = AttentionPooling(d_model)

        self.feature_embedding = nn.Parameter(torch.zeros(1, input_feature_dim, d_model))
        self.lag_embedding = nn.Parameter(torch.zeros(1, self.num_lags, d_model))
        self.target_query = nn.Parameter(torch.zeros(1, self.num_targets, d_model))
        for p in (self.feature_embedding, self.lag_embedding, self.target_query):
            nn.init.normal_(p, mean=0.0, std=0.02)

        if attention_gate_mode == "fixed_binary":
            self.register_parameter("attention_edge_gate_logit", None)
        else:
            self.attention_edge_gate_logit = nn.Parameter(
                torch.full((self.num_lags, self.num_sources, self.num_targets), float(attention_edge_init))
            )

        self.spatial_encoder = nn.ModuleList(
            [CrossAttentionBlock(d_model, nhead, dim_feedforward, dropout, gate_mode=attention_gate_mode) for _ in range(num_layers)]
        )
        self.input_dropout = nn.Dropout(input_dropout)
        self.output_dropout = nn.Dropout(dropout)
        self.residual_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, horizon),
        )
        nn.init.xavier_normal_(self.residual_head[-1].weight, gain=1e-2)
        nn.init.zeros_(self.residual_head[-1].bias)

        if self.target_head_mode == "target_specific":
            self.target_output_norm = nn.LayerNorm(d_model)
            self.target_output_weight = nn.Parameter(torch.empty(self.num_targets, d_model, horizon))
            self.target_output_bias = nn.Parameter(torch.zeros(self.num_targets, horizon))
            nn.init.xavier_normal_(self.target_output_weight, gain=1e-2)
        else:
            self.target_output_norm = None
            self.register_parameter("target_output_weight", None)
            self.register_parameter("target_output_bias", None)

    @staticmethod
    def _build_transformer(d_model: int, nhead: int, num_layers: int, dim_feedforward: int, dropout: float) -> nn.TransformerEncoder:
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        return nn.TransformerEncoder(layer, num_layers=num_layers)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        for k in list(state_dict.keys()):
            if k.startswith(prefix):
                rel = k[len(prefix) :]
                if any(rel.startswith(ig) for ig in self._LEGACY_IGNORED_PREFIXES):
                    del state_dict[k]
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)

    @property
    def attention_edge_gate(self) -> torch.Tensor:
        if self.attention_gate_mode == "fixed_binary":
            return self.source_lag_mask.unsqueeze(-1).expand(-1, -1, self.num_targets)
        return torch.sigmoid(self.attention_edge_gate_logit) * self.source_lag_mask.unsqueeze(-1)

    @property
    def attention_causal_gate(self) -> torch.Tensor:
        return self.attention_edge_gate.permute(2, 0, 1).reshape(self.num_targets, self.num_lags * self.num_sources)

    def _encode_target_history_query(self, feature_seq: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        bsz = feature_seq.size(0)
        tgt_hist = feature_seq.index_select(2, self.target_feature_indices)
        exp_time = time_emb.unsqueeze(2).expand(-1, -1, self.num_targets, -1)
        tgt_in = torch.cat([tgt_hist.unsqueeze(-1), exp_time], dim=-1)
        tgt_in = tgt_in.permute(0, 2, 1, 3).reshape(bsz * self.num_targets, self.context_length, 1 + time_emb.size(-1))
        h = self.input_dropout(self.target_history_positional_encoding(self.target_history_input_projection(tgt_in)))
        return self.target_history_pool(self.target_history_encoder(h)).reshape(bsz, self.num_targets, self.d_model)

    def _encode_lag_window(
        self,
        source_seq: torch.Tensor,
        time_emb: torch.Tensor,
        lag_index: int,
        start: int,
        end: int,
    ) -> torch.Tensor:
        bsz, _, num_sources = source_seq.shape
        active: torch.Tensor | None = None
        if self.attention_gate_mode == "fixed_binary":
            active = torch.nonzero(self.source_lag_mask[lag_index] > 0, as_tuple=False).squeeze(-1)
            if active.numel() == 0:
                return source_seq.new_zeros((bsz, num_sources, self.d_model))
            if active.numel() < num_sources:
                source_seq = source_seq.index_select(2, active)
            else:
                active = None

        n_cur = source_seq.size(2)
        val_win = source_seq[:, -end:] if start == 0 else source_seq[:, -end:-start]
        time_win = time_emb[:, -end:] if start == 0 else time_emb[:, -end:-start]
        wlen = val_win.size(1)

        exp_time = time_win.unsqueeze(2).expand(-1, -1, n_cur, -1)
        temp_in = torch.cat([val_win.unsqueeze(-1), exp_time], dim=-1)
        temp_in = temp_in.permute(0, 2, 1, 3).reshape(bsz * n_cur, wlen, 1 + time_emb.size(-1))
        h = self.temporal_input_projection(temp_in)
        if self.temporal_encoder_type == "transformer":
            h = self.temporal_positional_encoding(h)
        h = self.input_dropout(h)
        h = self.temporal_encoder(h)[0] if self.temporal_encoder_type == "lstm" else self.temporal_encoder(h)
        tokens = self.temporal_pool(h).reshape(bsz, n_cur, self.d_model)
        if self.lag_stat_projection is not None:
            lag_stats = torch.stack(
                [
                    val_win.mean(dim=1),
                    val_win.std(dim=1, unbiased=False),
                    val_win[:, -1, :],
                    (val_win[:, -1, :] - val_win[:, 0, :]) / float(max(wlen - 1, 1)),
                ],
                dim=-1,
            )
            tokens = tokens + self.lag_stat_projection(lag_stats)
        feat_idx = self.source_indices if active is None else self.source_indices.index_select(0, active)
        tokens = tokens + self.feature_embedding[:, feat_idx]
        tokens = tokens + self.lag_embedding[:, lag_index].unsqueeze(1)
        if active is not None:
            full_tokens = tokens.new_zeros((bsz, num_sources, self.d_model))
            tokens = full_tokens.index_copy(1, active, tokens)
        return tokens

    def forward(self, feature_seq: torch.Tensor, time_seq: torch.Tensor) -> torch.Tensor:
        bsz = feature_seq.size(0)
        time_emb = self.time_embedding(time_seq)
        tgt_hist = feature_seq.index_select(2, self.target_feature_indices).transpose(1, 2)
        base = tgt_hist[:, :, -1:].expand(-1, -1, self.horizon)

        source_seq = feature_seq.index_select(2, self.source_indices)
        lag_tokens = torch.stack(
            [self._encode_lag_window(source_seq, time_emb, idx, s, e) for idx, (s, e) in enumerate(self.lag_windows)],
            dim=1,
        ).reshape(bsz, self.num_lags * self.num_sources, self.d_model)

        query_tokens = self.target_query.expand(bsz, -1, -1)
        if self.use_target_history_query:
            query_tokens = query_tokens + self._encode_target_history_query(feature_seq, time_emb)

        causal_gate = self.attention_causal_gate
        for block in self.spatial_encoder:
            query_tokens = block(query_tokens, lag_tokens, causal_gate)

        target_hidden = self.output_dropout(query_tokens)
        residual = self.residual_head(target_hidden)
        if self.target_output_norm is not None and self.target_output_weight is not None and self.target_output_bias is not None:
            normed = self.target_output_norm(target_hidden)
            residual = residual + torch.einsum("btd,tdh->bth", normed, self.target_output_weight) + self.target_output_bias.unsqueeze(0)
        return base + residual

    def iter_attention_edges(
        self,
        source_labels: Sequence[str] | None = None,
        target_labels: Sequence[str] | None = None,
    ) -> Iterable[dict[str, float | int | str]]:
        gate = self.attention_edge_gate.detach().cpu()
        mask = self.source_lag_mask.detach().cpu()
        src_indices = self.source_indices.detach().cpu().tolist()
        for lag_idx, (start, end) in enumerate(self.lag_windows):
            for src_pos, src_idx in enumerate(src_indices):
                if float(mask[lag_idx, src_pos]) <= 0.0:
                    continue
                src_name = source_labels[src_pos] if source_labels and src_pos < len(source_labels) else str(src_idx)
                for tgt_idx in range(self.num_targets):
                    tgt_name = target_labels[tgt_idx] if target_labels and tgt_idx < len(target_labels) else str(tgt_idx)
                    val = float(gate[lag_idx, src_pos, tgt_idx])
                    yield {
                        "lag_index": lag_idx,
                        "lag_start": start,
                        "lag_end": end,
                        "source_pos": src_pos,
                        "source_index": src_idx,
                        "source": src_name,
                        "query_pos": tgt_idx,
                        "query": tgt_name,
                        "gate": val,
                        "effective": val,
                    }


# Keep backward-compatible alias
NeuralGrangerCausalLagDiscovery = ITFNet


def denormalize_targets(values: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return values * std.view(1, -1, 1) + mean.view(1, -1, 1)


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    target_mean: torch.Tensor,
    target_std: torch.Tensor,
    target_labels: Sequence[str],
) -> dict[str, float]:
    model.eval()
    device = target_mean.device
    total_loss = 0.0
    total_anom_mae = 0.0
    total_raw_mae = 0.0
    total_raw_mse = 0.0
    per_target_abs = torch.zeros(len(target_labels), dtype=torch.float64, device=device)
    per_target_count = 0

    for batch in loader:
        inputs, time_feat, targets, target_seasonal, target_raw = batch[:5]
        inputs = inputs.to(device)
        time_feat = time_feat.to(device)
        targets = targets.to(device)
        target_seasonal = target_seasonal.to(device)
        target_raw = target_raw.to(device)

        preds = model(inputs, time_feat)
        loss = criterion(preds, targets)
        pred_anom = denormalize_targets(preds, target_mean, target_std)
        true_anom = denormalize_targets(targets, target_mean, target_std)
        pred_raw = pred_anom + target_seasonal

        total_loss += float(loss.item())
        total_anom_mae += float(F.l1_loss(pred_anom, true_anom).item())
        total_raw_mae += float(F.l1_loss(pred_raw, target_raw).item())
        total_raw_mse += float(F.mse_loss(pred_raw, target_raw).item())
        per_target_abs += (pred_raw - target_raw).abs().sum(dim=(0, 2)).double()
        per_target_count += int(pred_raw.size(0) * pred_raw.size(2))

    n_batches = max(len(loader), 1)
    metrics = {
        "loss": total_loss / n_batches,
        "anom_mae": total_anom_mae / n_batches,
        "raw_mae": total_raw_mae / n_batches,
        "raw_mse": total_raw_mse / n_batches,
    }
    for label, val in zip(target_labels, (per_target_abs / max(per_target_count, 1)).cpu().tolist()):
        metrics[f"raw_mae_{label}"] = float(val)
    return metrics
