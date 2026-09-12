"""复用自 TAAC_Baseline/model.py 的基础组件（已剥离 RoPE，V1 不使用 RoPE）。

保留原实现的核心逻辑：
  - 多头投影/reshape + F.scaled_dot_product_attention；
  - torch.nan_to_num(nan=0) 兜底全 padding 行；
  - W_g sigmoid 门控（初始化 gate 偏置=1，近似恒等）；
  - CrossAttention 的 pre-LN residual；
  - TransformerEncoder 的 pre-LN self-attn + GELU FFN。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiheadAttention(nn.Module):
    """多头注意力（RoPEMultiheadAttention 的无 RoPE 版本）。"""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.dropout = dropout

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.W_g = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.W_g.weight)
        nn.init.constant_(self.W_g.bias, 1.0)

    def forward(self, query, key, value, key_padding_mask=None):
        """key_padding_mask: (B, Lk) bool，True 表示 padding 位置。"""
        B, Lq, _ = query.shape
        Lk = key.shape[1]

        Q = self.W_q(query)
        K = self.W_k(key)
        V = self.W_v(value)

        Q = Q.view(B, Lq, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, Lk, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, Lk, self.num_heads, self.head_dim).transpose(1, 2)

        sdpa_attn_mask = None
        if key_padding_mask is not None:
            sdpa_attn_mask = ~key_padding_mask.unsqueeze(1).unsqueeze(2)  # (B,1,1,Lk)
            sdpa_attn_mask = sdpa_attn_mask.expand(B, self.num_heads, Lq, Lk)

        dropout_p = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(Q, K, V, attn_mask=sdpa_attn_mask, dropout_p=dropout_p)
        out = torch.nan_to_num(out, nan=0.0)

        out = out.transpose(1, 2).contiguous().view(B, Lq, self.d_model)
        G = self.W_g(query)
        out = out * torch.sigmoid(G)
        out = self.W_o(out)
        return out


class CrossAttention(nn.Module):
    """Cross-attention：query 来自 query token，key/value 来自序列 token（pre-LN residual）。"""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0, ln_mode: str = "pre") -> None:
        super().__init__()
        self.ln_mode = ln_mode
        self.attn = MultiheadAttention(d_model, num_heads, dropout)
        if ln_mode in ("pre", "post"):
            self.norm_q = nn.LayerNorm(d_model)
            self.norm_kv = nn.LayerNorm(d_model)

    def forward(self, query, key_value, key_padding_mask=None):
        """query: (B, Nq, D)；key_value: (B, L, D)。返回 (B, Nq, D)。"""
        residual = query
        if self.ln_mode == "pre":
            query = self.norm_q(query)
            key_value = self.norm_kv(key_value)
        out = self.attn(query=query, key=key_value, value=key_value, key_padding_mask=key_padding_mask)
        out = residual + out
        if self.ln_mode == "post":
            out = self.norm_q(out)
        return out


class TransformerEncoder(nn.Module):
    """单层 Transformer Encoder（pre-LN self-attention + GELU FFN）。"""

    def __init__(self, d_model: int, num_heads: int, hidden_mult: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.self_attn = MultiheadAttention(d_model, num_heads, dropout)
        hidden_dim = d_model * hidden_mult
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x, key_padding_mask=None):
        residual = x
        x = self.norm1(x)
        x = self.self_attn(query=x, key=x, value=x, key_padding_mask=key_padding_mask)
        x = residual + x

        residual = x
        x = self.norm2(x)
        x = self.ffn(x)
        x = residual + x
        return x
