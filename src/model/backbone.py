"""Unified Backbone：[user]+[Q]+[L]+[E] 拼接 → 2 层共享 TransformerEncoder → 段切回。"""
import torch
import torch.nn as nn

from .components import TransformerEncoder


class UnifiedBackbone(nn.Module):
    def __init__(self, d_model=64, num_layers=2, num_heads=4, dropout=0.0):
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerEncoder(d_model, num_heads, dropout=dropout) for _ in range(num_layers)
        ])

    def forward(self, ctx, q_tok, l_tok, e_tok, q_len, l_len, e_len):
        """ctx:(B,1,d)；q_tok:(B,Lq,d)；l_tok:(B,Ll,d)；e_tok:(B,Le,d)；
        q_len/l_len/e_len:(B,)。返回 H_user(B,d)、H_Q(B,Lq,d)、H_L、H_E。"""
        x = torch.cat([ctx, q_tok, l_tok, e_tok], dim=1)  # (B, 1+Lq+Ll+Le, d)

        B = x.shape[0]
        device = x.device
        Lq, Ll, Le = q_tok.shape[1], l_tok.shape[1], e_tok.shape[1]

        seg_masks = [torch.zeros(B, 1, dtype=torch.bool, device=device)]  # user 段无 padding
        seg_masks.append(torch.arange(Lq, device=device).unsqueeze(0) >= q_len.unsqueeze(1))
        seg_masks.append(torch.arange(Ll, device=device).unsqueeze(0) >= l_len.unsqueeze(1))
        seg_masks.append(torch.arange(Le, device=device).unsqueeze(0) >= e_len.unsqueeze(1))
        key_padding_mask = torch.cat(seg_masks, dim=1)  # (B, 1+Lq+Ll+Le)，True=pad

        for layer in self.layers:
            x = layer(x, key_padding_mask=key_padding_mask)

        h_user = x[:, 0, :]                 # (B, d)
        h_q = x[:, 1:1 + Lq, :]
        h_l = x[:, 1 + Lq:1 + Lq + Ll, :]
        h_e = x[:, 1 + Lq + Ll:, :]
        return h_user, h_q, h_l, h_e
