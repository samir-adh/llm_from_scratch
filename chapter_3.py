import marimo

__generated_with = "0.23.6"
app = marimo.App()


@app.cell
def _():
    from torch import nn
    import torch

    return nn, torch


@app.cell
def _(nn, torch):
    class CausalAttention(nn.Module):
        def __init__(
            self,
            d_in: int,
            d_out: int,
            context_length: int,
            dropout: float,
            qkv_bias: bool = False,
        ):
            super().__init__()
            self.d_out = d_out
            self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
            self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
            self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
            self.dropout = nn.Dropout(dropout)
            self.mask: torch.Tensor
            self.register_buffer(
                "mask", torch.triu(torch.ones(context_length, context_length), diagonal=1)
            )

        def forward(self, x: torch.Tensor):
            b, num_tokens, d_in = x.shape
            keys = self.W_key(x)
            queries = self.W_query(x)
            values = self.W_value(x)

            attn_scores = queries @ keys.transpose(1, 2)
            attn_scores.masked_fill_(  # 4
                self.mask.bool()[:num_tokens, :num_tokens], -torch.inf
            )
            attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1)
            attn_weights = self.dropout(attn_weights)

            context_vec = attn_weights @ values
            return context_vec

    return (CausalAttention,)


@app.cell
def _(CausalAttention, nn, torch):
    class MultiHeadAttentionWrapper(nn.Module):
        def __init__(self, d_in: int,
            d_out: int,
            context_length: int,
            dropout: float,
            num_heads: int,
            qkv_bias: bool = False,
            ):
            super().__init__()
            self.heads = nn.ModuleList(
                [CausalAttention(d_in, d_out, context_length, dropout, qkv_bias) for _ in range(num_heads)]
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.cat([head(x) for head in self.heads], dim=-1)

        

    return


if __name__ == "__main__":
    app.run()
