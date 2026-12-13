import torch
from torch import inf, nn

from config import Config


class MultiheadAttention(nn.Module):
    def __init__(
        self,
        d_in: int,
        d_out: int,
        num_heads: int,
        qkv_bias: bool,
        drop_rate: float,
        context_length: int,
    ):
        self.d_in = d_in
        self.d_out = d_out
        self.num_heads = num_heads
        assert self.d_out % self.num_heads == 0
        self.head_dim = self.d_out // self.num_heads
        self.w_query = nn.Linear(self.d_in, self.d_out, bias=qkv_bias)
        self.w_key = nn.Linear(self.d_in, self.d_out, bias=qkv_bias)
        self.w_value = nn.Linear(self.d_in, self.d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(self.d_out, self.d_out)
        self.dropout = nn.Dropout(drop_rate)
        self.register_buffer(
            "mask", torch.triu(torch.ones(context_length, context_length), diagonal=1)
        )

    def forward(self, x: torch.Tensor):
        # x has shape (batch, n, vocab_size)
        batch, context_length, _vocab_size = x.shape
        queries, keys, values = self.w_query(x), self.w_key(x), self.w_value(x)
        # queries has shape (batch, n, emb_dim)
        queries = queries.view((batch, context_length, self.n_heads, self.head_dim))
        keys = keys.view((batch, context_length, self.num_heads, self.head_dim))
        values = values.view((batch, context_length, self.num_heads, self.head_dim))

        # (batch, self.num_heads, context_length, self.head_dim)
        queries = queries.transpose((1, 2))
        keys = keys.transpose((1, 2))
        values = values.transpose((1, 2))

        # here keys becomes (batch, self.num_heads, self.head_dim, context_length)
        # and attention_scores is (b, num_heads, context_length, context_length)
        attention_scores = queries @ keys.transpose((2, 3))
        mask_bool = self.mask.bool()[:context_length, :context_length]  # type: ignore
        attention_scores.masked_fill(mask_bool, -torch.inf)

        attention_weights = torch.softmax(
            attention_scores / torch.sqrt(keys.shape[-1]), dim=-1
        )
        # attention_weights has shape (b, H, T, T)

        context_vector = attention_weights @ values  # (b, H, T, head_dim)
        context_vector = context_vector.transpose((1, 2))  # (b, T, H, head_dim)
        context_vector = context_vector.contiguous().view(
            (batch, context_length, self.d_out)
        )
        context_vector = self.out_proj(context_vector)
