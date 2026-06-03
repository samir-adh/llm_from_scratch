import torch
from utils import assert_size

class SelfAttention(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x is of size (num_tokens, embedding_size)
            num_tokens, embedding_size = x.size()
            dot_products = x @ x.T
            attention_weights = torch.softmax(input=dot_products, dim=1)
            assert attention_weights.size() == (num_tokens, num_tokens)
            # assert ( all_equals_one== 1), all_equals_one
            # (num_tokens,num_tokens) @ (num_tokens, num_embeddings) -> (num_tokens,num_embeddings)
            outputs = attention_weights @ x
            return outputs

class LinearNoBias(torch.nn.Linear):
        def __init__(
            self,
            in_features: int,
            out_features: int,
            bias: bool = True,
            device=None,
            dtype=None,
        ) -> None:
            super().__init__(
                in_features=in_features,
                out_features=out_features,
                bias=False,
                device=device,
                dtype=dtype,
            )


class TrainableSelfAttention(torch.nn.Module):
    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.query = LinearNoBias(in_features=in_features, out_features=out_features)
        self.key = LinearNoBias(in_features=in_features, out_features=out_features)
        self.value = LinearNoBias(in_features=in_features, out_features=out_features)
        self._in_features = in_features
        self._out_features = out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        num_tokens, embedding_dim = x.size()
        queries = self.query(x)
        keys = self.key(x)
        value = self.value(x)
        assert_size(
            expected_size=(num_tokens, self._out_features), actual_size=queries.size()
        )
        attention_scores = (queries @ keys.T) / (embedding_dim**0.5)
        assert_size(
            expected_size=(num_tokens, num_tokens), actual_size=attention_scores.size()
        )
        attention_weights = torch.softmax(attention_scores, dim=-1)
        context_vector = attention_weights @ value
        assert_size(
            expected_size=(num_tokens, self._out_features),
            actual_size=context_vector.size(),
        )
        return context_vector

