import tiktoken
import torch
from torch import nn

import modules
from config import Config

GPT_CONFIG_124M = Config(
    vocab_size=50257,
    context_length=1024,
    emb_dim=768,
    n_heads=12,
    n_layers=12,
    drop_rate=0.1,
    qkv_bias=False,
)


def test_dummy_gpt():
    tokenizer = tiktoken.get_encoding("gpt2")
    batch = []
    txt1 = "Every effort moves you"
    txt2 = "Every day holds a"

    batch.append(torch.tensor(tokenizer.encode(txt1)))
    batch.append(torch.tensor(tokenizer.encode(txt2)))
    batch = torch.stack(batch, dim=0)
    print(batch)

    torch.manual_seed(123)
    model = modules.DummyGPTModel(GPT_CONFIG_124M)
    logits = model(batch)
    print(f"Output shape: {logits.shape}")
    print(logits)


def run_relu():
    batch_example = torch.randn(2, 5)
    layer = nn.Sequential(nn.Linear(5, 6), nn.ReLU())
    out = layer(batch_example)
    print(out)


def plot_relu_gelu():
    import matplotlib.pyplot as plt

    gelu, relu = nn.GELU(), nn.ReLU()
    x = torch.linspace(-3, 3, 100)  # 1
    y_gelu, y_relu = gelu(x), relu(x)
    plt.figure(figsize=(8, 3))
    for i, (y, label) in enumerate(zip([y_gelu, y_relu], ["GELU", "ReLU"]), 1):
        plt.subplot(1, 2, i)
        plt.plot(x, y)
        plt.title(f"{label} activation function")
        plt.xlabel("x")
        plt.ylabel(f"{label}(x)")
        plt.grid(True)
    plt.tight_layout()
    plt.show()


def residual_connection_experiment():

    class DeepNeuralNetwork(nn.Module):
        def __init__(self, layer_sizes, use_shortcut):
            super().__init__()
            self.use_shortcut = use_shortcut
            self.layers = nn.ModuleList(
                [  # 1
                    nn.Sequential(nn.Linear(layer_sizes[0], layer_sizes[1]), nn.GELU()),
                    nn.Sequential(nn.Linear(layer_sizes[1], layer_sizes[2]), nn.GELU()),
                    nn.Sequential(nn.Linear(layer_sizes[2], layer_sizes[3]), nn.GELU()),
                    nn.Sequential(nn.Linear(layer_sizes[3], layer_sizes[4]), nn.GELU()),
                    nn.Sequential(nn.Linear(layer_sizes[4], layer_sizes[5]), nn.GELU()),
                ]
            )

        def forward(self, x):
            for layer in self.layers:
                layer_output = layer(x)  # 2
                if self.use_shortcut and x.shape == layer_output.shape:  # 3
                    x = x + layer_output
                else:
                    x = layer_output
            return x

    def print_gradients(model, x):
        output = model(x)  # 1
        target = torch.tensor([[0.0]])

        loss = nn.MSELoss()
        loss = loss(output, target)  # 2

        loss.backward()  # inner_dim
        for name, param in model.named_parameters():
            if "weight" in name:
                print(f"{name} has gradient mean of {param.grad.abs().mean().item()}")

    layer_sizes = [3, 3, 3, 3, 3, 1]
    sample_input = torch.tensor([[1.0, 0.0, -1.0]])
    torch.manual_seed(123)  # 1
    model_without_shortcut = DeepNeuralNetwork(layer_sizes, use_shortcut=False)
    model_with_shortcut = DeepNeuralNetwork(layer_sizes, use_shortcut=True)

    print_gradients(model_without_shortcut, sample_input)
    print()
    print_gradients(model_with_shortcut, sample_input)


if __name__ == "__main__":
    residual_connection_experiment()
