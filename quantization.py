
import copy
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import GPT, vocab_size, embed_size, num_heads


block_size = 64
batch_size = 32
num_layers = 4
device = torch.device("cpu")


class INT8Linear(nn.Module):
    def __init__(self, layer):
        super().__init__()

        weight = layer.weight.detach().float()

        scale_w = weight.abs().amax(dim=1, keepdim=True) / 127
        scale_w = scale_w.clamp(min=1e-12)

        q_weight = torch.round(weight / scale_w)
        q_weight = q_weight.clamp(-127, 127).to(torch.int8)

        self.register_buffer("q_weight", q_weight)
        self.register_buffer("scale_w", scale_w)

        if layer.bias is not None:
            self.register_buffer("bias", layer.bias.detach().float().clone())
        else:
            self.bias = None

        self.in_features = layer.in_features
        self.out_features = layer.out_features

    def forward(self, x):
        original_dtype = x.dtype
        x_float = x.float()

        scale_x = x_float.abs().amax(dim=-1, keepdim=True) / 127
        scale_x = scale_x.clamp(min=1e-12)

        q_x = torch.round(x_float / scale_x)
        q_x = q_x.clamp(-127, 127).to(torch.int8)

        accumulator = torch.matmul(
            q_x.to(torch.int32),
            self.q_weight.to(torch.int32).T
        )

        output = (
            accumulator.float()
            * scale_x
            * self.scale_w.T
        )

        if self.bias is not None:
            output = output + self.bias

        return output.to(original_dtype)


def quantize_model(module):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(module, name, INT8Linear(child))
        else:
            quantize_model(child)

    return module


def get_logits(output):
    if isinstance(output, tuple):
        return output[0]
    return output


def get_batch(data):
    data = data.long()

    ix = torch.randint(
        0,
        len(data) - block_size - 1,
        (batch_size,)
    )

    x = torch.stack([
        data[i:i + block_size]
        for i in ix
    ])

    y = torch.stack([
        data[i + 1:i + block_size + 1]
        for i in ix
    ])

    return x.to(device), y.to(device)


@torch.no_grad()
def evaluate(model, data, batches=100):
    model.eval()
    losses = []

    for _ in range(batches):
        x, y = get_batch(data)

        logits = get_logits(model(x))

        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            y.reshape(-1)
        )

        losses.append(loss.item())

    mean_loss = sum(losses) / len(losses)
    perplexity = torch.exp(torch.tensor(mean_loss)).item()

    return mean_loss, perplexity


@torch.no_grad()
def compare_logits(fp32_model, int8_model, x):
    fp32_logits = get_logits(fp32_model(x))
    int8_logits = get_logits(int8_model(x))

    difference = fp32_logits - int8_logits

    mae = difference.abs().mean().item()
    max_error = difference.abs().max().item()
    rmse = difference.square().mean().sqrt().item()

    cosine = F.cosine_similarity(
        fp32_logits.reshape(1, -1),
        int8_logits.reshape(1, -1)
    ).item()

    return mae, max_error, rmse, cosine


def model_size_mb(model):
    seen = set()
    total_bytes = 0

    for tensor in list(model.parameters()) + list(model.buffers()):
        storage = tensor.untyped_storage()
        pointer = storage.data_ptr()

        if pointer not in seen:
            seen.add(pointer)
            total_bytes += storage.nbytes()

    return total_bytes / (1024 ** 2)


@torch.no_grad()
def benchmark(model, x, iterations=100):
    model.eval()

    for _ in range(10):
        model(x)

    start = time.perf_counter()

    for _ in range(iterations):
        model(x)

    elapsed = time.perf_counter() - start

    return (elapsed / iterations) * 1000


model = GPT(
    vocab_size,
    embed_size,
    num_heads,
    block_size,
    num_layers
).to(device)

state_dict = torch.load(
    "gpt_best.pth",
    map_location=device,
    weights_only=True
)

model.load_state_dict(state_dict)
model.eval()

fp32_model = copy.deepcopy(model)
fp32_model.eval()

int8_model = copy.deepcopy(model)
int8_model = quantize_model(int8_model)
int8_model.eval()

quantized_layers = sum(
    isinstance(module, INT8Linear)
    for module in int8_model.modules()
)

print("Quantized linear layers:", quantized_layers)

calibration_data = calibration_data.long()
validation_data = calibration_data

x, y = get_batch(validation_data)

mae, max_error, rmse, cosine = compare_logits(
    fp32_model,
    int8_model,
    x
)

fp32_loss, fp32_perplexity = evaluate(
    fp32_model,
    validation_data
)

int8_loss, int8_perplexity = evaluate(
    int8_model,
    validation_data
)

fp32_size = model_size_mb(fp32_model)
int8_size = model_size_mb(int8_model)

fp32_speed = benchmark(fp32_model, x)
int8_speed = benchmark(int8_model, x)

torch.save(
    int8_model.state_dict(),
    "gpt_int8.pth"
)

print("\nLOGIT COMPARISON")
print("MAE:", mae)
print("Maximum error:", max_error)
print("RMSE:", rmse)
print("Cosine similarity:", cosine)

print("\nMODEL EVALUATION")
print("FP32 loss:", fp32_loss)
print("INT8 loss:", int8_loss)
print("FP32 perplexity:", fp32_perplexity)
print("INT8 perplexity:", int8_perplexity)

print("\nMODEL SIZE")
print("FP32:", fp32_size, "MB")
print("INT8:", int8_size, "MB")
print("Reduction:", (1 - int8_size / fp32_size) * 100, "%")

print("\nINFERENCE SPEED")
print("FP32:", fp32_speed, "ms")
print("INT8:", int8_speed, "ms")
print("Speed ratio:", fp32_speed / int8_speed)

print("\nSaved: gpt_int8.pth")
print("Quantization achieved")
