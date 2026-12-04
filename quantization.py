
import torch
from model import GPT, vocab_size, embed_size, num_heads

block_size = 64
batch_size = 32
num_layers = 4

device = torch.device("cpu")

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

target_layer = model.transformer[0].ma.heads[0].qkv
weight = target_layer.weight.detach()


def quantize_per_channel(weight):
    scales = weight.abs().amax(dim=1, keepdim=True) / 127
    scales = torch.clamp(scales, min=1e-12)
    quantized = torch.round(weight / scales)
    quantized = quantized.clamp(-127, 127).to(torch.int8)
    return quantized, scales


q_weight, scale_w = quantize_per_channel(weight)

activations = []


def activation_hook(module, inputs, output):
    x = inputs[0]
    activations.append(x.detach().abs().reshape(-1).cpu())


handle = target_layer.register_forward_hook(activation_hook)


def get_calibration_data(data):
    ix = torch.randint(
        0,
        len(data) - block_size - 1,
        (batch_size,)
    )
    x = torch.stack([data[i:i + block_size] for i in ix])
    return x.long()


with torch.no_grad():
    for _ in range(100):
        x = get_calibration_data(calibration_data).to(device)
        model(x)

handle.remove()

all_activations = torch.cat(activations)

scale_x = all_activations.max() / 127
scale_x = torch.clamp(scale_x, min=1e-12)

captured = []


def capture_hook(module, inputs, output):
    captured.append(inputs[0].detach())


handle = target_layer.register_forward_hook(capture_hook)

with torch.no_grad():
    model(x)

handle.remove()

calibration_x = captured[0]


def quantize_int8(tensor, scale):
    quantized = torch.round(tensor / scale)
    quantized = quantized.clamp(-127, 127).to(torch.int8)
    return quantized


q_calibration_x = quantize_int8(calibration_x, scale_x)

calibration_accumulator = torch.matmul(
    q_calibration_x.to(torch.int32),
    q_weight.to(torch.int32).T
)

calibration_output = (
    calibration_accumulator.float()
    * scale_x
    * scale_w.T
)

output_scale = calibration_output.abs().max() / 127
output_scale = torch.clamp(output_scale, min=1e-12)

multiplier = (
    (scale_x * scale_w) / output_scale
).squeeze(1)

shift = 30

multiplier_int = torch.round(
    multiplier * (1 << shift)
).to(torch.int64)


def quantized_linear(q_input):
    accumulator = torch.matmul(
        q_input.to(torch.int32),
        q_weight.to(torch.int32).T
    )

    result = accumulator.to(torch.int64) * multiplier_int

    result = (
        result + (1 << (shift - 1))
    ) >> shift

    return result.clamp(-127, 127).to(torch.int8)


q_x = quantize_int8(calibration_x, scale_x)
q_output = quantized_linear(q_x)

print("Weight dtype:", q_weight.dtype)
print("Input dtype:", q_x.dtype)
print("Accumulator dtype:", calibration_accumulator.dtype)
print("Output dtype:", q_output.dtype)
print("Output shape:", q_output.shape)
print("Weight scales:", scale_w.shape)
print("Multiplier shape:", multiplier_int.shape)
print("Output scale:", output_scale.item())
