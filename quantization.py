import torch
state_dict=torch.load(
    "gpt_best.pth",
    map_location="cpu",
    weights_only=True
)

weight=state_dict["trans.0.ma.heads.0.qkv.weight"]
def quantize_int8(weight):
    scale=weight.abs().max()/127
    quantized_weight=torch.round(weight/scale).clamp(-127,127).to(torch.int8)
    return quantized_weight,scale

q_weight, scale = quantize_int8(weight)

reconstructed = q_weight.float() * scale

# print("Original dtype:", weight.dtype)
# print("Quantized dtype:", q_weight.dtype)
# print("Original size:", weight.numel() * weight.element_size())
# print("Quantized size:", q_weight.numel() * q_weight.element_size())
# print("Scale:", scale.item())
# print("Mean absolute error:", (weight - reconstructed).abs().mean().item())
# print([k for k in state_dict.keys() if "qkv.weight" in k])

x = torch.randn(1, 128)

q_x, scale_x = quantize_int8(x)

print("Activation dtype:", q_x.dtype)
print("Activation shape:", q_x.shape)
print("Activation scale:", scale_x.item())
accumulator=torch.matmul(
    q_x.to(torch.int32),
    q_weight.to(torch.int32).T

)
# output = accumulator.float() * scale_x * scale
calibration_x=torch.randn(128,128)
q_calibration_x, scale_calibration_x = quantize_int8(calibration_x)
calibration_acc=torch.matmul(q_calibration_x,q_weight)
calibration_output=calibration_acc.float()*scale_calibration_x*scale
output_s=calibration_output.abs().max()/127

def requantize_int8(accumulator, scale_x, scale_w, output_scale):
    multiplier = (scale_x * scale_w) / output_scale

    shift = 30
    multiplier_int = round(multiplier * (1 << shift))

    result = accumulator.to(torch.int64) * multiplier_int

    result = (result + (1 << (shift - 1))) >> shift

    return result.clamp(-127, 127).to(torch.int8)

original_output= x@weight.T
output_scale=original_output.abs().max()/127
q_output=torch.round(accumulator.float()*scale_x*scale/output_scale).clamp(-127,127).to(torch.int8)
reconstructed_output=q_output.float()*output_scale

q_output = requantize_int8(
    accumulator,
    scale_x,
    scale,
    output_scale
)

print("Accumulator:", accumulator.dtype)
print("Final output:", q_output.dtype)
print("Output shape:", q_output.shape)
print("Output:", q_output)

# print("Accumulator:", accumulator.dtype)
# print("Final output:", q_output.dtype)
# print("Output shape:", q_output.shape)
# print("Output error:", (original_output - reconstructed_output).abs().mean().item())
