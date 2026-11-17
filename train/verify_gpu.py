import torch

print("torch", torch.__version__)
print("cuda available", torch.cuda.is_available())
assert torch.cuda.is_available(), "CUDA no disponible"
print("gpu", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
a = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
b = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
c = a @ b
torch.cuda.synchronize()
print("matmul bf16 ok", c.dtype, c.device, float(c.float().abs().mean()))
