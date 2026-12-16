import torch
import torch.nn.functional as F


def rmsnorm(x:torch.Tensor,weight:torch.Tensor,eps:float,)->torch.Tensor:
    x32=x.float()
    output = x32*torch.rsqrt(x32.pow(2).mean(dim=-1,keepdim=True)+eps)

    return output*(1.0+weight.float()).to(x.dtype)

def rmsnorm_gated(x: torch.Tensor, weight:torch.Tensor, gate:torch.Tensor, eps: float = 1e-6):
    input_dtype = x.dtype
    x = x.to(torch.float32)
    variance = x.pow(2).mean(-1, keepdim=True)
    # Norm before gate
    x = x * torch.rsqrt(variance + eps)
    x = weight * x.to(input_dtype)
    x = x * F.sigmoid(gate.to(torch.float32))

    return x.to(input_dtype)
