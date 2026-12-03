# Pure-torch stub for k2's swoosh activations (inference only).
# swoosh_l(x) = logaddexp(0, x-4) - 0.08x - 0.035
# swoosh_r(x) = logaddexp(0, x-1) - 0.08x - 0.313261687
import torch


def swoosh_l_forward(x: torch.Tensor) -> torch.Tensor:
    zero = torch.zeros((), dtype=x.dtype, device=x.device)
    return torch.logaddexp(zero, x - 4.0) - 0.08 * x - 0.035


def swoosh_r_forward(x: torch.Tensor) -> torch.Tensor:
    zero = torch.zeros((), dtype=x.dtype, device=x.device)
    return torch.logaddexp(zero, x - 1.0) - 0.08 * x - 0.313261687


def swoosh_l(x: torch.Tensor) -> torch.Tensor:
    return swoosh_l_forward(x)


def swoosh_r(x: torch.Tensor) -> torch.Tensor:
    return swoosh_r_forward(x)


def swoosh_l_forward_and_deriv(x: torch.Tensor):
    y = swoosh_l_forward(x)
    d = torch.sigmoid(x - 4.0) - 0.08
    return y, d


def swoosh_r_forward_and_deriv(x: torch.Tensor):
    y = swoosh_r_forward(x)
    d = torch.sigmoid(x - 1.0) - 0.08
    return y, d
