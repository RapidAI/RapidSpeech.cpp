import contextlib

import torch


@contextlib.contextmanager
def torch_autocast(device_type: str = "cuda", **kwargs):
    enabled = kwargs.pop("enabled", False)
    if enabled and torch.cuda.is_available():
        with torch.amp.autocast(device_type=device_type, enabled=enabled, **kwargs):
            yield
    else:
        yield


def make_pad_mask(lengths: torch.Tensor, max_len: int = 0) -> torch.Tensor:
    assert lengths.ndim == 1, lengths.ndim
    max_len = max(max_len, lengths.max().item())
    n = lengths.size(0)
    seq_range = torch.arange(0, max_len, device=lengths.device)
    expanded = seq_range.unsqueeze(0).expand(n, max_len)
    return expanded >= lengths.unsqueeze(-1)
