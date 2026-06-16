import torch


def get_device(user_specified: str | None = None) -> torch.device:
    """Return torch device in priority order: user choice > cuda > xpu > cpu.

    Args:
        user_specified: One of 'auto', 'cuda', 'xpu', 'cpu', or None.
            If 'auto' or None, auto-detect in the priority order above.
    """
    if user_specified is not None and user_specified != "auto":
        return torch.device(user_specified)

    if torch.cuda.is_available():
        return torch.device("cuda")

    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")

    return torch.device("cpu")
