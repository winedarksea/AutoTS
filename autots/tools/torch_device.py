"""Torch device selection shared by the torch-backed models.

Safe to import without torch installed: torch is imported lazily.
"""

import platform


def select_torch_device(allow_mps: bool = True):
    """Return the best available torch device string: cuda > mps > cpu.

    Args:
        allow_mps (bool): if False, skip Apple MPS. Some pretrained backends
            (Chronos-3, Timestral) use float64 ops that MPS cannot run.
    """
    try:
        import torch
    except Exception:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    # only check MPS on macOS to avoid false positives on Linux
    if (
        allow_mps
        and hasattr(torch.backends, 'mps')
        and torch.backends.mps.is_available()
        and platform.system() == "Darwin"
    ):
        return "mps"
    return "cpu"
