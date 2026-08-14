"""Release CUDA memory so Stop → Start does not stack a second DiT / Hybrid-LM."""

from __future__ import annotations

import gc


def empty_cuda() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass
    except Exception:
        pass


def tensors_to_cpu(obj):
    """Clone nested tensors to CPU so torch.save does not pin extra GPU buffers."""
    import torch
    if torch.is_tensor(obj):
        return obj.detach().to('cpu')
    if isinstance(obj, dict):
        return {k: tensors_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        seq = [tensors_to_cpu(v) for v in obj]
        return type(obj)(seq) if not isinstance(obj, tuple) else tuple(seq)
    return obj
