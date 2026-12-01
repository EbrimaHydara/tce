"""Verify the frozen TCE FlashAttention/PyTorch compatibility pair."""

from __future__ import annotations

import sys

import flash_attn
import torch

EXPECTED_TORCH = "2.5.1+cu121"
EXPECTED_FLASH_ATTN = "2.7.4.post1"


def main() -> int:
    print("torch      :", torch.__version__)
    print("torch CUDA :", torch.version.cuda)
    print("flash-attn :", flash_attn.__version__)
    print("CUDA       :", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU        :", torch.cuda.get_device_name(0))

    ok = (
        torch.__version__ == EXPECTED_TORCH
        and flash_attn.__version__ == EXPECTED_FLASH_ATTN
        and torch.cuda.is_available()
    )
    print()
    print("PHASE 11 RUNTIME:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
