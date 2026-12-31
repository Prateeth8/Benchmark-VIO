"""Efficient LoFTR matcher of the front ends c) and e), with two backends of
one interface (match, self_test, describe):

  hf    eloftr_hf.py: the port in Hugging Face transformers
        (zju-community/efficientloftr), exactly as Basalt-VIO-Kosha uses it.
        The default: it is the code that has run on the pod.
  repo  eloftr_repo.py: the authors' repository and checkpoint
        (third_party/EfficientLoFTR, scripts/get_weights.sh).

Chosen with run_openvio.py --eloftr-backend, or $ELOFTR_BACKEND.
"""

from __future__ import annotations

import os

BACKENDS = ("hf", "repo")


def backend() -> str:
    name = os.environ.get("ELOFTR_BACKEND", "hf")
    if name not in BACKENDS:
        raise ValueError(f"ELOFTR_BACKEND={name!r}: expected one of {BACKENDS}")
    return name


def SemiDenseMatcher(device=None, amp: bool = True, positions: str = "auto", border: int = 4):
    """The matcher of the selected backend."""
    if backend() == "repo":
        from .eloftr_repo import SemiDenseMatcher as Matcher

        # full precision: the repository's mixed-precision mode is a different model configuration
        return Matcher(device, amp=False, positions=positions, border=border)
    from .eloftr_hf import SemiDenseMatcher as Matcher

    return Matcher(device, amp=amp, positions=positions, border=border)
