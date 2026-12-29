"""One module per estimator: how its configuration is written from the
calibration, and what its output means. See kosha/docs/adapter_contract.md."""

from __future__ import annotations

import importlib
from types import ModuleType

SYSTEMS = ("openvins", "vins_fusion", "orbslam2", "rovio", "envio", "dmvio")

_REQUIRED = ("NAME", "TITLE", "CAMERAS", "USES_IMU", "ESTIMATE_FRAME", "ALIGN", "write_config")


def load(name: str) -> ModuleType:
    if name not in SYSTEMS:
        raise ValueError(f"unknown system {name!r} (known: {', '.join(SYSTEMS)})")
    module = importlib.import_module(f"{__name__}.{name}")
    missing = [a for a in _REQUIRED if not hasattr(module, a)]
    if missing:
        raise AttributeError(f"systems/{name}.py lacks {missing}")
    if module.ESTIMATE_FRAME not in ("imu", "cam0") or module.ALIGN not in ("se3", "sim3"):
        raise ValueError(f"systems/{name}.py: bad ESTIMATE_FRAME or ALIGN")
    return module
