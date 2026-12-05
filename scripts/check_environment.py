"""Print a factual report about the local environment.

Nothing is assumed: anything that cannot be read is reported as 'unavailable'.
"""

from __future__ import annotations

import platform
import sys


def _line(name: str, value: object) -> None:
    print(f"{name:<24}{value}")


def main() -> int:
    print("== Python / OS ==")
    _line("python", sys.version.split()[0])
    _line("executable", sys.executable)
    _line("platform", platform.platform())

    print("\n== CPU / RAM ==")
    try:
        import psutil

        _line("cpu cores (phys)", psutil.cpu_count(logical=False))
        _line("cpu threads (logical)", psutil.cpu_count(logical=True))
        _line("ram total, GiB", round(psutil.virtual_memory().total / 2**30, 1))
    except Exception as exc:  # noqa: BLE001
        _line("psutil", f"unavailable ({exc})")

    print("\n== PyTorch / GPU ==")
    try:
        import torch

        _line("torch", torch.__version__)
        _line("cuda build", torch.version.cuda)
        _line("cuda available", torch.cuda.is_available())
        _line("torch cpu threads", torch.get_num_threads())
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            _line("gpu", props.name)
            _line("vram total, GiB", round(props.total_memory / 2**30, 2))
    except Exception as exc:  # noqa: BLE001
        _line("torch", f"unavailable ({exc})")

    try:
        import pynvml

        pynvml.nvmlInit()
        driver = pynvml.nvmlSystemGetDriverVersion()
        _line("nvidia driver", driver.decode() if isinstance(driver, bytes) else driver)
        pynvml.nvmlShutdown()
    except Exception as exc:  # noqa: BLE001
        _line("nvidia driver (nvml)", f"unavailable ({exc})")

    print("\n== Libraries ==")
    for name in ("numpy", "scipy", "pandas", "matplotlib", "sklearn", "wfdb", "streamlit", "plotly", "yaml"):
        try:
            module = __import__(name)
            _line(name, getattr(module, "__version__", "version unknown"))
        except Exception as exc:  # noqa: BLE001
            _line(name, f"unavailable ({exc})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
