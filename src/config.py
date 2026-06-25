"""NORELK path config.

C: is precious (SSD) -> only code/checkpoints live here.
All heavy sim records / logs / outputs go to D:\\NOMS-LAB-D\\NORELK (terabytes free).
Same pattern as NOTDP: prefer D:, fall back to a project-local folder if D: is gone.
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]  # ...\NOMS-LAB-C\NORELK

# Heavy data root: prefer D:\NOMS-LAB-D\NORELK, else fall back to project-local _local_out.
_D = Path(r"D:\NOMS-LAB-D\NORELK")
DATA_ROOT = _D if _D.parent.exists() else (PROJECT_ROOT / "_local_out")

OUTPUT_DIR = DATA_ROOT / "outputs"   # figures, generated samples, run artifacts
LOG_DIR = DATA_ROOT / "logs"         # per-run sim logs (can be large)
DATA_DIR = DATA_ROOT / "data"        # any downloaded / reference data

for _p in (OUTPUT_DIR, LOG_DIR, DATA_DIR):
    _p.mkdir(parents=True, exist_ok=True)


def info() -> dict:
    return {
        "DATA_ROOT": str(DATA_ROOT),
        "on_D_drive": DATA_ROOT == _D,
        "OUTPUT_DIR": str(OUTPUT_DIR),
        "LOG_DIR": str(LOG_DIR),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(info(), indent=2, ensure_ascii=False))
