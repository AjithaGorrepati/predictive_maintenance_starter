from dataclasses import dataclass
from pathlib import Path

@dataclass
class Paths:
    root: Path
    raw: Path
    interim: Path
    models: Path

def get_paths(root: str = "."):
    r = Path(root)
    return Paths(
        root=r,
        raw=r / "data" / "raw",
        interim=r / "data" / "interim",
        models=r / "data" / "models",
    )
