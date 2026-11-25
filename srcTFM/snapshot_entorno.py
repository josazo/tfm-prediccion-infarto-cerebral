"""Guarda una instantánea fechada del entorno del TFM.

Uso (desde la raíz del proyecto):
    .\\.venv\\Scripts\\python.exe srcTFM\\snapshot_entorno.py

Escribe entornoTFM/snapshot_entorno_AAAAMMDD_HHMM.txt en UTF-8 sin BOM
(con `pip freeze > archivo`, PowerShell 5.1 lo guardaría en UTF-16).
Las líneas de cabecera empiezan por '#', así que el archivo sirve tal cual
para `pip install -r`. Si existe una instantánea anterior, muestra qué
paquetes han cambiado de versión.
"""

from datetime import datetime
from pathlib import Path
import hashlib
import platform
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "entornoTFM"
MODULE = PROJECT_ROOT / "srcTFM" / "tfm_preprocessing.py"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse(lines):
    pkgs = {}
    for line in lines:
        line = line.strip()
        if line and not line.startswith("#") and "==" in line:
            name, version = line.split("==", 1)
            pkgs[name.lower()] = version
    return pkgs


freeze = subprocess.run(
    [sys.executable, "-m", "pip", "freeze", "--all"],
    capture_output=True, text=True, check=True,
).stdout.splitlines()

now = datetime.now()
header = [
    f"# Instantánea del entorno TFM — {now.isoformat(timespec='seconds')}",
    f"# python: {sys.version.split()[0]} ({sys.executable})",
    f"# plataforma: {platform.platform()}",
]
if MODULE.is_file():
    from importlib.util import module_from_spec, spec_from_file_location
    spec = spec_from_file_location("tfm_preprocessing", MODULE)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    header.append(f"# tfm_preprocessing {module.MODULE_VERSION} sha256: {sha256(MODULE)}")

OUT_DIR.mkdir(exist_ok=True)
previous = sorted(OUT_DIR.glob("snapshot_entorno_*.txt"))
out = OUT_DIR / f"snapshot_entorno_{now:%Y%m%d_%H%M}.txt"
out.write_text("\n".join(header + freeze) + "\n", encoding="utf-8")
print(f"Guardado: {out}  ({len(parse(freeze))} paquetes)")

if previous:
    old = parse(previous[-1].read_text(encoding="utf-8").splitlines())
    new = parse(freeze)
    changes = sorted(
        [f"  cambiado  {k}: {old[k]} -> {new[k]}" for k in old.keys() & new.keys() if old[k] != new[k]]
        + [f"  nuevo     {k}=={new[k]}" for k in new.keys() - old.keys()]
        + [f"  retirado  {k}=={old[k]}" for k in old.keys() - new.keys()]
    )
    print(f"Comparado con {previous[-1].name}:")
    print("\n".join(changes) if changes else "  sin cambios de versión")
