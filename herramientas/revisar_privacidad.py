"""Revisión de privacidad antes de subir el repositorio a GitHub.

Busca en los archivos de texto del proyecto:
  - rutas personales (C:\\Users\\..., /home/..., /Users/...);
  - direcciones de correo electrónico;
  - claves o tokens con formatos conocidos;
  - los términos que se indiquen (nombre, apellidos, usuario de Windows...);
  - archivos CSV que parecen contener registros individuales del conjunto;
  - archivos de más de 50 MB (GitHub rechaza los de más de 100 MB).

No modifica ningún archivo: solo escribe un informe.

Uso (desde la carpeta raíz del proyecto, con el entorno activado):
    python revisar_privacidad.py . --terminos "MiNombre" "MiApellido" "miusuario"
"""
import argparse
import csv
import re
from pathlib import Path

EXCLUDED_DIRS = {".git", ".venv", "venv", "__pycache__", ".ipynb_checkpoints"}
TEXT_EXTENSIONS = {".ipynb", ".py", ".json", ".md", ".txt", ".csv", ".cfg", ".toml",
                   ".yml", ".yaml", ".html", ".cff", ".ini", ".gitignore", ".gitattributes"}
PATTERNS = {
    "ruta personal de Windows": re.compile(r"[A-Za-z]:(\\\\|\\|/)(Users|Usuarios)(\\\\|\\|/)[^\\/\"'\s]+", re.I),
    "ruta personal de Linux/Mac": re.compile(r"/(home|Users)/[A-Za-z0-9._-]+"),
    "correo electrónico": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "posible token o clave": re.compile(r"(ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})"),
}
# Correos que no son personales y pueden ignorarse
ALLOWED_EMAILS = re.compile(r"noreply|example\.(com|org)", re.I)
DATA_COLUMNS = {"stroke", "age", "avg_glucose_level", "bmi", "hypertension"}


def iter_files(root):
    for path in root.rglob("*"):
        if path.is_file() and not any(part in EXCLUDED_DIRS for part in path.relative_to(root).parts):
            yield path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("raiz", type=Path, help="carpeta raíz del proyecto")
    parser.add_argument("--terminos", nargs="*", default=[], help="nombres o usuarios a buscar")
    parser.add_argument("--salida", type=Path, default=Path("informe_privacidad.txt"))
    args = parser.parse_args()
    root = args.raiz.resolve()
    patterns = dict(PATTERNS)
    for term in args.terminos:
        patterns[f"término «{term}»"] = re.compile(re.escape(term), re.I)

    hits, data_files, big_files = [], [], []
    for path in iter_files(root):
        rel = path.relative_to(root)
        size_mb = path.stat().st_size / 1e6
        if size_mb > 50:
            big_files.append(f"{rel} ({size_mb:.1f} MB)")
        if path.suffix.lower() not in TEXT_EXTENSIONS and path.name not in TEXT_EXTENSIONS:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for name, pattern in patterns.items():
            for match in pattern.finditer(text):
                if name == "correo electrónico" and ALLOWED_EMAILS.search(match.group()):
                    continue
                line = text.count("\n", 0, match.start()) + 1
                hits.append(f"{rel}:{line}  [{name}]  {match.group()[:80]}")
        if path.suffix.lower() == ".csv":
            with path.open(encoding="utf-8-sig", errors="ignore") as handle:
                header = next(csv.reader(handle), [])
                n_rows = sum(1 for _ in handle)
            columns = {c.strip() for c in header}
            if len(columns & DATA_COLUMNS) >= 3 or ("id" in columns and n_rows > 1000):
                data_files.append(f"{rel} ({n_rows} filas; columnas: {', '.join(header[:8])})")

    lines = ["INFORME DE PRIVACIDAD", f"Carpeta revisada: {root}", ""]
    lines += ["1. Coincidencias de texto (revisar una a una):"] + (hits or ["   ninguna"]) + [""]
    lines += ["2. CSV que parecen contener registros individuales (no subir):"] + (data_files or ["   ninguno"]) + [""]
    lines += ["3. Archivos de más de 50 MB:"] + (big_files or ["   ninguno"])
    args.salida.write_text("\n".join(lines), encoding="utf-8")
    print(f"Informe guardado en {args.salida.resolve()}: {len(hits)} coincidencias, "
          f"{len(data_files)} CSV con registros, {len(big_files)} archivos grandes.")


if __name__ == "__main__":
    main()
