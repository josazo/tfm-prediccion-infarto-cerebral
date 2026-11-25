"""Comprueba que los archivos del repositorio coinciden con las huellas de los manifiestos.

Lee todos los archivos cuyo nombre contiene «manifest» y termina en .json, busca en
ellos las entradas con una ruta y una huella SHA-256, localiza cada archivo y
compara su huella actual con la registrada.

Sirve para comprobar, antes y después de subir el repositorio, que ningún archivo
ha cambiado (por ejemplo, por una conversión de finales de línea).

Uso (desde la carpeta raíz del proyecto):
    python verificar_manifiestos.py .
"""
import argparse
import hashlib
import json
from pathlib import Path

EXCLUDED_DIRS = {".git", ".venv", "venv", "__pycache__", ".ipynb_checkpoints"}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def entries(obj):
    """Devuelve los pares (ruta, huella) de cualquier nivel del JSON."""
    if isinstance(obj, dict):
        keys = {k.lower(): k for k in obj}
        path_key = next((keys[k] for k in ("path", "file", "ruta", "archivo") if k in keys), None)
        hash_key = next((keys[k] for k in ("sha256", "hash", "huella") if k in keys), None)
        if path_key and hash_key and isinstance(obj[path_key], str) and isinstance(obj[hash_key], str):
            yield obj[path_key], obj[hash_key]
        for value in obj.values():
            yield from entries(value)
        # Formato {"ruta": "huella"}
        for key, value in obj.items():
            if isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdefABCDEF" for c in value) \
                    and ("." in key or "/" in key or "\\" in key):
                yield key, value
    elif isinstance(obj, list):
        for value in obj:
            yield from entries(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("raiz", type=Path)
    root = parser.parse_args().raiz.resolve()
    files = [p for p in root.rglob("*") if p.is_file()
             and not any(part in EXCLUDED_DIRS for part in p.relative_to(root).parts)]
    by_name = {}
    for p in files:
        by_name.setdefault(p.name, []).append(p)

    totals = {"OK": 0, "DISTINTA": 0, "NO ENCONTRADO": 0, "AMBIGUO": 0}
    for manifest in sorted(p for p in files if "manifest" in p.name.lower() and p.suffix == ".json"):
        try:
            data = json.loads(manifest.read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError as error:
            print(f"\n{manifest.relative_to(root)}: no se pudo leer ({error})")
            continue
        print(f"\n== {manifest.relative_to(root)}")
        for raw_path, expected in dict(entries(data)).items():
            rel = Path(raw_path.replace("\\", "/"))
            candidates = [c for c in (manifest.parent / rel, manifest.parent.parent / rel, root / rel) if c.is_file()]
            if not candidates:
                matches = by_name.get(rel.name, [])
                candidates = matches if len(matches) == 1 else []
                if len(matches) > 1:
                    status = "AMBIGUO"
                    totals[status] += 1
                    print(f"  [{status}] {raw_path} ({len(matches)} archivos con ese nombre)")
                    continue
            if not candidates:
                status = "NO ENCONTRADO"
            else:
                status = "OK" if sha256(candidates[0]) == expected.lower() else "DISTINTA"
            totals[status] += 1
            if status != "OK":
                print(f"  [{status}] {raw_path}")
    print("\nResumen:", ", ".join(f"{k}: {v}" for k, v in totals.items()))
    print("«NO ENCONTRADO» es esperable en los archivos que no se suben (datos, .joblib).")
    print("«DISTINTA» indica que el archivo cambió después de la ejecución: revisarlo antes de subirlo.")


if __name__ == "__main__":
    main()
