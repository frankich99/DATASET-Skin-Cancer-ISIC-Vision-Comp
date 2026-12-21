"""Compila el informe ampliado, el artículo IEEE y la presentación Beamer."""

import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def ejecutar(command, cwd):
    result = subprocess.run(command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace", timeout=180)
    if result.returncode:
        print(result.stdout[-10000:])
        raise RuntimeError(f"Falló: {' '.join(command)}")
    return result.stdout


def compilar(name, cwd, pdflatex, bibtex=None):
    command = [pdflatex, "-interaction=nonstopmode", "-halt-on-error", f"{name}.tex"]
    ejecutar(command, cwd)
    if bibtex:
        ejecutar([bibtex, name], cwd)
        ejecutar(command, cwd)
    log = ejecutar(command, cwd)
    match = re.search(r"Output written on .*?\((\d+) pages?", log, re.S)
    if not match:
        raise RuntimeError(f"No se pudo comprobar el número de páginas de {name}.")
    if re.search(r"LaTeX Warning: (?:There were undefined references|(?:Reference|Citation) .*undefined)", log):
        raise RuntimeError(f"Quedaron referencias sin resolver en {name}.")
    return int(match.group(1))


def publicar(source, destination):
    # El archivo visible solo cambia después de completar la compilación.
    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".tmp", delete=False) as stream:
        staged = Path(stream.name)
    try:
        shutil.copyfile(source, staged)
        try:
            staged.replace(destination)
        except PermissionError:
            raise PermissionError(f"Cierre {destination} en el visor PDF y vuelva a ejecutar.") from None
    finally:
        staged.unlink(missing_ok=True)


def main():
    root = Path(__file__).resolve().parent
    pdflatex, bibtex = shutil.which("pdflatex"), shutil.which("bibtex")
    if not pdflatex or not bibtex:
        raise RuntimeError("Se requiere MiKTeX/TeX Live con pdflatex y bibtex. Alternativa: subir latex a Overleaf.")
    ejecutar([sys.executable, str(root / "generar_tablas.py")], root)
    deck = root.parent / "presentacion"
    jobs = {"main": root, "paper_ieee": root, "presentacion_grupo09": deck}
    ignore = shutil.ignore_patterns("*.pdf", "*.aux", "*.log", "*.toc", "*.lof", "*.lot", "*.out",
                                    "*.bbl", "*.blg", "*.nav", "*.snm", "*.vrb", "*.synctex.gz", "__pycache__")
    with tempfile.TemporaryDirectory(prefix="ham10000_tex_") as work:
        build = Path(work)
        for directory in (root, deck):
            shutil.copytree(directory, build / directory.name, ignore=ignore)
        with ThreadPoolExecutor(max_workers=3) as pool:
            pending = {name: pool.submit(compilar, name, build / directory.name, pdflatex,
                                         bibtex if directory == root else None)
                       for name, directory in jobs.items()}
            pages = {name: task.result() for name, task in pending.items()}
        if pages["main"] < 25:
            raise RuntimeError("El informe debe tener al menos 25 páginas.")
        for name, directory in jobs.items():
            filename = f"{name}.pdf"
            publicar(build / directory.name / filename, directory / filename)
            print(f"{filename}: {pages[name]} páginas")


if __name__ == "__main__":
    main()
