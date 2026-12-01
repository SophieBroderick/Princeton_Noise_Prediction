"""Regenerate every figure (PNG into figures/png, SVG into figures/svg)."""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    for path in sorted(HERE.glob("fig*.py")):
        spec = importlib.util.spec_from_file_location(path.stem, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.make()
        print("wrote", path.stem)


if __name__ == "__main__":
    main()
