"""Build a reproducible source ZIP from the project's distributable files."""
import argparse
import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
ROOT_FILES = (".gitattributes", ".gitignore", "LICENSE", "README.md", "MODEL_CARD.md",
              "IMPROVEMENT_REPORT.md", "pyproject.toml", "play.py", "train.py", "evaluate.py",
              "Build_Mini_AlphaZero_Step_by_Step.ipynb")
DIRECTORIES = {"mini_alphazero": {".py", ".html"}, "tests": {".py"}, "tools": {".py"},
               "configs": {".json"}, "checkpoints": {".json", ".pt"},
               "benchmarks": {".json"}, "evidence": {".json", ".png", ".pt"}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "mini-alphazero.zip")
    args = parser.parse_args()
    files = [ROOT / name for name in ROOT_FILES]
    for directory, extensions in DIRECTORIES.items():
        for path in (ROOT / directory).rglob("*"):
            parts = path.relative_to(ROOT).parts
            if ("__pycache__" not in parts and not any(p.startswith(".") for p in parts)
                    and path.is_file() and not path.is_symlink() and path.suffix in extensions):
                files.append(path)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".zip.tmp")
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
        for path in sorted(files):
            info = ZipInfo("mini-alphazero/" + path.relative_to(ROOT).as_posix())
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, path.read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=9)
    with ZipFile(temporary) as archive:
        if archive.testzip() is not None:
            raise ValueError("Archive CRC verification failed")
    temporary.replace(args.output)
    print(f"{args.output}: {len(files)} files, {args.output.stat().st_size} bytes")
    print("SHA-256", hashlib.sha256(args.output.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
