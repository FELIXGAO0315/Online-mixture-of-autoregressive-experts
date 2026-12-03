"""Package the verified code and report artifacts; excludes caches, logs and environment folders."""
import _bootstrap  # noqa: F401

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from omar import config
from omar.reproducibility import validate_outputs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=config.ROOT / "submission" / "project1-code.zip")
    args = ap.parse_args()
    validate_outputs()
    manifest_path = config.OUTPUTS / "run_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError("Run experiments/run_all.py to record a verified run before packaging")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for section, root in (("source_sha256", config.ROOT), ("result_sha256", config.OUTPUTS)):
        for name, expected in manifest[section].items():
            path = root / name
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"File changed since the verified run: {path}; rerun the relevant steps and run_all.py")
    hp_hash = hashlib.sha256((config.OUT_TUNING / "hparams.json").read_bytes()).hexdigest()
    if hp_hash != manifest["hparams_sha256"]:
        raise ValueError("Hyperparameters changed since the verified run; rerun the pipeline")
    files = {}
    for name in ("README.md", "requirements.txt", "requirements-reproduce.txt", "pyproject.toml", ".gitignore"):
        files[name] = config.ROOT / name
    for name in ("omar", "experiments", "tests", "docs", "data/snapshots"):
        for path in (config.ROOT / name).rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
                files[path.relative_to(config.ROOT).as_posix()] = path
    for path in config.OUTPUTS.rglob("*"):
        rel = path.relative_to(config.OUTPUTS)
        if path.is_file() and not {"cache", "logs"}.intersection(rel.parts):
            files["outputs/" + rel.as_posix()] = path
    destination = args.output.resolve()
    if destination in {p.resolve() for p in files.values()}:
        raise ValueError("The ZIP destination must not overwrite a source or result file")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(destination, "w", compression=ZIP_DEFLATED) as archive:
        for name, path in sorted(files.items()):
            archive.write(path, "project1/" + name)
    with ZipFile(destination) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("ZIP integrity check failed")
    print(f"Packaged {len(files)} files ({destination.stat().st_size / 1e6:.1f} MB): {destination}")


if __name__ == "__main__":
    main()
