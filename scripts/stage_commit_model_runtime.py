#!/usr/bin/env python3
"""從固定版本的 arm64 Python 環境製作可隨 app 移動的離線推論執行環境。"""
import argparse
from importlib.metadata import distribution
from pathlib import Path
import platform
import shutil
import sys
import sysconfig


def stage(output: Path) -> None:
    if platform.machine() != "arm64" or sys.version_info[:2] != (3, 12):
        raise ValueError("須使用 arm64 Python 3.12")
    base = Path(sys.base_prefix)
    site = Path(sysconfig.get_path("purelib"))
    requirements = Path(__file__).resolve().parents[1] / "src/unifyIME/CommitModel/requirements.txt"
    packages = [entry.split("==") for entry in requirements.read_text().splitlines()
                if entry and not entry.startswith("#")]
    if str(output.resolve()).startswith(str(base.resolve()) + "/"):
        raise ValueError("輸出目錄須位於 Python 安裝目錄外")
    output.mkdir(parents=True, exist_ok=False)
    (output / "bin").mkdir()
    shutil.copy2(Path(sys.executable).resolve(), output / "bin/python3.12")
    ignored = shutil.ignore_patterns("__pycache__", "*.pyc", "site-packages", "test", "tests", "idlelib",
                                     "tkinter", "turtledemo", "ensurepip", "_tkinter*.so", "lib2to3")
    shutil.copytree(base / "lib/python3.12", output / "lib/python3.12", ignore=ignored)
    shutil.copy2(base / "lib/libpython3.12.dylib", output / "lib/libpython3.12.dylib")
    if (base / "LICENSE").is_file():
        shutil.copy2(base / "LICENSE", output / "LICENSE")
    dest = output / "lib/python3.12/site-packages"
    for name, expected in packages:
        installed = distribution(name)
        if installed.version != expected:
            raise ValueError(f"{name} 須使用版本 {expected}")
        if name in {"mlx", "mlx-metal"} and "macosx_14_0_arm64" not in (installed.read_text("WHEEL") or ""):
            raise ValueError(f"{name} 須使用 macOS 14 相容的 arm64 wheel")
        for file in installed.files or []:
            source = Path(installed.locate_file(file)).resolve()
            if not source.is_relative_to(site) or not source.is_file():
                continue
            relative = source.relative_to(site)
            if (relative.suffix == ".pyc"
                    or any(part in {"test", "tests", "__pycache__"} for part in relative.parts)):
                continue
            target = dest / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    stage(parser.parse_args().output)
