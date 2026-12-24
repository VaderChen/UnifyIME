#!/usr/bin/env python3
"""將 arm64 模型資料製成 GitHub Release 分件，產出由 app 簽章保護的安裝清單。"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tarfile


ASSETS = (
    "context_counts.bin",
    "title-context/titles.bin",
    "title-context/metadata.json",
    "title-context/NOTICE.txt",
    "syllable-context/model.safetensors",
    "syllable-context/readings.json",
    "syllable-context/vocab.txt",
    "syllable-context/metadata.json",
    "syllable-context/NOTICE.txt",
    "qwen35-tw-ime-08-mlx/config.json",
    "qwen35-tw-ime-08-mlx/model.safetensors",
    "qwen35-tw-ime-08-mlx/model.safetensors.index.json",
    "qwen35-tw-ime-08-mlx/tokenizer.json",
    "qwen35-tw-ime-08-mlx/tokenizer_config.json",
    "qwen35-tw-ime-08-mlx/compaction.json",
    "qwen35-tw-ime-08-raw/LICENSE",
    "qwen35-tw-ime-08-raw/sources.json",
)
PART_BYTES = 900_000_000


def descriptor(path: Path) -> dict:
    with path.open("rb") as source:
        return {"size": path.stat().st_size, "sha256": hashlib.file_digest(source, "sha256").hexdigest()}


class ArchiveParts:
    def __init__(self, directory: Path):
        self.directory = directory
        self.parts = []
        self.part = None
        self.size = 0

    def close(self):
        if self.part is not None:
            name = Path(self.part.name)
            self.part.close()
            self.parts.append({"name": name.name, **descriptor(name)})
            self.part = None

    def write(self, data):
        remaining = memoryview(data)
        while remaining:
            if self.size == PART_BYTES:
                self.close()
            if self.part is None:
                name = f"UnifyIME-CommitModel-arm64.tar.gz.{len(self.parts) + 1:02d}"
                self.part = (self.directory / name).open("xb")
                self.size = 0
            size = min(PART_BYTES - self.size, len(remaining))
            self.part.write(remaining[:size])
            self.size += size
            remaining = remaining[size:]
        return len(data)


def package(reference: Path, destination: Path, runtime: Path | None):
    source = {name: reference / name for name in ASSETS}
    context = reference / "syllable-context"
    record = json.loads((context / "metadata.json").read_text())
    names = ("model.safetensors", "readings.json", "vocab.txt")
    if record.get("format") != 1 or record.get("files") != {name: descriptor(context / name)["sha256"]
                                                            for name in names}:
        raise ValueError("讀音語境模型、讀音表或字表與轉換紀錄不符")
    titles = reference / "title-context"
    if json.loads((titles / "metadata.json").read_text()).get("sha256") != descriptor(titles / "titles.bin")["sha256"]:
        raise ValueError("名稱索引與建置紀錄不符")
    language = reference / "qwen35-tw-ime-08-mlx"
    record = json.loads((language / "compaction.json").read_text())
    if record.get("files") != {name: descriptor(language / name)["sha256"] for name in ("model.safetensors", "tokenizer.json")}:
        raise ValueError("語言模型或分詞表與詞表精簡紀錄不符")
    license_file = Path(__file__).resolve().parents[1] / "src/unifyIME/CommitModel/notices.txt"
    source[license_file.name] = license_file
    files = {name: descriptor(path) for name, path in source.items()}
    destination.mkdir(parents=True, exist_ok=False)
    parts = ArchiveParts(destination)
    try:
        with gzip.GzipFile(fileobj=parts, mode="wb", compresslevel=1, mtime=0) as stream:
            with tarfile.open(fileobj=stream, mode="w|") as archive:
                for name, path in source.items():
                    info = tarfile.TarInfo(name)
                    info.size = files[name]["size"]
                    info.mode = 0o644
                    with path.open("rb") as item:
                        archive.addfile(info, fileobj=item)
    finally:
        parts.close()
    asset_id = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    manifest = {"schema": 1, "assetID": asset_id, "parts": parts.parts, "files": files}
    if runtime is not None:
        manifest["runtime"] = descriptor(runtime)
        shutil.copy2(runtime, destination / runtime.name)
    (destination / "asset-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{asset_id}，{len(parts.parts)} 件，{sum(part['size'] for part in parts.parts):,} 位元組")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="已驗證模型和資料的來源目錄")
    parser.add_argument("destination", type=Path)
    parser.add_argument("--runtime", type=Path, help="已簽署與公證的獨立 arm64 執行環境 ZIP")
    args = parser.parse_args()
    if args.runtime is not None and args.runtime.name != "UnifyIME-CommitModel-Runtime-arm64.zip":
        parser.error("--runtime 檔名須為 UnifyIME-CommitModel-Runtime-arm64.zip")
    package(args.reference, args.destination, args.runtime)
