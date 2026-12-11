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
    "phonetic-candidates.npy",
    "phonetic-training.json",
    "g2pw-v2/G2PWModel/g2pw.onnx",
    "g2pw-v2/G2PWModel/POLYPHONIC_CHARS.txt",
    "g2pw-v2/G2PWModel/MONOPHONIC_CHARS.txt",
    "g2pw-v2/bert-tokenizer/vocab.txt",
    "mcbopomofo-reference/BPMFBase.txt",
    "naer-frequency/compiled.json",
    "pumpkin/onnx/slim/laya.one.next.slim.onnx",
    "pumpkin/onnx/slim/tokenizer.json",
    "pumpkin/onnx/slim/unified_vocab.json",
    "qwen3-base/config.json",
    "qwen3-base/model-00001-of-00001.safetensors",
    "qwen3-base/model.safetensors.index.json",
    "qwen3-base/tokenizer.json",
    "qwen3-base/tokenizer_config.json",
    "qwen3-phonetic-phrase-tokens/index.json",
    "qwen3-phonetic-phrase-tokens/summary.json",
    "qwen35-tw-ime-08-mlx/config.json",
    "qwen35-tw-ime-08-mlx/model.safetensors",
    "qwen35-tw-ime-08-mlx/model.safetensors.index.json",
    "qwen35-tw-ime-08-mlx/tokenizer.json",
    "qwen35-tw-ime-08-mlx/tokenizer_config.json",
    "sloth-25m/syl_vocab.json",
    "sloth-25m/syl2legal.npz",
    "sloth-onnx/onnx/model_quantized.onnx",
    "sloth-onnx/syl_vocab.json",
    "sloth-onnx/tokenizer/tokenizer.json",
    "unihan17-variant/Unihan_Variants.txt",
    "mcbopomofo-reference/LICENSE.txt",
    "naer-frequency/sources.json",
    "pumpkin/LICENSE",
    "qwen3-base/LICENSE",
    "qwen3-base/NOTICE",
    "qwen35-tw-ime-08-raw/LICENSE",
    "qwen35-tw-ime-08-raw/sources.json",
    "sloth-onnx/download-evidence.json",
    "g2pw-v2/download-manifest.json",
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


def package(reference: Path, destination: Path, runtime: Path | None, compact: bool):
    destination.mkdir(parents=True, exist_ok=False)
    asset_names = [name for name in ASSETS if not (compact and name.startswith("qwen3-base/"))]
    optional = "g2pw-v2/G2PWModel/quantization.json"
    if (reference / optional).is_file():
        asset_names.append(optional)
    source = {name: reference / name for name in asset_names}
    license_file = Path(__file__).resolve().parents[1] / "src/unifyIME/CommitModel/notices.txt"
    source[license_file.name] = license_file
    files = {name: descriptor(path) for name, path in source.items()}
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
    parser.add_argument("--compact", action="store_true", help="由 0.8B 模型共用重排及多字搜尋")
    args = parser.parse_args()
    if args.runtime is not None and args.runtime.name != "UnifyIME-CommitModel-Runtime-arm64.zip":
        parser.error("--runtime 檔名須為 UnifyIME-CommitModel-Runtime-arm64.zip")
    package(args.reference, args.destination, args.runtime, args.compact)
