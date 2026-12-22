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


def package(reference: Path, destination: Path, runtime: Path | None, compact: bool, masked: Path | None = None,
            titles: Path | None = None, reranker: Path | None = None, technical: Path | None = None,
            reading_context: Path | None = None):
    asset_names = [name for name in ASSETS if not (compact and name.startswith("qwen3-base/"))]
    optional = "g2pw-v2/G2PWModel/quantization.json"
    if (reference / optional).is_file():
        asset_names.append(optional)
    source = {name: reference / name for name in asset_names}
    if masked is not None:
        record = json.loads((masked / "quantization.json").read_text())
        if (record.get("converted_sha256") != descriptor(masked / "model.safetensors")["sha256"]
                or record.get("vocab_sha256") != descriptor(source["g2pw-v2/bert-tokenizer/vocab.txt"])["sha256"]
                or record.get("bits") not in (4, 8) or record.get("group_size") != 64):
            raise ValueError("遮罩模型或既有分詞表與量化紀錄不符")
        for name in ("quantization.json", "model.safetensors", "NOTICE.txt"):
            source["masked-context/" + name] = masked / name
    if titles is not None:
        if masked is None:
            raise ValueError("標題比對需要遮罩模型的異體字及單字保護")
        metadata = json.loads((titles / "metadata.json").read_text())
        resources = Path(__file__).resolve().parents[1] / "src/unifyIME/Resources"
        lexicons = {name: descriptor(resources / name)["sha256"] for name in ("phrase_map.tsv", "common_map.tsv")}
        if (metadata.get("sha256") != descriptor(titles / "titles.bin")["sha256"]
                or metadata.get("lexicons") != lexicons
                or metadata.get("unihan_sha256") != descriptor(source["unihan17-variant/Unihan_Variants.txt"])["sha256"]):
            raise ValueError("標題索引、原始詞庫或異體資料摘要不符")
        for name in ("metadata.json", "titles.bin", "NOTICE.txt"):
            source["title-context/" + name] = titles / name
    if reranker is not None:
        if masked is None:
            raise ValueError("同音排序需要遮罩模型")
        meta = json.loads((reranker / "metadata.json").read_text())
        weights = reranker / "rank.npz"
        if (meta.get("format") != 1 or meta.get("sha256") != descriptor(weights)["sha256"]
                or meta.get("masked_sha256") != record["converted_sha256"]
                or any(descriptor(source[name])["sha256"] != meta.get("inputs", {}).get(name)
                       for name in ("pumpkin/onnx/slim/laya.one.next.slim.onnx", "sloth-onnx/onnx/model_quantized.onnx",
                                    "context_counts.bin"))):
            raise ValueError("同音排序權重或參照模型摘要不符")
        for name in ("rank.npz", "metadata.json"):
            source["homophone-v1/" + name] = reranker / name
    if technical is not None:
        if reranker is None:
            raise ValueError("軟體語境排序需要同音排序與遮罩模型")
        info = json.loads((technical / "metadata.json").read_text())
        inputs = ("context_counts.bin", "homophone-v1/rank.npz", "masked-context/model.safetensors",
                  "unihan17-variant/Unihan_Variants.txt")
        resources = ("usage.dat", "sector.bin", "rank.npz")
        if (info.get("format") != 1
                or info.get("inputs") != {key: descriptor(source[key])["sha256"] for key in inputs}
                or info.get("files") != {key: descriptor(technical / key)["sha256"] for key in resources}):
            raise ValueError("軟體語境排序權重或參照模型摘要不符")
        for name in (*resources, "metadata.json", "NOTICE.txt"):
            source["technical-v1/" + name] = technical / name
    if reading_context is not None:
        if reranker is None:
            raise ValueError("讀音語境需要同音排序與遮罩模型")
        info = json.loads((reading_context / "metadata.json").read_text())
        inputs = ("g2pw-v2/G2PWModel/g2pw.onnx", "g2pw-v2/G2PWModel/MONOPHONIC_CHARS.txt",
                  "g2pw-v2/G2PWModel/POLYPHONIC_CHARS.txt", "homophone-v1/rank.npz",
                  "masked-context/model.safetensors", "unihan17-variant/Unihan_Variants.txt")
        if (not isinstance(info, dict) or info.get("format") != 1
                or info.get("inputs") != {key: descriptor(source[key])["sha256"] for key in inputs}
                or info.get("usage") != descriptor(reading_context / "usage.json")["sha256"]):
            raise ValueError("讀音語境統計或參照模型摘要不符")
        for name in ("usage.json", "metadata.json"):
            source["reading-v1/" + name] = reading_context / name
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
    parser.add_argument("--compact", action="store_true", help="由 0.8B 模型共用重排及多字搜尋")
    parser.add_argument("--masked", type=Path, help="選用的本機量化遮罩模型目錄")
    parser.add_argument("--titles", type=Path, help="搭配遮罩模型使用的標題索引目錄")
    parser.add_argument("--reranker", type=Path, help="與遮罩模型搭配使用的同音排序資料夾")
    parser.add_argument("--technical", type=Path, help="本機驗證用的軟體語境資料夾，搭配同音排序使用")
    parser.add_argument("--reading-context", type=Path, help="本機驗證用的多音字讀音統計，搭配同音排序使用")
    args = parser.parse_args()
    if args.runtime is not None and args.runtime.name != "UnifyIME-CommitModel-Runtime-arm64.zip":
        parser.error("--runtime 檔名須為 UnifyIME-CommitModel-Runtime-arm64.zip")
    package(args.reference, args.destination, args.runtime, args.compact, args.masked, args.titles, args.reranker,
            args.technical, args.reading_context)
