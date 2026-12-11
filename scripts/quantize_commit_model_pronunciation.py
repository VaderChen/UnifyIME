#!/usr/bin/env python3
"""量化 g2pW ONNX 讀音權重，輸出可重現的來源與轉換摘要。"""
import argparse
from hashlib import file_digest
from importlib.metadata import version
import json
from pathlib import Path

from onnxruntime.quantization import QuantType, quantize_dynamic


def sha256(path):
    with path.open("rb") as contents:
        return file_digest(contents, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path, help="放置 g2pw.onnx 及 quantization.json 的新目錄")
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=False)
    model = args.destination / "g2pw.onnx"
    operators = ["MatMul", "Gather"]
    quantize_dynamic(args.source, model, op_types_to_quantize=operators, per_channel=True,
                     weight_type=QuantType.QInt8, extra_options={"MatMulConstBOnly": True})
    record = {"original_sha256": sha256(args.source), "converted_sha256": sha256(model),
              "original_bytes": args.source.stat().st_size, "converted_bytes": model.stat().st_size,
              "operators": operators, "per_channel": True, "weight": "QInt8",
              "onnx": version("onnx"), "onnxruntime": version("onnxruntime")}
    (args.destination / "quantization.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"{record['original_bytes']:,} → {record['converted_bytes']:,} 位元組")


if __name__ == "__main__":
    main()
