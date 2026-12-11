#!/usr/bin/env python3
"""用固定注音鍵序驗證不同領域的句子，輸出首選、字元錯誤數及耗時。"""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time


ROOT = Path(__file__).resolve().parents[3]
CASE_FILE = ROOT / "src/unifyIME/tests/expanded_sentences.jsonl"


def edit_distance(actual, expected):
    previous = list(range(len(expected) + 1))
    for i, left in enumerate(actual, 1):
        current = [i]
        for j, right in enumerate(expected, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (left != right)))
        previous = current
    return previous[-1]


def replay(cases, cli, temp_dir, incremental):
    data = {"zh": [], "mixed": []}
    for case in cases:
        raw = list(case["raw"]) if incremental else [case["raw"]]
        data[case["mode"]].append({
            "row_id": case["case_id"], "row_keys": [f"raw:{key}" for key in raw] + ["enter"]
        })
    outputs = {}
    elapsed = {}
    for mode, rows in data.items():
        if not rows:
            continue
        path = temp_dir / f"{mode}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        command = "zh-ime-action-batch-replay" if mode == "zh" else "ime-action-batch-replay"
        # 使用隔離家目錄及偏好，重播不受正式詞頻或模型影響。
        env = dict(os.environ, CFFIXED_USER_HOME=str(temp_dir), TMPDIR=str(temp_dir),
                   UNIFYIME_DISABLE_COREML_RANKER="1", UNIFYIME_DISABLE_COREML_LISTWISE_RANKER="1",
                   UNIFYIME_DISABLE_COREML_SENTENCE_RERANKER="1", UNIFYIME_RUNTIME_TRACE_ENABLED="0",
                   UNIFYIME_SELECTION_LOG_ENABLED="0")
        started = time.perf_counter()
        result = subprocess.run([str(cli), command, str(path)], cwd=ROOT, env=env,
                                text=True, capture_output=True, timeout=240)
        elapsed[mode] = time.perf_counter() - started
        if result.returncode:
            raise RuntimeError(result.stderr + result.stdout)
        for line in result.stdout.splitlines():
            payload = json.loads(line)
            identifier = payload["row_id"]
            if identifier in outputs:
                raise ValueError(f"重複輸出：{identifier}")
            outputs[identifier] = payload
    if set(outputs) != {case["case_id"] for case in cases}:
        raise ValueError("輸出案例與鍵序資料不一致")
    return outputs, elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", type=Path, default=Path(os.environ.get("UNIFYIME_CLI_PATH",
                        ROOT / "bin/app/全一輸入法.app/Contents/MacOS/UnifyIME")))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--incremental", action="store_true", help="逐鍵送入")
    parser.add_argument("--compare", type=Path, help="與指定報告比對，退步的案例回傳失敗")
    args = parser.parse_args()
    case_bytes = CASE_FILE.read_bytes()
    cases = [json.loads(line) for line in case_bytes.splitlines() if line]
    case_digest = hashlib.sha256(case_bytes).hexdigest()
    if not cases or len({case["case_id"] for case in cases}) != len(cases):
        raise ValueError("案例資料為空或編號重複")
    with tempfile.TemporaryDirectory(prefix="unifyime-expanded-") as temporary:
        outputs, elapsed = replay(cases, args.cli.resolve(), Path(temporary), args.incremental)

    rows = {}
    domains = collections.defaultdict(collections.Counter)
    splits = collections.defaultdict(collections.Counter)
    for case in cases:
        identifier = case["case_id"]
        output = outputs[identifier]
        if output.get("error") or output.get("has_composition") is not False:
            raise ValueError(f"組字未正常送出：{identifier} {output}")
        expected = case["expected"]
        actual = output["text"]
        edits = edit_distance(actual, expected)
        split = case.get("split", "development")
        for stats in (domains[case["domain"]], splits[split]):
            stats.update(total=1, exact=edits == 0, edits=edits, characters=len(expected))
        rows[identifier] = {"domain": case["domain"], "expected": expected, "actual": actual, "edits": edits}
        if edits:
            print(f"DIFF {identifier} {case['domain']} 期望={expected!r} 實際={actual!r}")
    print(f"TOTAL {len(rows)} EXACT {sum(m['exact'] for m in domains.values())} "
          f"EDITS {sum(m['edits'] for m in domains.values())}")
    summary = {"sha256": case_digest, "incremental": args.incremental, "domains": domains,
               "splits": splits, "elapsed_seconds": elapsed, "rows": rows}
    if args.output:
        args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.compare:
        reference = json.loads(args.compare.read_text(encoding="utf-8"))
        original = reference["rows"]
        if (reference["sha256"] != case_digest or reference["incremental"] != args.incremental
                or rows.keys() != original.keys()):
            raise ValueError("基準的鍵入方式、案例或期望值不同")
        regressions = [key for key, row in rows.items() if row["edits"] > original[key]["edits"]]
        print(f"REGRESSIONS {len(regressions)}", *regressions)
        return 2 if regressions else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
