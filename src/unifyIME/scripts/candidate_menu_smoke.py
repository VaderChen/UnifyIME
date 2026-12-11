#!/usr/bin/env python3
"""從原生 IMK 探針量測同讀音常用字詞在候選窗的名次。"""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

CASES = Path(__file__).resolve().parents[1] / "tests/candidate_menu_cases.jsonl"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", required=True, type=Path, help="native_event_smoke.py 建立的 UnifyIMEIsolated")
    parser.add_argument("--workspace", type=Path, default=CASES.parents[3],
                        help="相同版本的詞庫來源根目錄")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    fixture = CASES.read_bytes()
    cases = [json.loads(line) for line in fixture.splitlines()]
    queries = [dict(row_id=c["id"], mode="left", keys=["raw:" + c["raw"], "down"]) for c in cases]
    env = dict(os.environ, UNIFYIME_DISABLE_COREML_RANKER="1", UNIFYIME_DISABLE_COREML_LISTWISE_RANKER="1",
               UNIFYIME_DISABLE_COREML_SENTENCE_RERANKER="1", UNIFYIME_SELECTION_LOG_ENABLED="0",
               UNIFYIME_RUNTIME_TRACE_ENABLED="0")
    started = time.perf_counter()
    run = subprocess.run([str(args.cli.resolve()), "audit-native"], check=True, env=env, cwd=args.workspace,
                         input="".join(json.dumps(q) + "\n" for q in queries), capture_output=True, text=True, timeout=180)
    elapsed = time.perf_counter() - started
    outputs = {v["row_id"]: v["states"][-1] for v in map(json.loads, run.stdout.splitlines())}
    if len(cases) != len(outputs):
        raise ValueError("候選窗輸出數量與案例不符")

    groups = defaultdict(list)
    rows = {}
    for case in cases:
        identifier = case["id"]
        value = outputs[identifier]
        if not value["window_requested"] or "".join(value["readings"]) != case["reading"]:
            raise ValueError(f"{identifier} 尚未以固定讀音開啟選單")
        menu = value["candidates"]
        positions = [menu.index(word) + 1 if word in menu else None for word in case["common"]]
        groups[case["kind"]].extend(positions)
        rows[identifier] = {"common": case["common"], "ranks": positions, "candidates": menu}

    summary = {}
    for kind, ranks in groups.items():
        first_page = sum(rank is not None and rank <= 7 for rank in ranks)
        reciprocal = sum(1 / rank for rank in ranks if rank is not None) / len(ranks)
        summary[kind] = {"first_page":first_page, "total":len(ranks), "mean_reciprocal_rank":reciprocal}
        print(f"{kind} 首頁 {first_page}/{len(ranks)}，平均倒數名次 {reciprocal:.3f}")
    report = {"source_sha256":hashlib.sha256(fixture).hexdigest(), "elapsed_seconds":elapsed,
              "groups":summary, "rows":rows}
    if args.output:
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    if args.compare:
        baseline = json.loads(args.compare.read_text())
        if report["source_sha256"] != baseline["source_sha256"]:
            raise ValueError("候選選單的比較基準使用不同案例")
        print("首頁常用候選差異", {kind: result["first_page"] - baseline["groups"][kind]["first_page"]
                                for kind, result in summary.items()})
        if any(result["first_page"] < baseline["groups"][kind]["first_page"] for kind, result in summary.items()):
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
