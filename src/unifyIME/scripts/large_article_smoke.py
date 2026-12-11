#!/usr/bin/env python3
"""分層重播本機文章語料，保存固定鍵序、覆蓋率與逐句差異。"""
import argparse
from collections import Counter
import fcntl
import hashlib
from itertools import zip_longest
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

from expanded_sentence_smoke import edit_distance

HAN = re.compile(r"[\u3400-\u9fff]")
PASSAGE = re.compile(r"[\u3400-\u9fff，。！？；：、（）「」『』《》…]+")
ROOT = Path(__file__).resolve().parents[3]
TARGET_HAN_PER_DOMAIN = 10_100
SOURCE_OVERLAP_LENGTH = 12
TREEBANK_ROOT = ROOT / "data/lexicon-import/20261201-ranking"


def han_windows(text):
    normalized = "".join(HAN.findall(text))
    return (normalized[i:i+SOURCE_OVERLAP_LENGTH] for i in range(len(normalized)-SOURCE_OVERLAP_LENGTH+1))


def treebank_texts(path):
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream):
            if line.startswith("# text = "):
                yield str(line_number), line[9:].rstrip("\r\n")


def passages(path, domain, records, known_windows=()):
    source = str(path.relative_to(ROOT))
    seen = set()
    entries = []
    for identifier, text in records:
        for part, passage in enumerate(PASSAGE.findall(text)):
            count = len(HAN.findall(passage))
            if not 12 <= count <= 90 or passage in seen or any(piece in known_windows for piece in han_windows(passage)):
                continue
            seen.add(passage)
            entries.append({"source": source, "domain": domain, "id": f"{domain}/{identifier}/{part}",
                            "text": passage, "han": count})
    return sorted(entries, key=lambda row: hashlib.sha256(row["text"].encode()).digest())


def heldout_news():
    # 正式產品的上下文統計使用同版本的訓練集，重播採另一份保留資料。
    train = TREEBANK_ROOT / "zh_gsd-ud-train.conllu"
    test = TREEBANK_ROOT / "zh_gsd-ud-test.conllu"
    known = {window for _, text in treebank_texts(train) for window in han_windows(text)}
    return passages(test, "UD 保留集百科", treebank_texts(test), known)


def corpus():
    yield heldout_news()
    wiki = ROOT / "data/web_corpus/wiki_zh_hant_sentences.txt"
    mixed = ROOT / "artifacts/corpora/open_mixed_articles_v2/sentences.jsonl"
    yield passages(wiki, "本機繁中文本庫", ((str(i), s) for i, s in enumerate(wiki.read_text().splitlines())))
    yield passages(mixed, "技術與產品文件的繁中段落",
                   ((r["sentence_id"], r["text"]) for r in map(json.loads, mixed.read_text().splitlines())))


def compare_replays(current_path, baseline_path):
    comparison = Counter(improved=0, worsened=0, same_edits=0, newly_exact=0, no_longer_exact=0)
    with current_path.open() as current, baseline_path.open() as baseline:
        for new_line, old_line in zip_longest(current, baseline):
            if new_line is None or old_line is None:
                raise ValueError("兩次重播的段落數不一致")
            new, old = json.loads(new_line), json.loads(old_line)
            if new["id"] != old["id"] or new["expected"] != old["expected"]:
                raise ValueError(f"兩次重播的段落順序或原文不一致：{new['id']}")
            comparison["improved"] += new["edits"] < old["edits"]
            comparison["worsened"] += new["edits"] > old["edits"]
            comparison["same_edits"] += new["edits"] == old["edits"]
            comparison["newly_exact"] += new["edits"] == 0 < old["edits"]
            comparison["no_longer_exact"] += old["edits"] == 0 < new["edits"]
    return comparison


def encoded_rows(rows):
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def atomic_write(path, value, scratch):
    staging = scratch / "checkpoint.tmp"
    staging.write_text(value, encoding="utf-8")
    staging.replace(path)


def runtime_digest(cli, env):
    settings = {key: value for key, value in env.items()
                if key.startswith(("UNIFYIME_EXPERIMENTAL_", "UNIFYIME_COMMIT_MODEL_"))
                and key != "UNIFYIME_EXPERIMENTAL_PROBE_AUDIT"}
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    def add_file(path):
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(2**20), b""):
                digest.update(chunk)

    add_file(cli)
    for key, value in sorted(settings.items()):
        path = Path(value)
        if path.is_absolute() and path.is_file():
            digest.update(key.encode())
            add_file(path)
    return digest.hexdigest()


def verified_prefix(path, rows):
    recorded = list(map(json.loads, path.read_text(encoding="utf-8").splitlines()))
    if len(recorded) > len(rows):
        raise ValueError("已保存段落超過固定鍵序筆數")
    for reference, item in zip(rows, recorded):
        if item["id"] != reference["id"] or item["expected"] != reference["text"]:
            raise ValueError(f"續跑段落識別或原文不一致：{reference['id']}")
        if item["edits"] != edit_distance(item["actual"], reference["text"]):
            raise ValueError(f"續跑段落的編輯距離不一致：{reference['id']}")
    return recorded


def domains_for(rows, results):
    stats = {}
    for reference, result in zip(rows, results):
        edits = result["edits"]
        stats.setdefault(reference["domain"], Counter()).update(
            han=reference["han"], characters=len(reference["text"]), passages=1, exact=edits == 0, edits=edits)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--keys", type=Path, help="重用已凍結的鍵序")
    parser.add_argument("--baseline", type=Path, metavar="報告目錄", help="與使用同一份鍵序的先前重播比較")
    parser.add_argument("--batch-size", type=int, default=100, metavar="段數",
                        help="每個輸入引擎程序重播的段數，預設 100。")
    parser.add_argument("--resume", action="store_true", help="核對已保存的段落後，從下一段繼續固定鍵序重播。")
    parser.add_argument("--require-commit-model", action="store_true", help="每批須有正式提交模型回覆，並記錄模型耗時。")
    parser.add_argument("--minimum-exact", type=int, metavar="百分比",
                        help="整段逐字完全一致的最低百分比。未達門檻時保留報告並回傳失敗。")
    args = parser.parse_args()
    if args.minimum_exact is not None and not 0 <= args.minimum_exact <= 100:
        parser.error("--minimum-exact 必須介於 0 與 100")
    if args.batch_size <= 0:
        parser.error("--batch-size 必須大於 0")
    if args.resume and args.keys is None:
        parser.error("--resume 必須同時指定原本的 --keys")
    if args.baseline and args.baseline.resolve() == args.output.resolve():
        parser.error("--baseline 和 --output 必須是不同的目錄")
    cli = args.cli.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".replay.lock").open("a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("同一個輸出目錄已有重播程序")
        return replay(args, cli)


def replay(args, cli):
    started = time.monotonic()
    model_batches = []
    with tempfile.TemporaryDirectory(dir=args.output) as temporary:
        scratch = Path(temporary)
        env = dict(os.environ, CFFIXED_USER_HOME=temporary, UNIFYIME_SELECTION_LOG_ENABLED="0",
                   UNIFYIME_RUNTIME_TRACE_ENABLED="0", UNIFYIME_DISABLE_COREML_RANKER="1",
                   UNIFYIME_DISABLE_COREML_LISTWISE_RANKER="1", UNIFYIME_DISABLE_COREML_SENTENCE_RERANKER="1")

        def run(command, input_path):
            result = subprocess.run([cli, command, input_path], env=env, cwd=ROOT,
                                    capture_output=True, text=True, timeout=600)
            if result.returncode:
                detail = result.stderr.strip() or "重播程序未提供錯誤訊息"
                raise RuntimeError(f"{command} 結束碼 {result.returncode}\n{detail}")
            if command == "zh-ime-action-batch-replay" and args.require_commit_model:
                replies = re.findall(r"^commit_model: responses=(\d+)/(\d+)$", result.stderr, re.MULTILINE)
                timings = re.findall(r"^commit_model: timings=(\{.*\})$", result.stderr, re.MULTILINE)
                decisions = re.findall(r"^commit_model: decisions=(\{.*\})$", result.stderr, re.MULTILINE)
                if (len(replies) != 1 or len(timings) != 1 or len(decisions) != 1
                        or not 0 < int(replies[0][0]) <= int(replies[0][1])):
                    raise RuntimeError("提交模型未完成本批重播。\n" + result.stderr)
                model_batches.append({"replies": int(replies[0][0]), "requests": int(replies[0][1]),
                                      "timings": json.loads(timings[0]), "decisions": json.loads(decisions[0])})
            return list(map(json.loads, result.stdout.splitlines()))

        if args.keys:
            rows = list(map(json.loads, args.keys.read_text().splitlines()))
        else:
            rows = []
            seen = set()
            skipped = Counter()
            for entries in corpus():
                count = 0
                for start in range(0, len(entries), 200):
                    batch = entries[start:start + 200]
                    source = scratch / "text.txt"
                    source.write_text("".join(r["text"] + "\n" for r in batch))
                    mapped = run("zh-build-raw-input-batch", source)
                    if [result["sentence"] for result in mapped] != [row["text"] for row in batch]:
                        raise ValueError("反查結果與輸入不一致")
                    for row, result in zip(batch, mapped):
                        if not result.get("resolved"):
                            skipped[row["domain"]] += 1
                            continue
                        if row["text"] in seen:
                            continue
                        seen.add(row["text"])
                        row["row_keys"] = result["row_keys"]
                        rows.append(row)
                        count += row["han"]
                        if count >= TARGET_HAN_PER_DOMAIN:
                            break
                    if count >= TARGET_HAN_PER_DOMAIN:
                        break
                if count < TARGET_HAN_PER_DOMAIN:
                    raise ValueError(f"語料不足：{count}")
            (args.output / "mapping-gaps.json").write_text(json.dumps(skipped, ensure_ascii=False))
        if len({row["id"] for row in rows}) != len(rows):
            raise ValueError("測試段落的 ID 重複")
        for row in rows:
            han_count = len(HAN.findall(row["text"]))
            if han_count != row["han"] or not row["row_keys"]:
                raise ValueError(f"字數或鍵序無效：{row['id']}")
        if sum(row["han"] for row in rows) <= 30_000:
            raise ValueError("固定測試集必須超過三萬個漢字")

        keys_path = args.output / "keys.jsonl"
        results_path = args.output / "results.jsonl"
        progress = args.output / "progress.json"
        keys_data = encoded_rows(rows)
        keys_digest = hashlib.sha256(keys_data.encode()).hexdigest()
        identity = runtime_digest(cli, env)
        completed = []
        prior_seconds = 0.0
        batch_sizes = []
        if args.resume:
            if not keys_path.is_file() or not results_path.is_file():
                raise ValueError("找不到原先的鍵序及重播結果")
            if hashlib.sha256(keys_path.read_bytes()).hexdigest() != keys_digest:
                raise ValueError("續跑的固定鍵序與原先不同")
            completed = verified_prefix(results_path, rows)
            prior_seconds = None if completed else 0.0
            if progress.exists():
                checkpoint = json.loads(progress.read_text(encoding="utf-8"))
                if checkpoint["keys_sha256"] != keys_digest or checkpoint["runtime_sha256"] != identity:
                    raise ValueError("續跑引擎或環境設定與原先不同")
                if checkpoint["passages"] > len(completed):
                    raise ValueError("重播進度的段落數超過實際結果")
                if checkpoint["passages"] == len(completed):
                    prior_seconds = checkpoint["seconds"]
                batch_sizes = checkpoint["batch_sizes"]
                model_batches = checkpoint.get("commit_model_batches", [])
            if args.require_commit_model and completed and (not model_batches or checkpoint["passages"] != len(completed)):
                raise ValueError("原先的重播缺少已完成段落的提交模型回覆紀錄")
        else:
            atomic_write(keys_path, keys_data, scratch)
        baseline = None
        if args.baseline:
            baseline = json.loads((args.baseline / "summary.json").read_text())
            baseline_digest = baseline.get("keys_sha256")
            if baseline_digest is None:
                baseline_digest = hashlib.sha256((args.baseline / "keys.jsonl").read_bytes()).hexdigest()
            if baseline_digest != keys_digest:
                raise ValueError("基準報告使用了不同的固定鍵序")
        initial = len(completed)
        if not args.resume:
            atomic_write(results_path, "", scratch)
            progress.unlink(missing_ok=True)
            (args.output / "summary.json").unlink(missing_ok=True)
        if initial < len(rows) and args.batch_size not in batch_sizes:
            batch_sizes.append(args.batch_size)
        for start in range(initial, len(rows), args.batch_size):
            batch = rows[start:start + args.batch_size]
            path = scratch / "replay.jsonl"
            path.write_text(encoded_rows({"row_id": row["id"], "row_keys": row["row_keys"]} for row in batch), encoding="utf-8")
            replies = run("zh-ime-action-batch-replay", path)
            actual = {row["row_id"]: row for row in replies}
            if len(replies) != len(batch) or actual.keys() != {row["id"] for row in batch}:
                raise ValueError(f"重播回傳的段落識別有誤，批次起點：{start}")
            batch_results = []
            for row in batch:
                value = actual[row["id"]]
                if value.get("error") or value.get("has_composition") is not False:
                    raise ValueError(value)
                edits = edit_distance(value["text"], row["text"])
                batch_results.append({"id": row["id"], "expected": row["text"], "actual": value["text"], "edits": edits})
            completed.extend(batch_results)
            atomic_write(results_path, encoded_rows(completed), scratch)
            active = time.monotonic() - started
            checkpoint = {"keys_sha256": keys_digest, "runtime_sha256": identity, "passages": len(completed),
                          "seconds": prior_seconds + active if prior_seconds is not None else None,
                          "batch_sizes": batch_sizes}
            if args.require_commit_model:
                checkpoint["commit_model_batches"] = model_batches
            atomic_write(progress, json.dumps(checkpoint, ensure_ascii=False, indent=2), scratch)
            print(f"已重播 {len(completed)}/{len(rows)} 段", flush=True)
        stats = domains_for(rows, completed)
        totals = Counter()
        for values in stats.values():
            totals.update(values)
        elapsed = time.monotonic() - started
        report = {
            "domains": stats,
            "totals": totals,
            "exact_passage_rate": totals["exact"] / totals["passages"],
            "keys_sha256": keys_digest,
            "batch_size": args.batch_size,
            "seconds": prior_seconds + elapsed if prior_seconds is not None else None,
        }
        if args.require_commit_model:
            report["commit_model_batches"] = model_batches
        if args.resume:
            report["resume"] = {"prior_passages": initial, "current_seconds": elapsed,
                                "batch_sizes": batch_sizes, "prior_timing_available": prior_seconds is not None}
        if args.minimum_exact is not None:
            report["minimum_exact_percent"] = args.minimum_exact
            report["passed"] = 100 * totals["exact"] >= args.minimum_exact * totals["passages"]
        if baseline is not None:
            delta = compare_replays(results_path, args.baseline / "results.jsonl")
            report["comparison"] = dict(delta)
            if report["seconds"] is not None and baseline.get("batch_size") == args.batch_size and baseline.get("seconds") is not None:
                report["comparison"]["baseline_seconds"] = baseline["seconds"]
        atomic_write(args.output / "summary.json", json.dumps(report, ensure_ascii=False, indent=2), scratch)
        print(json.dumps(report, ensure_ascii=False))
        return 0 if report.get("passed", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
