#!/usr/bin/env python3
"""在同一個原生輸入法程序內驗證切音、候選預覽、還原和下一次組字。"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile


def requests(mode, paced):
    select = "犯" if mode == "right" else "五"
    shift = ["left", "left"] if mode == "right" else ["left"]
    for name, keys in [
        ("一般組字", ["raw:tj3", "raw:z0", "raw:4", "flush", "left", "enter"]),
        ("退格重打", ["raw:tj3z04", "flush", "backspace", "raw:z04", "flush", "enter"]),
        ("候選取消", ["raw:tj3z04", "flush", "left", "down", "down", "esc", "enter"]),
        ("原字保護", ["raw:g/1j65j94", "flush", "enter"]),
        ("獨立讀音", ["raw:5j94", "flush", "enter"]),
        ("已有左詞", ["raw:ru04xu4g4fm06c045tjyk6", "flush", "raw:bp4vu;g4u/42k7542j4", "flush", "enter"]),
        ("無左詞", ["raw:tjyk6", "flush", "enter"]),
        ("明示聲調", ["raw:tj4z04", "flush", "enter"]),
        ("未完成音節", ["raw:tj03h0", "flush", "space", "left", "enter"]),
        ("手動鎖定", ["raw:tj3", "flush", "down", "raw:1", "raw:z04", "flush", "enter"]),
        ("詞內選字", ["raw:tj3z04", "flush", "left", "down", "menu-choice:" + select, "enter"]),
        ("保留後方鎖定", ["raw:tj3z04", "flush", "raw:su3", "flush", "down", "raw:1"] + shift
                         + ["down", "menu-choice:處飯", "end", "enter"]),
        ("保留前方鎖定", ["raw:su3", "flush", "down", "raw:1", "raw:tj3z04", "flush",
                         "down", "menu-choice:處飯", "end", "enter"]),
        ("確認拆音", ["raw:tj3z04", "flush", "down", "menu-choice:吃午飯", "enter"]),
        ("確認原音", ["raw:tj3z04", "flush", "down", "menu-choice:處飯", "enter"]),
    ]:
        row = dict(row_id=name, mode=mode, paced=paced, keys=keys, track_reading="ㄔㄨˇㄈㄢˋ")
        batch = [row]
        if name in ("確認拆音", "確認原音"):
            batch.append(dict(row, row_id="再次組字", keys=["raw:tj3z04", "flush", "enter"]))
        if name == "確認原音":
            # 合回原音後仍可在相同鍵序下手動拆開，改選兩次後新選擇佔優勢。
            for i in (1, 2):
                batch.append(dict(row, row_id=f"改選{i}", keys=["raw:tj3z04", "flush", "down", "menu-choice:吃午飯", "enter"]))
            batch.append(dict(row, row_id="再驗詞頻", keys=["raw:tj3z04", "flush", "enter"]))
        yield batch


def check(batch, results):
    row = batch[0]
    name = row["row_id"]
    assert [r["row_id"] for r in results] == [r["row_id"] for r in batch]
    expected = {"保留後方鎖定": "處飯你", "保留前方鎖定": "你處飯",
                "已有左詞": "建立事權和支出責任相適應的制度", "無左詞": "出資額",
                "原字保護": "聲不拽", "獨立讀音": "拽", "明示聲調": "觸犯", "未完成音節": "吃晚餐",
                "手動鎖定": "處飯", "確認原音": "處飯",
                "詞內選字": "吃午犯" if row["mode"] == "right" else "吃五飯"}.get(name, "吃午飯")
    for query, result in zip(batch, results):
        states = result["states"]
        assert [s["action"] for s in states] == query["keys"]
        for s in states[:-1]:
            assert s["handled"] and s["has_composition"] and not s["committed"], s["action"]
            assert s["visible"] == s["text"] and not s["model_prepared"]
        target = "吃午飯" if query["row_id"].startswith(("改選", "再驗")) else expected
        assert states[-1]["committed"] == target, (target, states[-1]["committed"])
        assert not states[-1]["has_composition"] and not states[-1]["visible"]
    states = results[0]["states"]
    if name in ("一般組字", "退格重打", "候選取消", "詞內選字"):
        s = states[-2]
        assert s["sources"] == ["t", "j3", "z04"] and s["readings"] == ["ㄔ", "ㄨˇ", "ㄈㄢˋ"]
        if name in ("一般組字", "候選取消"):
            assert s["cursor"] == s["utf16_cursor"] == 2 and s["locks"] == 0
    if name == "候選取消":
        assert len(states[4]["text"]) == 3 and states[4]["selected_index"] == 1
        assert states[5]["text"] == "吃午飯" and not states[5]["window_requested"]
    if name in ("保留後方鎖定", "保留前方鎖定"):
        assert states[-4]["text"] == ("吃午飯你" if name == "保留後方鎖定" else "你吃午飯")
        assert states[-3]["locks"] == 2 and states[-3]["text"] == expected
        restored = ["tj3", "z04"]
        assert states[-3]["sources"] == (restored + ["su3"] if name == "保留後方鎖定" else ["su3"] + restored)
    if name == "已有左詞":
        assert states[1]["readings"][-1] == "ㄗㄜˊ" and states[1]["sources"][-1] == "yk6"
    if name == "未完成音節":
        assert states[1]["pending"] == "ㄘㄢ" and states[2]["sources"] == ["t", "j03", "h0"]
    if name in ("詞內選字", "確認拆音", "確認原音", "手動鎖定"):
        assert states[-2]["locks"] and states[-2]["text"] == expected
    if len(batch) > 1:
        after = results[1]["states"][1]
        assert after["sources"] == (["tj3", "z04"] if name == "確認原音" else ["t", "j3", "z04"])
        assert after["learned"].get(expected, 0) == states[0]["learned"].get(expected, 0) + 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", type=Path, required=True, help="native_event_smoke.py 建置的 UnifyIMEIsolated")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    cli = args.cli.resolve()
    if cli.name != "UnifyIMEIsolated" or not cli.is_file():
        parser.error("找不到原生測試探針")
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    # 探針的資料夾在建置時決定。每組另開程序，只允許寫入這次的測試目錄。
    profile = ('(version 1)(allow default)(deny network*)(deny file-write* (subpath "/"))'
               '(allow file-write* (subpath ' + json.dumps(str(out), ensure_ascii=False) + '))')
    command = ["/usr/bin/sandbox-exec", "-p", profile, str(cli), "audit-native"]
    total = failed = 0
    with (out / "events.jsonl").open("w") as log:
        for mode in ("left", "right", "both"):
            for paced in (False, True):
                for batch in requests(mode, paced):
                    total += 1
                    with tempfile.TemporaryDirectory(dir=out) as home:
                        env = dict(os.environ, HOME=home, CFFIXED_USER_HOME=home, TMPDIR=home,
                                   UNIFYIME_DISABLE_COMMIT_MODEL="1", UNIFYIME_SELECTION_LOG_ENABLED="0",
                                   UNIFYIME_RUNTIME_TRACE_ENABLED="0", UNIFYIME_DISABLE_COREML_RANKER="1",
                                   UNIFYIME_DISABLE_COREML_LISTWISE_RANKER="1")
                        data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in batch)
                        proc = subprocess.run(command, input=data, text=True, capture_output=True,
                                              timeout=60, check=True, env=env)
                    results = list(map(json.loads, proc.stdout.splitlines()))
                    print(json.dumps([batch, results], ensure_ascii=False), file=log, flush=True)
                    try:
                        check(batch, results)
                    except AssertionError as error:
                        failed += 1
                        print("失敗", batch[0]["row_id"], mode, paced, error, flush=True)
    print(f"音節切分驗證通過 {total - failed}/{total} 組")
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
