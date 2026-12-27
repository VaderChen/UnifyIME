#!/usr/bin/env python3
"""編譯隔離原生探針，驗證 IMK 事件、提交、游標與長混打；不安裝輸入法。"""
import argparse
import web_mixed_article_smoke as article
import platform
import tempfile
import uuid
from pathlib import Path
import json
import subprocess

ROOT = Path(__file__).resolve().parents[3]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output-dir", type=Path)
parser.add_argument("--strategy-only", action="store_true", help="只執行隔離策略驗證")
parser.add_argument("--release", action="store_true", help="使用正式版 Swift 最佳化驗證原生事件")
parser.add_argument("--model-app", type=Path, help="用指定正式 app 的本機模型執行環境追加原生提交驗證")
parser.add_argument("--model-assets", type=Path, help="包含已驗證模型資料的根目錄")
options = parser.parse_args()
if bool(options.model_app) != bool(options.model_assets):
    parser.error("--model-app 與 --model-assets 須同時指定")
if options.model_app:
    manifest_file = options.model_app / "Contents/Resources/CommitModel/asset-manifest.json"
    identity = json.loads(manifest_file.read_text())["assetID"]
    if (options.model_assets / identity / ".verified").read_text() != identity:
        parser.error("找不到正式 app 對應的已驗證模型")
artifact_root = ROOT / "artifacts" / "native-event-smoke"
artifact_root.mkdir(parents=True, exist_ok=True)
OUT = (options.output_dir or Path(tempfile.mkdtemp(prefix="run-", dir=artifact_root))).resolve()
OUT.mkdir(parents=True, exist_ok=True)
suite = "local.unifyime.native-smoke." + uuid.uuid4().hex
SRC = ROOT / 'src/unifyIME/Sources'
COPIES = OUT / 'isolated-sources'
COPIES.mkdir(exist_ok=True)
if options.model_assets:
    isolated_home = OUT / 'isolated-data'
    isolated_home.mkdir(exist_ok=True)
    (isolated_home / 'CommitModel').symlink_to(options.model_assets.resolve(), target_is_directory=True)

injected = r'''
    static func auditNative() {
        _ = NSApplication.shared
        NSApp.setActivationPolicy(.accessory)
        while let line = readLine() {
            do {
                let row = try JSONSerialization.jsonObject(with: Data(line.utf8)) as! [String: Any]
                currentCandidateCursorAlignment = CandidateCursorAlignment(rawValue: row["mode"] as? String ?? "left") ?? .left
                shiftLanguageToggleMode = ShiftLanguageToggleMode(rawValue: row["toggle_mode"] as? String ?? "disabled") ?? .disabled
                shiftEnglishInputActive = false
                let previousDelay = ModelPreviewDelay.milliseconds
                if let delay = row["preview_ms"] as? Int { ModelPreviewDelay.milliseconds = delay }
                defer {
                    if row["preview_ms"] != nil { ModelPreviewDelay.milliseconds = previousDelay }
                }
                let client = NativeProbeClient()
                let ctl = SessionCtl(server: nil, delegate: nil, client: nil)!
                if let left = row["left"] as? String {
                    IMEUIController.shared.activate(client: client, selectionHandler: ctl)
                    ctl.recentText.append(left)
                }
                defer { IMEUIController.shared.deactivate() }
                var states: [[String: Any]] = []
                var chosenText = ""
                func state(_ action: String, _ handled: Bool) -> [String: Any] {
                    let snap = ctl.snapshot()
                    let tracked = row["track_reading"] as? String
                    let learned = tracked.map { UserFrequencyStore.frequencyMap(languageID: "zh-Hant", reading: $0) } ?? [:]
                    let vocab = row["track_vocabulary"] as? Bool == true ? try? PersonalVocabularyStore.read() : nil
                    let vocabularyRange = ctl.vocabularySelectionRange.map { [$0.lowerBound, $0.upperBound] } ?? []
                    let lexicon = SessionCtl.traditionalChineseProvider.lexicon
                    let availablePhrases = vocab?.entries.filter { entry in
                        lexicon.compositionCandidates(reading: entry.reading, syllableCount: entry.syllables.count).contains(entry.surface)
                    }.map(\.surface) ?? []
                    return ["action": action, "handled": handled, "english": shiftEnglishInputActive, "text": snap.markedText, "visible": client.visibleText,
                        "committed": client.inserted.joined(), "has_composition": ctl.hasComposition,
                        "readings": ctl.allReadings, "pending": ctl.currentReading,
                        "cursor": ctl.currentCompositionCursorIndex(), "utf16_cursor": snap.cursorLocation,
                        "chosen": chosenText, "candidate_mode": ctl.candidateMode, "window_requested": ctl.basicCandidateWindowRequested,
                        "selected_index": snap.selectedCandidateIndex, "locks": ctl.explicitLockedKeys.count,
                        "learned": learned, "vocab_range": vocabularyRange,
                        "vocab_revision": vocab?.revision ?? 0, "vocab_terms": vocab?.entries.map(\.surface) ?? [],
                        "vocab_live": availablePhrases,
                        "sources": ctl.unifiedState().sourceInputs,
                        "model_requested": ctl.preparedCommitModel != nil,
                        "model_prepared": ctl.preparedCommitModel?.answer(until: .now()) != nil,
                        "candidates": snap.candidateEntries.map(\.text)]
                }
                func key(_ code: UInt16, _ chars: String = "", _ flags: NSEvent.ModifierFlags = [], repeats: Bool = false) -> Bool {
                    let event = NSEvent.keyEvent(with: .keyDown, location: .zero, modifierFlags: flags,
                        timestamp: ProcessInfo.processInfo.systemUptime, windowNumber: 0, context: nil,
                        characters: chars, charactersIgnoringModifiers: chars, isARepeat: repeats, keyCode: code)!
                    return ctl.handle(event, client: client)
                }
                for action in row["keys"] as! [String] {
                    let started = ProcessInfo.processInfo.systemUptime
                    var handled = true
                    if action.hasPrefix("flags:") {
                        let parts = action.split(separator: ":", omittingEmptySubsequences: false)
                        let names: [String: NSEvent.ModifierFlags] = ["shift": .shift, "alt": .option, "cmd": .command, "ctrl": .control, "caps": .capsLock, "fn": .function]
                        let flags = parts[2].split(separator: "+").reduce(NSEvent.ModifierFlags()) { $0.union(names[String($1)] ?? []) }
                        let event = NSEvent.keyEvent(with: .flagsChanged, location: .zero, modifierFlags: flags,
                            timestamp: ProcessInfo.processInfo.systemUptime, windowNumber: 0, context: nil,
                            characters: "", charactersIgnoringModifiers: "", isARepeat: false, keyCode: UInt16(parts[1])!)!
                        handled = ctl.handle(event, client: client)
                    } else if action.hasPrefix("raw:") {
                        for c in action.dropFirst(4) {
                            handled = key(0, String(c))
                            if row["paced"] as? Bool == true { ctl.flushPendingRawReplay(); ctl.flushPendingMerge() }
                        }
                    } else if action == "repeat-two" { handled = key(0, "2", repeats: true)
                    } else if action.hasPrefix("caps-shift:") { handled = key(0, String(action.dropFirst(11)), [.capsLock, .shift])
                    } else if action.hasPrefix("shortcut:") { handled = key(0, String(action.dropFirst(9)), .command)
                    } else if action.hasPrefix("caps:") { handled = key(0, String(action.dropFirst(5)), .capsLock)
                    } else if action == "shift-left" { handled = key(123, "", [.shift, .function])
                    } else if action == "command-shift-left" {
                        handled = ctl.didCommand(by: #selector(NSResponder.moveLeftAndModifySelection(_:)), client: client)
                    } else if action == "shift-home" { handled = key(115, "", [.shift, .function])
                    } else if action == "shift-end" { handled = key(119, "", [.shift, .function])
                    } else if action.hasPrefix("shift:") { handled = key(0, String(action.dropFirst(6)), .shift)
                    } else if action == "flush" { ctl.flushPendingRawReplay(); ctl.flushPendingMerge()
                    } else if action.hasPrefix("menu-choice:") {
                        let text = String(action.dropFirst(12))
                        if let index = ctl.snapshot().candidateEntries.firstIndex(where: { $0.text == text }) {
                            for _ in 0..<(index / candidatePageSize) { _ = key(121) }
                            handled = key(0, String(index % candidatePageSize + 1))
                        } else { handled = false }
                    } else if action == "choose-alternative" {
                        let entries = ctl.snapshot().candidateEntries
                        if let index = entries.indices.dropFirst().first(where: {
                            !entries[$0].isBopomofoLiteral && entries[$0].replacementReadings == nil && entries[$0].text != entries[0].text
                        }) {
                            chosenText = entries[index].text
                            handled = ctl.applyCandidateSelection(index: index, advance: false) != .failed
                        } else { handled = false }
                    } else if action == "commit" { ctl.commitComposition(client)
                    } else if action == "deactivate" { ctl.deactivateServer(client)
                    } else if action == "command-enter" { handled = ctl.didCommand(by: #selector(NSResponder.insertNewline(_:)), client: client)
                    } else if action == "command-esc" { handled = ctl.didCommand(by: #selector(NSResponder.cancelOperation(_:)), client: client)
                    } else if action == "shift-tab" { handled = key(48, "", .shift)
                    } else if action == "command-tab" { handled = ctl.didCommand(by: #selector(NSResponder.insertTab(_:)), client: client)
                    } else if action == "command-page-up" { handled = ctl.didCommand(by: #selector(NSResponder.pageUp(_:)), client: client)
                    } else if action == "wait" { RunLoop.current.run(until: Date().addingTimeInterval(0.55))
                    } else if action == "turn" { RunLoop.current.run(until: Date().addingTimeInterval(0.02))
                    } else if action == "wait-preview" {
                        RunLoop.current.run(until: Date().addingTimeInterval(1.65))
                    } else if action == "wait-model" {
                        let deadline = Date().addingTimeInterval(45)
                        while ctl.preparedCommitModel?.answer(until: .now()) == nil && Date() < deadline {
                            RunLoop.current.run(until: Date().addingTimeInterval(0.025))
                        }
                    } else {
                        let codes: [String: UInt16] = ["left":123,"right":124,"home":115,"end":119,"down":125,"up":126,"tab":48,"page-down":121,"esc":53,"enter":36,"space":49,"backspace":51,"delete":117]
                        if let code = codes[action] { handled = key(code) }
                    }
                    let elapsed = (ProcessInfo.processInfo.systemUptime - started) * 1000
                    var snapshot = state(action, handled)
                    snapshot["handler_ms"] = elapsed
                    states.append(snapshot)
                }
                ctl.pendingRawReplayWorkItem?.cancel()
                ctl.pendingMergeWorkItem?.cancel()
                let result: [String: Any] = ["row_id": row["row_id"] ?? "", "states":states]
                print(String(data: try JSONSerialization.data(withJSONObject: result, options: [.sortedKeys]), encoding: .utf8)!)
                fflush(stdout)
            } catch { fputs("audit error: \(error)\n", stderr); exit(2) }
        }
    }
'''

files = []
for folder in [SRC, ROOT/'src/phoneticIME/Sources', ROOT/'src/englishIME/Sources']:
    for path in sorted(folder.rglob('*.swift')):
        text = path.read_text()
        if path == SRC/'main.swift':
            needle = 'final class SessionCtl: IMKInputController, CandidateSelectionHandler {'
            assert needle in text
            text = text.replace(needle, needle + injected, 1)
        elif path == SRC/'App/AppEntry.swift':
            text = text.replace('func runUnifyIMEAppEntry() {', 'func runUnifyIMEAppEntry() {\n    if CommandLine.arguments.contains("audit-native") { SessionCtl.auditNative(); return }\n    if CommandLine.arguments.contains("audit-strategy") { CompositionStrategyProbe.run(); return }', 1)
        elif path == SRC/'App/RuntimeSupport.swift':
            needle = 'FileManager.default.homeDirectoryForCurrentUser\n    .appendingPathComponent("Library/Application Support/UnifyIME", isDirectory: true)'
            assert needle in text
            text = text.replace(needle, 'URL(fileURLWithPath: '+json.dumps(str(OUT/'isolated-data'))+', isDirectory: true)')
            text = text.replace('Bundle.main.bundleIdentifier ?? "com.vader.inputmethod.UnifyIME"', json.dumps(suite))
        elif path.name == 'CommitModel.swift' and options.model_app:
            bundle = 'Bundle(url: URL(fileURLWithPath: '+json.dumps(str(options.model_app.resolve()), ensure_ascii=False)+'))!'
            text = text.replace('Bundle.main.', bundle + '.')
        # 隔離分散式 UI 通知，避免影響現用輸入法的 helper。
        text = text.replace('com.vader.unifyime.state', 'local.unifyime.audit.state')
        text = text.replace('com.vader.unifyime.caretMode', 'local.unifyime.audit.caretMode')
        dest = COPIES/path.name
        dest.write_text(text)
        files.append(str(dest))
client = (ROOT/'src/unifyIME/tests/NativeProbeClient.swift').read_text()
(COPIES/'Client.swift').write_text(client)
files.append(str(COPIES/'Client.swift'))
strategy = ROOT/'src/unifyIME/tests/CompositionStrategyProbe.swift'
(COPIES/strategy.name).write_text(strategy.read_text())
files.append(str(COPIES/strategy.name))
args = ['swiftc','-D','UNIFYIME_CLI','-parse-as-library','-module-name','UnifyIMEIsolated','-target',f'{platform.machine()}-apple-macos13.0']
if options.release:
    args += ['-O', '-whole-module-optimization']
for name in ['AppKit','Carbon','CoreML','InputMethodKit','WebKit']:
    args += ['-framework',name]
with (OUT/'isolated-build.log').open('w') as log:
    result = subprocess.run(args + files + ['-o',str(OUT/'UnifyIMEIsolated')], stdout=log, stderr=subprocess.STDOUT)
print('isolated build:', result.returncode)
if result.returncode:
    print((OUT/'isolated-build.log').read_text())
if result.returncode:
    raise SystemExit(result.returncode)

from pathlib import Path
import subprocess
import json
import os

env=dict(os.environ,UNIFYIME_DISABLE_COREML_RANKER='1',UNIFYIME_DISABLE_COREML_LISTWISE_RANKER='1',UNIFYIME_RUNTIME_TRACE_ENABLED='0',UNIFYIME_SELECTION_LOG_ENABLED='0')
if not options.strategy_only:
    subprocess.run(['python3', str(ROOT/'src/unifyIME/scripts/candidate_menu_smoke.py'),
        '--cli', str(OUT/'UnifyIMEIsolated'), '--output', str(OUT/'candidate-menu.json')], cwd=ROOT, check=True)
strategy_result = subprocess.run([str(OUT/'UnifyIMEIsolated'), 'audit-strategy'], env=env, text=True, capture_output=True, timeout=120)
(OUT/'strategy.log').write_text(strategy_result.stdout + strategy_result.stderr)
assert strategy_result.returncode == 0, (strategy_result.stdout, strategy_result.stderr)
print(strategy_result.stdout.strip())
if options.strategy_only:
    raise SystemExit(0)
rows=[]
for mode in ['left','right','both']:
    for paced in [False, True]:
        for cursor in range(3):
            keys=['raw:su3cl3','flush','home']+['right']*cursor
            keys += ['raw:su3','flush','backspace','esc','end','enter']
            rows.append({'row_id':f'edit-{mode}-{paced}-{cursor}','mode':mode,'paced':paced,'keys':keys,'cursor':cursor})
        for raw,expected in [('wu0fu4verygood','天氣 very good'),('verygood','very good')]:
            for end in ['enter','deactivate','commit','command-enter']:
                rows.append({'row_id':f'commit-{mode}-{paced}-{raw}-{end}','mode':mode,'paced':paced,'keys':['raw:'+raw,end], 'expected':expected})
for mode in ['left','right','both']:
    rows.append({'row_id':f'caps-{mode}','mode':mode,'keys':['raw:su3cl3','flush','caps:A'],'expected':'你好a'})
rows += [
    {'row_id':'length-limit','keys':['raw:'+'wu0fu4'*19+'very','flush','raw:good','flush','enter'],'expected':'天氣'*19+' very good'},
    {'row_id':'wait-then-enter','keys':['raw:wu0fu4verygood','wait','enter'],'expected':'天氣 very good'},
]
for mode in ['left', 'right', 'both']:
    for action, expected in [('caps:A', '天氣 very gooda'), ('caps-shift:A', '天氣 very good'),
                             ('shift:A', '天氣 very goodA'), ('shortcut:a', '天氣 very good')]:
        rows.append(dict(row_id=f'passthrough-{mode}-{action}', mode=mode,
                         keys=['raw:wu0fu4verygood', action], expected=expected))
    rows.append(dict(row_id=f'home-immediate-{mode}', mode=mode,
                     keys=['raw:wu0fu4verygood', 'home', 'end', 'enter'], expected='天氣 very good'))
    rows.append(dict(row_id=f'home-insert-{mode}', mode=mode,
                     keys=['raw:wu0fu4verygood', 'home', 'raw:su3', 'end', 'enter'], expected='你天氣 very good'))
    rows.append(dict(row_id=f'undo-mixed-{mode}', mode=mode,
                     keys=['raw:wu0fu4verygood', 'backspace', 'esc', 'enter'], expected='天氣 very good'))
for paced in [False, True]:
    for raw, expected in [('everybody'*15, ('everybody '*15).strip()),
                          ('wu0fu4'*40+'verygood', '天氣'*40+' very good'),
                          ('verygood'+'wu0fu4'*21, 'very good '+'天氣'*21),
                          ('wu0fu4verygood'*10, ('天氣 very good '*10).strip())]:
        rows.append(dict(row_id=f'long-{paced}-{len(rows)}', paced=paced,
                         keys=['raw:'+raw, 'enter'], expected=expected))
# 單按左右修飾鍵、連按、雙側同按及組合鍵，直接走正式 IMK 事件處理。
for mode, accepted in [('disabled', []), ('left', [56]), ('right', [60]), ('all', [56,60]), ('leftAlt', [58]), ('rightAlt', [61]), ('leftControl', [59]), ('rightControl', [62])]:
    for code, flag in [(56,'shift'), (60,'shift'), (58,'alt'), (61,'alt'), (59,'ctrl'), (62,'ctrl')]:
        down, up = f'flags:{code}:{flag}', f'flags:{code}:'
        toggles = code in accepted
        rows.append(dict(row_id=f'toggle-{mode}-{code}', toggle_mode=mode,
                         keys=[down,up,down,up], english_states=[False,toggles,toggles,False]))
        if toggles:
            rows.append(dict(row_id=f'toggle-repeat-{mode}-{code}', toggle_mode=mode,
                             keys=[down,down,up,up], english_states=[False,False,True,True]))
            rows.append(dict(row_id=f'toggle-composition-{mode}-{code}', toggle_mode=mode,
                             keys=['raw:su3cl3',down,up], expected='你好', english_states=[False,False,True]))
            rows.append(dict(row_id=f'toggle-key-chord-{mode}-{code}', toggle_mode=mode,
                             keys=[down,'raw:a',up], english_states=[False,False,False]))
            other = {56:60,60:56,58:61,61:58,59:62,62:59}[code]
            rows.append(dict(row_id=f'toggle-both-sides-{mode}-{code}', toggle_mode=mode,
                             keys=[down,f'flags:{other}:{flag}',up], english_states=[False,False,False]))
            for modifier, modifier_code in [('cmd',55),('ctrl',59),('caps',57),('fn',63),('alt',58),('shift',56)]:
                if modifier == flag: continue
                rows.append(dict(row_id=f'toggle-chord-{mode}-{code}-{modifier}', toggle_mode=mode,
                    keys=[down,f'flags:{modifier_code}:{flag}+{modifier}',f'flags:{modifier_code}:{flag}',up],
                    english_states=[False]*4))
# 英文複數候選不可吃掉下一個中文音節的首鍵；同時驗證真正的複數仍保留。
for word in ['automation', 'operation', 'application', 'project', 'system', 'model', 'test']:
    for paced in [False, True]:
        for prefix, surface in [('', ''), ('wu0fu4', '天氣 ')]:
            rows.append(dict(row_id=f'boundary-{word}-{paced}-{bool(prefix)}', paced=paced,
                keys=['raw:'+prefix+word+'s/6', 'enter'], expected=surface+word+' 能'))
        rows.append(dict(row_id=f'plural-{word}-{paced}', paced=paced,
            keys=['raw:'+word+'s', 'enter'], expected=word+'s'))
# 人工選字之後追加／刪除其他內容，確認已選文字不被重新辨識覆蓋。
for mode in ['left', 'right', 'both']:
    for paced in [False, True]:
        for action in ['enter', 'commit', 'deactivate', 'command-enter']:
            rows.append(dict(row_id=f'selection-{mode}-{paced}-{action}', mode=mode, paced=paced,
                keys=['raw:su3cl3', 'flush', 'choose-alternative', 'end', 'raw:wu0fu4', 'flush', 'backspace', action], preserve_selection=True))
# 第一聲末音節在英文區段前，以完成音節的候選副本作整詞評估。
for raw, text in [('zpvu', '分析'), ('ej/n', '公司'), ('wj/5', '通知')]:
    for paced in [False, True]:
        for prefix in ['', 'everybody']:
            rows.append(dict(row_id=f'first-tone-{text}-{paced}-{bool(prefix)}', paced=paced,
                keys=['raw:'+prefix+raw+'verygood', 'enter'], expected=('everybody ' if prefix else '')+text+' very good'))
# 有精確讀音的第一聲詞接在中文後面，送出時仍應依原鍵序組詞。
for paced in [False, True]:
    for raw, expected in [('xu;3ek7ekek', '兩個哥哥'), ('c96u.3xu;3ek7ekek', '還有兩個哥哥')]:
        rows.append(dict(row_id=f'attested-first-tone-tail-{paced}-{raw}', paced=paced,
            keys=['raw:'+raw, 'flush', 'enter'], expected=expected))
# 短英文鍵串與兩個完整第一聲音節重疊時，後方聲調仍可確認詞或相鄰詞。
for paced in [False, True]:
    for raw, expected in [('5k4g4unx06jp6cj84', '這是伊斯蘭文化'),
            ('u06ru.4unx06rul4xu4g3', '研究伊斯蘭教歷史'), ('ej/m06u.3unxu;6u4', '公園有一絲涼意')]:
        rows.append(dict(row_id=f'attested-aligned-first-tone-{paced}-{raw}', paced=paced,
            keys=['raw:'+raw, 'flush', 'enter'], expected=expected))
# 詞中尚未完成的音節必須留在插入點；刪除後恢復原詞與提交內容。
for mode in ['left', 'right', 'both']:
    for paced in [False, True]:
        for cursor, pending in enumerate(['ㄒ你好', '你ㄒ好', '你好ㄒ']):
            rows.append(dict(row_id=f'pending-insert-{mode}-{paced}-{cursor}', mode=mode, paced=paced,
                keys=['raw:su3cl3', 'flush', 'home']+['right']*cursor+
                    ['raw:v', 'flush', 'backspace', 'end', 'enter'], pending_expected=pending))
# 省略聲調的整詞補救；空白音節完成需走真正 Space 鍵事件。
for mode in ['left', 'right', 'both']:
    for paced in [False, True]:
        for raw, expected in [('fmvul', '取消'), ('fmvul4', '取笑'), ('fm3vul', '取消'),
                              ('fm4vul', '去消'), ('2u0sl', '電腦'), ('vupdj', '辛苦')]:
            rows.append(dict(row_id=f'tone-completion-{mode}-{paced}-{raw}', mode=mode, paced=paced,
                keys=['raw:'+raw, 'enter'], expected=expected))
        rows.append(dict(row_id=f'tone-spaces-{mode}-{paced}', mode=mode, paced=paced,
            keys=['raw:fm', 'space', 'raw:vul', 'space', 'down', 'enter', 'enter'], expected='取消'))
        rows.append(dict(row_id=f'tone-edit-{mode}-{paced}', mode=mode, paced=paced,
            keys=['raw:fmvul', 'space', 'backspace', 'raw:vul', 'enter'], expected='取消'))
        for action in ['commit', 'deactivate', 'command-enter']:
            rows.append(dict(row_id=f'tone-commit-{mode}-{paced}-{action}', mode=mode, paced=paced,
                keys=['raw:fmvul', action], expected='取消'))
        for raw, expected in [('gjbj4z83wu,eo3ji3', '輸入法貼給我'),
                              ('g3m/4fu06ulfm,4bp4', '使用前要確認')]:
            rows.append(dict(row_id=f'tone-confidence-{mode}-{paced}-{raw}', mode=mode, paced=paced,
                keys=['raw:' + raw, 'enter'], expected=expected))
# 「是」的同音字充足，可驗證跨頁編號、取消預覽與 AppKit selector。
for mode in ["left", "right"]:
    rows.extend([
        dict(row_id=f'candidate-page-{mode}', mode=mode, track_reading='ㄕˋ',
            keys=['raw:g4', 'down', 'page-down', 'raw:2', 'repeat-two', 'enter']),
        dict(row_id=f'candidate-tail-{mode}', mode=mode,
            keys=['raw:g4', 'down', 'page-down', 'page-down', 'raw:7',
                  'command-page-up', 'command-enter', 'enter']),
        dict(row_id=f'candidate-cancel-{mode}', mode=mode,
            keys=['raw:g4', 'flush', 'down', 'down', 'command-esc', 'enter']),
        dict(row_id=f'candidate-pending-{mode}', mode=mode,
            keys=['raw:su', 'down', 'esc']),
        dict(row_id=f'candidate-auto-space-{mode}', mode=mode, track_reading='ㄕˋ',
            keys=['raw:g4', 'space', 'enter']),
        dict(row_id=f'candidate-tab-{mode}', mode=mode,
            keys=['raw:g4', 'tab', 'down', 'tab', 'shift-tab', 'command-tab', 'raw:2', 'enter']),
        dict(row_id=f'candidate-inactive-{mode}', mode=mode,
            keys=['raw:g', 'page-down', 'raw:4', 'enter'], expected='是'),
    ])
# 前文出現過的英文詞，再打一次時優先判為英文，但不拆開其他英文詞。
rows.extend([
    dict(row_id='preceding-english-repeated', left='先比較 BJT 的特性。',
        keys=['raw:y94bjt2k72u04xj4', 'flush', 'enter'], expected='在 bjt 的電路'),
    dict(row_id='preceding-english-immediate', left='先比較 BJT 的特性。',
        keys=['raw:y94bjt2k72u04xj4', 'enter'], expected='在 bjt 的電路'),
    dict(row_id='preceding-english-longer-word', left='把 wi 和 fi 分開寫。',
        keys=['raw:g3m/4wifi', 'flush', 'enter'], expected='使用 wifi'),
    dict(row_id='preceding-english-phrase', left='新機採用 Kaby Lake 處理器。',
        keys=['raw:g3m/4kabylake', 'flush', 'enter'], expected='使用 kaby lake'),
    dict(row_id='preceding-english-name', left='把 AirTag 掛在背包上。',
        keys=['raw:g3m/4airtag', 'flush', 'enter'], expected='使用 airtag'),
    dict(row_id='preceding-english-common-word', left='先 log in to 主機。',
        keys=['raw:g3m/4into', 'flush', 'enter'], expected='使用 into'),
])
# 第一次出現的連寫名稱不拆開，開頭的字母不當成注音。通常分開寫的詞組仍分開。
rows.extend(dict(row_id=f'joined-name-{word}', keys=[f'raw:g3m/4{word}', 'flush', 'enter'], expected=f'使用 {expected}')
            for word, expected in (('otterbox', 'otterbox'), ('imovie', 'imovie'), ('googlemaps', 'google maps')))
# 同一組文章按鍵亦通過實際事件路徑。兩種節奏在 Enter 時都應提交同樣的正文。
mixed_cases = [case for case in article.load_cases() if case['tier'] == 'exploratory']
chinese_raw, unresolved = article.build_chinese_raw_map(mixed_cases, OUT/'UnifyIMEIsolated')
assert not unresolved, unresolved
for case in mixed_cases:
    raw, _, error = article.build_case_raw(case, chinese_raw)
    assert raw and not error, (case['case_id'], error)
    # 文章在 Enter 後才另送標點。此處驗證客戶端在 Enter 當下收到的文字。
    expected = case['expected'].removesuffix(case.get('punctuation', ''))
    for paced in [False, True]:
        rows.append(dict(row_id=f"article-{case['case_id']}-{paced}", mode='left', paced=paced,
                         keys=['raw:' + raw, 'enter'], expected=expected))
# 同音整詞被原先的組字路徑拆開時，可跨詞段確認，保留其他輸入。
for mode in ["left", "right"]:
    rows.append(dict(row_id=f'candidate-span-{mode}', mode=mode,
        keys=['raw:u4u4', 'down', 'menu-choice:意義', 'enter']))
rows.append(dict(row_id='candidate-span-prefix', mode='left',
    keys=['raw:su3cl3u4u4', 'down', 'menu-choice:意義', 'enter']))

# 由實際標記範圍加入跨詞片語，持久化之後仍可繼續組字。
rows.extend([
    dict(row_id='vocabulary-cancel', track_vocabulary=True,
        keys=['raw:su3cl3wu0fu4', 'command-shift-left', 'esc', 'enter']),
    dict(row_id='vocabulary-save', track_vocabulary=True,
        keys=['raw:su3cl3wu0fu4', 'shift-home', 'commit', 'enter', 'enter']),
    dict(row_id='vocabulary-duplicate', track_vocabulary=True,
        keys=['raw:su3cl3wu0fu4', 'home', 'shift-end', 'command-enter', 'enter']),
    dict(row_id='vocabulary-cross-language', track_vocabulary=True,
        keys=['raw:su3cl3verygood', 'home', 'shift-end', 'enter', 'enter']),
])
if options.model_app:
    preview_keys = ['raw:a86z06y942/3ji3uvu84', 'flush']
    first_sentence = ['raw:vu0', 'space', 'raw:gp', 'space', 'raw:cj', 'space', 'raw:vu', 'space', 'shift:<',
                      'flush', 'wait-model', 'enter']
    second_sentence = ['raw:y941u,', 'space', 'raw:fu4ck', 'space', 'raw:d.3gjo3', 'flush', 'wait-model', 'enter']
    rows[:0] = [
        dict(row_id='commit-model-asynchronous',
             keys=['raw:su3cl3wu0fu4', 'flush', 'wait-model', 'enter'], expected='你好天氣'),
        dict(row_id='commit-model-punctuation',
             keys=['raw:su3cl3wu0fu4', 'shift:<', 'raw:su3cl3wu0fu4', 'flush', 'wait-model', 'enter'],
             expected='你好天氣，你好天氣'),
        # 測試用戶端不提供前文，須以輸入法送出的文字代替。移動游標後不沿用。
        dict(row_id='commit-model-own-context',
             keys=[*first_sentence, *second_sentence], expected='先深呼吸，再憋氣喝口水'),
        dict(row_id='commit-model-moved-context',
             keys=[*first_sentence, 'left', *second_sentence], expected='先深呼吸，在憋氣喝口水'),
        dict(row_id='commit-model-immediate', keys=['raw:su3cl3', 'flush', 'turn', 'enter']),
        dict(row_id='idle-default', keys=preview_keys + ['wait', 'wait-preview', 'enter']),
        dict(row_id='idle-short', preview_ms=500, keys=preview_keys + ['wait-model', 'wait', 'enter']),
        dict(row_id='idle-off', preview_ms=0, keys=preview_keys + ['wait-preview', 'enter']),
        dict(row_id='idle-edit', keys=preview_keys + ['wait', 'backspace', 'wait-preview']),
        # 停頓辨識前，ios 仍顯示成注音，但應該已經用辨識後的組字開始預測。
        dict(row_id='commit-model-before-pause', keys=['raw:iosvu4wj/3', 'turn', 'enter']),
        # 「的ai能」的按鍵也可以是「的摸能」。預覽換成英文後，開關選字窗不能跳回原來的切法。
        dict(row_id='commit-model-split', keys=['raw:fu;62842k7ais/6xu4', 'flush', 'wait-model', 'enter']),
        dict(row_id='commit-model-split-edit',
             keys=['raw:fu;62842k7ais/6xu4', 'flush', 'wait', 'wait-preview', 'down', 'esc', 'wait-model', 'enter']),
        # 「ul認證」的按鍵也是「要認證」。前文提過 UL 時交給模型比較。
        dict(row_id='commit-model-preceding-english', left='產品取得 UL 標章。',
             keys=['raw:wj/ eji4ulbp45/4', 'flush', 'wait-model', 'enter'], expected='通過 ul 認證'),
        dict(row_id='commit-model-manual-lock',
             keys=['raw:su3cl3wu0fu4', 'down', 'choose-alternative', 'wait', 'enter', 'enter']),
    ]
(OUT/'native-matrix.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
r=subprocess.run([str(OUT/'UnifyIMEIsolated'),'audit-native'],env=env,text=True,input=(OUT/'native-matrix.jsonl').read_text(),capture_output=True,timeout=600)
(OUT/'native-matrix-results.jsonl').write_text(r.stdout)
(OUT/'native-matrix.stderr').write_text(r.stderr)
assert r.returncode==0,(r.returncode,r.stderr)
actual={row['row_id']:row for row in map(json.loads,r.stdout.splitlines())}
summary=[]
for row in rows:
    states=actual[row['row_id']]['states']; last=states[-1]
    if row['row_id'] in ('commit-model-asynchronous', 'commit-model-punctuation', 'commit-model-own-context',
                         'commit-model-moved-context', 'commit-model-preceding-english'):
        prepared = next(s for s in states if s['action']=='wait-model')
        passed = prepared['model_prepared'] and last['committed']==row['expected'] and not last['has_composition']
    elif row['row_id'] == 'commit-model-immediate':
        # 音節打完後，不等停頓就開始預測。
        passed = next(s for s in states if s['action']=='turn')['model_requested'] and last['committed'] == '你好'
    elif row['row_id'] == 'commit-model-before-pause':
        waiting = next(s for s in states if s['action']=='turn')
        passed = ('ios' not in waiting['visible'] and waiting['model_requested'] and last['committed'] == 'ios 系統')
    elif row['row_id'] == 'idle-edit':
        passed = last['visible'] != '麻煩再等我一下' and last['has_composition'] and not last['committed']
    elif row['row_id'].startswith('idle-'):
        initial, before_enter = states[1], states[-2]
        corrected = '麻煩再等我一下'
        expected = initial['visible'] if row['row_id'] == 'idle-off' else corrected
        passed = (initial['visible'] != corrected and before_enter['visible'] == expected
                  and before_enter['has_composition'] and not before_enter['committed']
                  and last['committed'] == corrected and not last['has_composition'])
        if row['row_id'] == 'idle-default':
            passed = passed and states[2]['visible'] == initial['visible']
    elif row['row_id'].startswith('commit-model-split'):
        opened = next((s for s in states if s['action'] == 'down'), None)
        passed = ('ai' not in states[1]['text'] and last['committed'] == '強大的 ai 能力' and not last['has_composition']
                  and (opened is None or opened['window_requested'] and opened['text'] == '強大的 ai 能力'))
    elif row['row_id'] == 'commit-model-manual-lock':
        chosen = next(s for s in states if s['action']=='choose-alternative')
        passed = bool(chosen['chosen']) and chosen['chosen'] in last['committed'] and not last['model_prepared']
    elif row['row_id'].startswith('edit-'):
        inserted=['ㄋㄧˇ','ㄏㄠˇ'];inserted.insert(row['cursor'],'ㄋㄧˇ')
        flushes=[s for s in states if s['action']=='flush']
        after_backspace=next(s for s in states if s['action']=='backspace')
        after_esc=next(s for s in states if s['action']=='esc')
        passed=flushes[-1]['readings']==inserted and after_backspace['readings']==['ㄋㄧˇ','ㄏㄠˇ'] and after_esc['readings']==inserted and not last['has_composition']
    elif row['row_id'] == 'vocabulary-cancel':
        original, selected, cancelled, _ = states
        passed = (selected['vocab_range'] == [3, 4] and cancelled['vocab_range'] == []
                  and cancelled['cursor'] == original['cursor'] and last['committed'] == '你好天氣'
                  and last['vocab_revision'] == original['vocab_revision'])
    elif row['row_id'] in ('vocabulary-save', 'vocabulary-duplicate', 'vocabulary-cross-language'):
        selection = next(s for s in states if s['action'] in ('shift-home', 'shift-end'))
        saved = states[-2]
        added = row['row_id'] != 'vocabulary-duplicate'
        expected = '你好 very good' if row['row_id'] == 'vocabulary-cross-language' else '你好天氣'
        expected_range = [0, 2] if row['row_id'] == 'vocabulary-cross-language' else [0, 4]
        expected_phrase = '你好' if expected_range == [0, 2] else '你好天氣'
        passed = (selection['vocab_range'] == expected_range
                  and saved['vocab_revision'] == selection['vocab_revision'] + int(added)
                  and expected_phrase in saved['vocab_terms'] and expected_phrase in saved['vocab_live']
                  and saved['committed'] == '' and saved['vocab_range'] == []
                  and last['committed'] == expected and not last['has_composition'])
    elif row['row_id'].startswith('candidate-page-'):
        _, opened, page, choice, repeated, _ = states
        passed = (opened['window_requested'] and page['selected_index'] == 7
                  and choice['handled'] and choice['committed'] == ''
                  and not choice['window_requested'] and choice['locks'] == 1
                  and choice['text'] == last['committed'] == page['candidates'][8]
                  and repeated['handled'] and repeated['text'] == choice['text']
                  and repeated['sources'] == choice['sources']
                  and choice['learned'].get(choice['text'], 0) == page['learned'].get(choice['text'], 0) + 1
                  and repeated['learned'] == choice['learned'])
    elif row['row_id'].startswith('candidate-tail-'):
        _, _, _, tail, invalid, back, choice, _ = states
        passed = (tail['selected_index'] == 14 and len(tail['candidates']) <= 20
                  and invalid['handled'] and invalid['text'] == tail['text']
                  and invalid['window_requested'] and invalid['sources'] == tail['sources']
                  and back['selected_index'] == 7 and choice['locks'] == 1
                  and not choice['window_requested'] and choice['committed'] == ''
                  and last['committed'] == choice['text'] == back['candidates'][7])
    elif row['row_id'].startswith('candidate-cancel-'):
        _, original, _, preview, cancelled, _ = states
        passed = (preview['selected_index'] == 1 and preview['text'] != original['text']
                  and cancelled['handled'] and not cancelled['window_requested']
                  and cancelled['locks'] == 0 and cancelled['text'] == original['text']
                  and last['committed'] == original['text'])
    elif row['row_id'].startswith('candidate-pending-'):
        original, opened, _ = states
        passed = (original['pending'] == 'ㄋㄧ' and opened['window_requested'] and not opened['pending']
                  and last['handled'] and not last['window_requested'] and last['committed'] == ''
                  and last['pending'] == original['pending'] and last['readings'] == original['readings'])
    elif row['row_id'].startswith('candidate-auto-space-'):
        passed = bool(last['committed']) and all(s['learned'] == states[0]['learned'] for s in states)
    elif row['row_id'].startswith('candidate-span-'):
        _, opened, picked, _ = states
        expected = '你好意義' if row['row_id'].endswith('prefix') else '意義'
        passed = (opened['window_requested'] and '意義' in opened['candidates']
                  and picked['handled'] and not picked['window_requested']
                  and picked['committed'] == '' and picked['locks'] == 1
                  and picked['text'] == last['committed'] == expected
                  and picked['sources'] == opened['sources'])
    elif row['row_id'].startswith('candidate-tab-'):
        _, before, opened, next_page, previous, next_command, picked, _ = states
        passed = (not before['handled'] and opened['selected_index'] == 0
                  and next_page['selected_index'] == 7 and previous['selected_index'] == 0
                  and next_command['selected_index'] == 7 and picked['committed'] == ''
                  and not picked['window_requested'] and last['committed'] == next_page['candidates'][8])
    elif row['row_id'].startswith('candidate-inactive-'):
        passed = not states[1]['handled'] and last['committed'] == row['expected'] and not last['has_composition']
    elif row.get('pending_expected'):
        pending = [s for s in states if s['action'] == 'flush'][-1]
        restored = next(s for s in states if s['action'] == 'backspace')
        passed = (pending['text'] == row['pending_expected'] and pending['pending'] == 'ㄒ'
                  and restored['text'] == '你好' and last['committed'] == '你好' and not last['has_composition'])
    elif row.get('expected'):
        passed=last['committed']==row['expected'] and not last['has_composition']
    elif row.get('preserve_selection'):
        chosen = next(state for state in states if state['action'] == 'choose-alternative')
        passed = chosen['handled'] and bool(chosen['chosen']) and chosen['locks'] > 0 and last['committed'] == chosen['text'] + '天' and not last['has_composition']
    elif 'english_states' in row:
        passed=True
    else:
        passed=None
    if 'english_states' in row:
        passed = passed and [state['english'] for state in states] == row['english_states']
    item={'row_id':row['row_id'],'passed':passed,'committed':last['committed']}
    summary.append(item)
    if passed is not True: print(json.dumps(item,ensure_ascii=False))
(OUT/'native-matrix-summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
print('TOTAL',len(rows),'PASS',sum(s['passed'] is True for s in summary),'FAIL',sum(s['passed'] is False for s in summary),'OBSERVE',sum(s['passed'] is None for s in summary))

print("驗證產物：", OUT)
raise SystemExit(0 if all(item["passed"] for item in summary) else 2)
