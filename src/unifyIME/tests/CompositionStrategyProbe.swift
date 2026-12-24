import Foundation

/// 僅由隔離 Smoke 執行檔載入，不連接正式輸入法或使用者資料。
enum CompositionStrategyProbe {
    static func run() {
        var passed = 0
        var failed = 0
        func check(_ condition: @autoclosure () -> Bool, _ name: String) {
            guard condition() else { print("FAIL \(name)"); failed += 1; return }
            passed += 1
        }
        let chinese = ComposedSegment(languageID: "zh-Hant", reading: "ㄋㄧˇㄏㄠˇ", value: "你好", start: 0, length: 2)
        let english = ComposedSegment(languageID: "english-ime", reading: "everybody", value: "everybody", start: 2, length: 1)
        let expanded = ComposedSegment(languageID: "zh-Hant", reading: "ㄒㄧㄠˋ", value: "笑臉🙂", start: 3, length: 1)
        let segments = [chinese, english, expanded]
        check(CandidateScoringInput.precedingValues(segments: segments, before: 0).isEmpty, "句首沒有左文")
        check(CandidateScoringInput.precedingValues(segments: segments, before: 1) == ["你"], "中文詞內前綴")
        check(CandidateScoringInput.precedingValues(segments: segments, before: 3) == ["你好", "everybody"], "完整英文詞左文")
        check(CandidateScoringInput.precedingValues(segments: segments, before: 4) == ["你好", "everybody", "笑臉🙂"], "多字候選左文")
        check(CompositionPresentationBuilder.displayCursorLocation(forInsertionIndex: 4, segments: segments) == "你好everybody笑臉🙂".utf16.count, "多字候選 UTF-16 游標")

        let tokens = [InputToken(languageID: "zh-Hant", rawValue: "ㄕˋ")]
        let input = CandidateScoringInput.make(candidates: ["是", "事", "市", "式", "試", "室"], tokens: tokens, start: 0, length: 1, precedingValues: ["everybody"])!
        let ranker = CoreMLCandidateRanker()
        let originalMode = currentCandidateEngineMode
        defer { currentCandidateEngineMode = originalMode }
        for mode in CandidateEngineMode.allCases where mode.isSupported {
            currentCandidateEngineMode = mode
            let scalar = input.units.map { ranker.score(unit: $0, context: input.context) }
            let batch = ranker.scores(units: input.units, context: input.context)
            check(batch == scalar, "\(mode.rawValue) 批次／逐筆分數相同")
            let expected = zip(input.units, scalar).map { RankedCandidate(unit: $0.0, score: $0.1) }.sorted(by: candidateRanksBefore)
            check(ranker.ranked(units: input.units, context: input.context, limit: 3) .map(\.unit.surface) == Array(expected.prefix(3)).map(\.unit.surface), "\(mode.rawValue) 候選排序一致")
        }

        let round = Int(ProcessInfo.processInfo.environment["UNIFYIME_STRATEGY_ROUND"] ?? "0") ?? 0
        if round == 0 || round == 1 {
            let originalAlignment = currentCandidateCursorAlignment
            defer { currentCandidateCursorAlignment = originalAlignment }
            let path = ["你", "好", "嗎"].enumerated().map { ComposedSegment(languageID: "zh-Hant", reading: $0.element, value: $0.element, start: $0.offset, length: 1) }
            for alignment in [CandidateCursorAlignment.left, .right, .both] {
                currentCandidateCursorAlignment = alignment
                var state = UnifiedCompositionState(readings: ["你", "好", "嗎"], compositionCursorIndex: 1)
                let reachedEnd = UnifiedCompositionEngine.advanceCursorToNextSegment(segments: path, state: &state)
                let focus = CompositionPresentationBuilder.focusedSegment(forInsertionIndex: state.currentCompositionCursorIndex(), totalReadings: 3, in: path)
                check(!reachedEnd && focus?.start == 1, "第1輪：\(alignment.rawValue) 選字後只前進一詞")
            }
        }
        if round == 0 || round == 2 {
            currentCandidateCursorAlignment = .left
            var state = UnifiedCompositionState(readings: ["ㄋㄧˇ", "ㄏㄠˇ"], compositionCursorIndex: 2)
            check(UnifiedCompositionEngine.commitCandidate(index: 0, state: &state), "第2輪：確認整詞")
            let entries = UnifiedCompositionEngine.predict(state).presentation.candidateEntries
            if let index = entries.indices.first(where: { entries[$0].replacementKey.start == 1 && entries[$0].replacementKey.length == 1 && entries[$0].text != "好" && !entries[$0].isBopomofoLiteral }) {
                let expected = "你" + entries[index].text
                check(UnifiedCompositionEngine.commitCandidate(index: index, state: &state), "第2輪：重選詞內單字")
                check(UnifiedCompositionEngine.predict(state).presentation.markedText == expected, "第2輪：新選字不能被舊整詞鎖定覆蓋")
                let keys = Array(state.explicitLockedKeys)
                check(!keys.indices.contains { i in keys.indices.contains { j in i != j && keys[i].start < keys[j].start + keys[j].length && keys[j].start < keys[i].start + keys[i].length } }, "第2輪：確認範圍不互相重疊")
            } else { check(false, "第2輪：需有可重選的單字候選") }
        }
        if round == 0 || round == 3 {
            let language = "smoke-retry-" + UUID().uuidString
            let destination = fastChIMEDataDir.appendingPathComponent("user_freq_v2_\(language).tsv")
            try! FileManager.default.createDirectory(at: destination, withIntermediateDirectories: true)
            UserFrequencyStore.record(languageID: language, reading: "ㄕˋ", surface: "事")
            UserFrequencyStore.flush() // 目的地是目錄，模擬寫入失敗。
            try! FileManager.default.removeItem(at: destination)
            UserFrequencyStore.flush()
            let saved = (try? String(contentsOf: destination, encoding: .utf8)) ?? ""
            check(saved.contains("ㄕˋ\t事\t1"), "第3輪：寫入失敗後仍能重試保存選字")
            let concurrent = "smoke-concurrent-" + UUID().uuidString
            DispatchQueue.concurrentPerform(iterations: 100) { index in
                UserFrequencyStore.record(languageID: concurrent, reading: "ㄕˋ", surface: "是")
                if index % 5 == 0 { UserFrequencyStore.flush() }
            }
            UserFrequencyStore.flush()
            let savedConcurrent = (try? String(contentsOf: fastChIMEDataDir.appendingPathComponent("user_freq_v2_\(concurrent).tsv"), encoding: .utf8)) ?? ""
            check(savedConcurrent.contains("ㄕˋ\t是\t100"), "第3輪：並行記錄與保存不遺失詞頻")
            let saturated = "smoke-limit-" + UUID().uuidString
            let file = fastChIMEDataDir.appendingPathComponent("user_freq_v2_\(saturated).tsv")
            try! "ㄕˋ\t是\t\(Int.max)\n".write(to: file, atomically: true, encoding: .utf8)
            UserFrequencyStore.record(languageID: saturated, reading: "ㄕˋ", surface: "是")
            check(UserFrequencyStore.frequency(languageID: saturated, reading: "ㄕˋ", surface: "是") == Int.max,
                  "詞頻已達整數上限仍可選字")
        }
        if round == 0 || round == 4 {
            let first = LexiconStore(overrideCharacterMap: ["ㄕˋ": ["是"]])
            let second = LexiconStore(overrideCharacterMap: ["ㄕˋ": ["事"]])
            check(first.resolveCandidates(for: "ㄕˋ").first == "是", "第4輪：第一詞庫覆寫優先序")
            check(second.resolveCandidates(for: "ㄕˋ").first == "事", "第4輪：第二詞庫不可沿用第一詞庫快取")
            check(first.resolveCandidates(for: "ㄕˋ").first == "是", "第4輪：交錯查詢仍維持各自優先序")
        }
        if round == 0 || round == 5 {
            var state = UnifiedCompositionState(readings: ["ㄋㄧˇ", "ㄏㄠˇ"], compositionCursorIndex: 1)
            UnifiedCompositionEngine.feed(token: "v", state: &state)
            check(UnifiedCompositionEngine.predict(state).presentation.markedText == "你ㄒ好", "第5輪：未完成音節顯示在詞內插入點")
            check(state.sourceInputs.joined() == "su3cl3" && state.pendingRawInput == "v", "第5輪：原鍵來源與未完成音節分開保存")
            UnifiedCompositionEngine.pressBackspace(state: &state)
            check(UnifiedCompositionEngine.predict(state).presentation.markedText == "你好", "第5輪：刪除未完成音節恢復原文")
            for (values, readings, expected) in [
                ("你好", ["ㄋㄧˇ", "ㄏㄠˇ"], "你ㄒ好"),
                ("你🙂好", ["ㄋㄧˇ", "ㄏㄠˇ"], "你ㄒ🙂好"),
                ("ㄋㄧˇㄏㄠˇ", ["ㄋㄧˇ", "ㄏㄠˇ"], "ㄋㄧˇㄒㄏㄠˇ"),
                ("一二", ["ㄧ", "ㄦˋ"], "一ㄒ二")
            ] {
                let key = CompositionSegmentKey(start: 0, length: readings.count, reading: readings.joined())
                var locked = UnifiedCompositionState(readings: readings, compositionCursorIndex: 1,
                    segmentOverrides: [key: values], explicitLockedKeys: [key])
                UnifiedCompositionEngine.feed(token: "v", state: &locked)
                check(UnifiedCompositionEngine.predict(locked).presentation.markedText == expected,
                    "第5輪：插入點保留鎖定、原注音、多字候選與數字（\(values)）")
                UnifiedCompositionEngine.pressBackspace(state: &locked)
                check(UnifiedCompositionEngine.predict(locked).presentation.markedText == values,
                    "第5輪：刪除插入音節後保留原鎖定（\(values)）")
            }

        }
        if round == 0 || round == 6 {
            let lexicon = SessionCtl.traditionalChineseProvider.lexicon
            let readings = ["ㄑㄩ", "ㄒㄧㄠ"]
            let matches = lexicon.compositionMatches(readings: readings)
            check(matches.contains { $0.surface == "取消" && $0.reading == "ㄑㄩˇㄒㄧㄠ" && $0.inferredToneCount == 1 }, "補調：召回最少缺調的取消")
            check(matches.contains { $0.surface == "取笑" && $0.inferredToneCount == 2 }, "補調：保留其他完整詞候選")
            check(!lexicon.resolveCandidates(for: readings.joined()).contains("取消"), "補調：精確查詢不變成跨調查詢")
            let protectedPhrase = UnifiedCompositionEngine.resolveWalk(["ㄕㄨ", "ㄖㄨˋ", "ㄈㄚˇ", "ㄊㄧㄝ", "ㄍㄟˇ", "ㄨㄛˇ"])
            check(protectedPhrase.map(\.value).joined() == "輸入法貼給我", "補調：不跨過精確完整詞的邊界")
            for (input, expected) in [
                (["ㄕㄨ", "ㄖㄨˋ", "ㄈㄚˇ", "ㄊㄧㄝ", "ㄍㄟˇ", "ㄨㄛˇ"], "輸入法貼給我"),
                (["ㄕˇ", "ㄩㄥˋ", "ㄑㄧㄢˊ", "ㄧㄠ", "ㄑㄩㄝˋ", "ㄖㄣˋ"], "使用前要確認")
            ] {
                let state = UnifiedCompositionState(readings: input)
                check(UnifiedCompositionEngine.predict(state).presentation.markedText == expected,
                    "補調：低頻詞不強迫合併正常單字（\(expected)）")
            }
            let scoring = CandidateScoringInput.make(matches: matches, tokens: readings.map { InputToken(languageID: "zh-Hant", rawValue: $0) }, start: 0, length: 2, precedingValues: [])!
            check(scoring.units.allSatisfy { $0.readingOrToken == readings.joined() }, "補調：評分保留原始讀音供詞頻學習")
            let heuristic = HeuristicCandidateRanker()
            check(heuristic.scores(units: scoring.units, context: scoring.context) == scoring.units.map { heuristic.score(unit: $0, context: scoring.context) }, "補調：批次與逐筆評分一致")

            check(!lexicon.compositionMatches(readings: ["ㄑㄩˋ", "ㄒㄧㄠ"]).contains { $0.surface == "取消" }, "補調：尊重明確聲調")
            check(lexicon.compositionMatches(readings: ["ㄍㄨㄥ", "ㄙ"]).allSatisfy { $0.inferredToneCount == 0 }, "補調：已存在精確詞時不補調")
            check(lexicon.compositionMatches(readings: ["ㄑㄩ"]).allSatisfy { $0.inferredToneCount == 0 }, "補調：不猜單字聲調")
            for (input, expected) in [(readings, "取消"), (["ㄉㄧㄢ", "ㄋㄠ"], "電腦"), (["ㄒㄧㄣ", "ㄎㄨ"], "辛苦"), (["ㄑㄩ", "ㄒㄧㄠˋ"], "取笑"), (["ㄑㄩˇ", "ㄒㄧㄠ"], "取消")] {
                var state = UnifiedCompositionState(readings: input)
                let prediction = UnifiedCompositionEngine.predict(state)
                check(prediction.presentation.markedText == expected, "補調：整詞組字（\(input.joined())）")
                check(prediction.presentation.candidateEntries.contains { $0.text == expected }, "補調：組字與選字使用同一候選（\(expected)）")
                check(UnifiedCompositionEngine.commitCandidate(index: 0, state: &state), "補調：確認整詞（\(expected)）")
                check(state.allReadings == input && state.sourceInputs == input.map(UnifiedCompositionState.sourceInput(for:)), "補調：保留原讀音與原始鍵位（\(expected)）")
            }
            let key = CompositionSegmentKey(start: 0, length: 1, reading: "ㄑㄩ")
            let state = UnifiedCompositionState(readings: readings, segmentOverrides: [key: "區"], explicitLockedKeys: [key])
            check(UnifiedCompositionEngine.predict(state).presentation.markedText == "區消", "補調：人工選字不被補詞覆蓋")
        }
        if round == 0 || round == 7 {
            let lexicon = SessionCtl.traditionalChineseProvider.lexicon
            let stats = LexiconStore.loadPhraseContextStats()
            for (readings, everyday, supplemental) in [
                (["ㄑㄧㄥˇ", "ㄏㄨㄢˋ"], "請換", "請喚"),
                (["ㄐㄧㄡˋ", "ㄅㄤ"], "就幫", "舊邦"),
                (["ㄋㄧˇ", "ㄋㄧˇ"], "你你", "儗儗")
            ] {
                let reading = readings.joined()
                check(stats.readingSurfaceWeights[reading]?[supplemental] == 0, "補充詞保留零權重（\(supplemental)）")
                check(lexicon.resolveCandidates(for: reading).contains(supplemental), "完整讀音可查到補充詞（\(supplemental)）")
                let state = UnifiedCompositionState(readings: readings)
                check(UnifiedCompositionEngine.predict(state).presentation.markedText == everyday, "日常輸入優先（\(everyday)）")
            }
            check(stats.modelLogWeight(for: "請喚") == log1p(1.0) / 10, "模型保留已收錄詞的訓練特徵")
            check(stats.readingSurfaceWeights["ㄙㄞˋㄐㄧˋ"]?["賽季"] == 4 &&
                lexicon.phraseCandidateMap["ㄙㄞˋㄐㄧˋ"]?.filter { $0 == "賽季" }.count == 1,
                "重複詞條僅保留一次並使用最高權重")
            let readings = ["ㄅㄚˇ", "ㄇㄞˋ"]
            let prediction = UnifiedCompositionEngine.predict(UnifiedCompositionState(readings: readings))
            check(prediction.presentation.markedText == "把脈", "雙詞庫收錄的零權重常用詞仍可組字")
            check(prediction.presentation.candidateEntries.contains { $0.text == "把賣" }, "同音補充詞仍可手動選取")
        }
        if round == 0 || round == 8 {
            for raw in ["4asml", "4asml4", "6asml4"] {
                let matches = MixedCompositionResolver.detectedEnglishCandidates(in: raw)
                check(matches.contains { $0.rawStart == 1 && $0.rawEnd == 5 && $0.text == "ASML Holding" },
                    "英文別名在整串與增量查詢皆保留原按鍵範圍（\(raw)）")
            }
            let prefix = MixedCompositionResolver.detectedEnglishCandidates(in: "4everyb")
            let appended = MixedCompositionResolver.detectedEnglishCandidates(in: "4everyb4")
            check(!(prefix + appended).contains { $0.text == "everyb" }, "未完成英文前綴不列為精確詞")
        }
        if round == 0 || round == 9 {
            check(CandidateScoringInput.followingValue(segments: segments, at: 1) == "好", "詞內候選使用相鄰後綴")
            check(CandidateScoringInput.followingValue(segments: segments, at: 2) == "everybody", "完整英文後詞保留拼字")
            for (readings, expected) in [
                (["ㄗㄞˋ", "ㄑㄩㄝˋ", "ㄖㄣˋ"], "再確認"),
                (["ㄗㄞˋ", "ㄒㄧㄠˋ", "ㄩㄢˊ"], "在校園"),
                (["ㄕㄣ", "ㄅㄤˇ"], "深綁"),
                (["ㄑㄩˋ", "ㄒㄧㄠ"], "去消")
            ] {
                let state = UnifiedCompositionState(readings: readings)
                check(UnifiedCompositionEngine.predict(state).presentation.markedText == expected,
                    "同音字依上下文選取（\(expected)）")
            }
            let key = CompositionSegmentKey(start: 0, length: 1, reading: "ㄗㄞˋ")
            let locked = UnifiedCompositionState(readings: ["ㄗㄞˋ", "ㄑㄩㄝˋ", "ㄖㄣˋ"],
                segmentOverrides: [key: "在"], explicitLockedKeys: [key])
            check(UnifiedCompositionEngine.predict(locked).presentation.markedText == "在確認",
                "上下文排序保留已確認的同音字")
        }
        if round == 0 || round == 10 {
            for (readings, expected) in [
                (["ㄓㄨㄥ", "ㄉㄧˋ", "ㄧㄝˋ", "ㄇㄧㄢˋ"], "中的頁面"),
                (["ㄓㄨㄥ", "ㄉㄜ˙", "ㄧㄝˋ", "ㄇㄧㄢˋ"], "中的頁面"),
                (["ㄓㄨㄥˋ", "ㄉㄜ˙", "ㄧㄝˋ", "ㄇㄧㄢˋ"], "重的頁面"),
                (["ㄊㄨˇ", "ㄉㄧˋ", "ㄇㄧㄢˋ", "ㄐㄧ"], "土地面積")
            ] {
                let value = UnifiedCompositionEngine.resolveWalk(readings).map(\.value).joined()
                check(value == expected, "上下文助詞與完整中文詞（\(readings.joined()) → \(expected)）")
            }
            let provider = BopomofoChineseBehavior()
            for input in ["", "su3", "su3cl3", "fmvul", "vu05j4", "wu0fu4"] {
                var state = UnifiedCompositionState()
                provider.feed(token: input, state: &state)
                for selection in [0, 1] {
                    state.selectedCandidateIndex = selection
                    check(provider.previewText(state) == provider.predict(state).presentation.markedText,
                        "混打掃描與候選視窗的組字預覽相同（\(input)，\(selection)）")
                }
            }
        }
        if round == 0 && CommitModel.shared == nil {
            let provider = TraditionalChineseProvider(overrideCharacterMap: [:], ranker: CoreMLCandidateRanker())
            let readings = ["ㄑㄩ", "ㄒㄧㄠ"] + Array(repeating: ["ㄓㄨㄥ", "ㄨㄣˊ"], count: 3).flatMap { $0 }
            let tokens = readings.map { InputToken(languageID: provider.languageID, rawValue: $0) }
            let context = ChineseCharacterContext.decode(tokens, walker: provider.readingWalker)
            check(context?.allSatisfy { $0.rawLength == $0.reading.count } == true,
                  "長句組字的鍵位長度與注音相符")
            let sounds = ["ㄊㄚ", "ㄇㄣˊ", "ㄇㄧˋ", "ㄇㄧˋ", "ㄗㄨˇ", "ㄐㄧㄢˋ", "ㄌㄜ˙", "ㄧˊ", "ㄍㄜ˙"]
            func path(_ words: [String]) -> [ComposedSegment] {
                var start = 0
                return words.map { word in
                    let end = start + word.count
                    let reading = sounds[start..<end].joined()
                    defer { start = end }
                    return ComposedSegment(languageID: "zh-Hant", reading: reading, value: word,
                                           start: start, length: word.count, rawLength: reading.count)
                }
            }
            var original = path(["他們", "秘密", "組", "見", "了", "一個"])
            let proposal = path(["他們", "密", "密", "組建", "了", "一個"])
            check(ChineseCharacterContext.preferred(proposal, over: original) ==
                  path(["他們", "秘密", "組建", "了", "一個"]), "長句分區判斷，另一處的搭配不能帶動無依據的改字")
            original[3].confirmation = .confirmed
            check(ChineseCharacterContext.preferred(proposal, over: original) == original,
                  "不跨越已確認的片段重新分詞")
            _ = SessionCtl.resolveWalk(readings)
            let language = provider.languageID
            let frequencyFile = fastChIMEDataDir.appendingPathComponent("user_freq_v2_\(language).tsv")
            let savedFrequency = try? Data(contentsOf: frequencyFile)
            defer {
                UserFrequencyStore.flush()
                if let savedFrequency { try! savedFrequency.write(to: frequencyFile, options: .atomic) }
                else { try? FileManager.default.removeItem(at: frequencyFile) }
            }
            let revision = UserFrequencyStore.revision(for: language)
            UserFrequencyStore.record(languageID: language, reading: readings.prefix(2).joined(), surface: "取消")
            let testPhones = Array(readings.prefix(4))
            check(CommitModelRequest.preservingPreferences("取銷中聞".map(String.init),
                      baseline: "取消中文".map(String.init), readings: testPhones).joined() == "取消中聞", "本機 AI 保留已選過的整詞，同句其他位置仍可修正")
            check(CommitModelRequest.preservingPreferences("取銷中聞".map(String.init),
                      baseline: "取蕭中文".map(String.init), readings: testPhones).joined() == "取銷中聞", "同讀音的其他詞形不會被鎖定")
            var mixed = UnifiedCompositionState()
            mixed.readings = ["ㄩㄥˋ", " ", "app", " ", "ㄗㄨㄛˋ", "，", "ㄏㄠˇ"]
            mixed.compositionCursorIndex = mixed.readings.count
            let mixedRequest = CommitModelRequest(baseline: "用 app 做，好", state: mixed, left: "")
            check(mixedRequest?.units == ["用", " ", "app", " ", "做", "，", "好"]
                  && mixedRequest?.characterCount(ofReadings: 4) == 6, "英文詞在模型請求中佔一格")
            check(mixedRequest?.accepted("佣 app 作，好") == "佣 app 作，好"
                  && mixedRequest?.accepted("用 apq 做，好") == nil && mixedRequest?.accepted("用 app 做，") == nil,
                  "模型只能改寫中文子句")
            check(CommitModelRequest(baseline: "用 app 坐做，好", state: mixed, left: "") == nil, "組字與讀音不對應時不送出")
            check(UserFrequencyStore.revision(for: language) != revision &&
                  ChineseCharacterContext.decode(tokens, walker: provider.readingWalker) == nil,
                  "省略聲調的詞頻紀錄仍會交回原分詞")
            check(SessionCtl.resolveWalk(readings) == provider.resolveComposition(tokens: tokens),
                  "學習後重新解碼，不沿用舊快取")
        }
        print("策略驗證：\(passed) 通過／\(failed) 失敗")
        if failed > 0 { exit(2) }
    }
}
