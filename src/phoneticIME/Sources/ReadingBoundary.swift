import Foundation

/// 同一串鍵有時可讀成一個音節，也可讀成兩個。只接受詞庫逐字、逐調相符的分法。
enum ReadingBoundary {
    private static let words = LexiconStore.loadPhraseContextStats().readingSurfaceWeights
    private static let maximumLength = 8

    private static func hasSupport(length: Int, weight: Double) -> Bool {
        switch length {
        case 2: return weight >= 20
        case 3: return weight > 0
        default: return true
        }
    }

    private static func characters(_ reading: String) -> [String] {
        let map = SessionCtl.traditionalChineseProvider.lexicon.commonCharacterMap
        return (map[reading] ?? []).filter { $0.count == 1 && $0.unicodeScalars.allSatisfy(HanCharacter.contains) }
    }

    private struct Split: Equatable {
        let index: Int
        let parts: [String]
    }

    private static func supportedSplit(_ readings: [String], _ span: Range<Int>) -> (Split, Set<String>)? {
        // 詞庫載入時已有最長字數。一般整詞不必再逐一展開候選。
        guard let candidates = words[readings[span].joined()],
              candidates.maximumSurfaceLength > span.count else { return nil }
        var split: Split?
        var matches = Set<String>()
        for (word, weight) in candidates where word.count == span.count + 1 {
            guard hasSupport(length: span.count + 1, weight: weight), span.count > 1 || span.lowerBound >= 2 else { continue }
            for index in span {
                let original = readings[index]
                guard original.count >= 2 else { continue }
                let singles = characters(original)
                guard !singles.isEmpty, span.count > 1 || singles.count == 1 else { continue }
                for cut in 1..<original.count {
                    let parts = [String(original.prefix(cut)), String(original.dropFirst(cut))]
                    let proposed = Array(readings[span.lowerBound..<index]) + parts + readings[(index + 1)..<span.upperBound]
                    guard zip(proposed, word).allSatisfy({ characters($0.0).contains(String($0.1)) }) else { continue }
                    let choice = Split(index: index, parts: parts)
                    if let split, split != choice { return nil }
                    split = choice
                    matches.insert(word)
                }
            }
        }
        guard let split else { return nil }
        return (split, matches)
    }

    /// 每次只檢查新完成的詞尾，避免隨組字長度反覆解碼前文。
    static func refineSuffix(_ state: inout UnifiedCompositionState) {
        let n = state.readings.count
        guard (2...96).contains(n), state.currentReading.isEmpty, state.trailingReadings.isEmpty,
              state.currentCompositionCursorIndex() == n, state.selectedCandidateIndex == 0,
              state.readingRawInputs.count == n else { return }
        let readings = state.readings
        for start in max(0, n - maximumLength + 1)..<n {
            let span = start..<n
            guard !state.explicitLockedKeys.contains(where: {
                $0.start < n && start < $0.start + $0.length
            }), let (split, matches) = supportedSplit(readings, span) else { continue }
            guard zip(state.readingRawInputs, readings).allSatisfy({ SessionCtl.mapKeySequence($0.0) == $0.1 }) else { return }
            let text = PhoneticIMECore.baseDisplayedSegments(for: state).map(\.value).joined()
            guard text.count == n, text.unicodeScalars.allSatisfy(HanCharacter.contains) else { return }

            // 先讓原本的解碼器試排。若影響詞外的字，或實際選字不支持新讀法，就維持原狀。
            var trial = state
            let index = split.index
            let raw = state.readingRawInputs[index]
            let cut = split.parts[0].count
            let sources = [String(raw.prefix(cut)), String(raw.dropFirst(cut))]
            trial.rebaseOverrides(replacing: index..<(index + 1), insertedCount: 2, insertedRawInputs: sources)
            trial.readings.replaceSubrange(index...index, with: split.parts)
            trial.compositionCursorIndex = n + 1
            let output = PhoneticIMECore.baseDisplayedSegments(for: trial).map(\.value).joined()
            guard output.prefix(start) == text.prefix(start), matches.contains(String(output.dropFirst(start))),
                  permitsSplit(index, span: span, readings: readings, text: Array(text),
                               proposed: trial.readings, output: Array(output)) else { return }
            state = trial
            return
        }
    }

    private static func permitsSplit(
        _ index: Int, span: Range<Int>, readings: [String], text: [Character],
        proposed: [String], output: [Character]
    ) -> Bool {
        let start = span.lowerBound
        if span.count == 1 {
            // 雙字的證據較少，左側必須已有讀音和字形皆吻合的正頻詞。
            guard (max(0, start - maximumLength)..<(start - 1)).contains(where: { left in
                (words[readings[left..<start].joined()]?[String(text[left..<start])] ?? 0) > 0
            }) else { return false }
        }
        for left in max(0, start - maximumLength + 1)..<readings.count {
            let last = min(readings.count, left + maximumLength)
            for end in max(start + 1, left + 1)...last {
                let key = readings[left..<end].joined()
                // 兩種切法串接後的詞頻鍵相同。確認過新字形不能反過來阻擋下一次相同的輸入。
                let custom = PersonalVocabularyStore.entries(reading: key)
                let learned = UserFrequencyStore.frequencyMap(languageID: "zh-Hant", reading: key)
                if !custom.isEmpty || !learned.isEmpty {
                    let range = (left > index ? left + 1 : left)..<(end > index ? end + 1 : end)
                    let surface = String(output[range])
                    let support = learned[surface] ?? 0
                    guard learned.allSatisfy({ $0.key == surface || $0.value < support }),
                          custom.allSatisfy({ $0.surface == surface && $0.syllables.elementsEqual(proposed[range]) })
                    else { return false }
                }
                // 新詞不可從既有正頻詞中間起算，否則下一音節到來時原詞界已經遺失。
                if left < start, end <= index, (words[key]?[String(text[left..<end])] ?? 0) > 0 { return false }
                if left <= index, index < end, end - left > 1, words[key]?.contains(where: {
                    $0.key.count == end - left && ($0.value > 0 || $0.key == String(text[left..<end]))
                }) == true { return false }
            }
        }
        return true
    }

    /// 使用者曾選回短讀法時仍可在選單中改選長讀法。只替換完整詞段，不跨越其他手動選字。
    static func alternatives(for focus: ComposedSegment, in segments: [ComposedSegment],
                             state: UnifiedCompositionState) -> [CandidateEntry] {
        guard focus.languageID == "zh-Hant" else { return [] }
        let readings = state.allReadings
        let end = focus.start + focus.length
        guard end <= readings.count else { return [] }
        var result = originalCandidates(for: focus, state: state)
        for segment in segments where segment.start <= focus.start && end - segment.start < maximumLength {
            let range = segment.start..<end
            guard let (split, matches) = supportedSplit(readings, range) else { continue }
            let key = CompositionSegmentKey(start: range.lowerBound, length: range.count,
                                            reading: readings[range].joined())
            guard !state.explicitLockedKeys.contains(where: {
                $0 != key && $0.start < end && range.lowerBound < $0.start + $0.length
            }), let source = state.inputSpan(for: key), SessionCtl.mapKeySequence(source.input) == key.reading else { continue }
            var replacement = Array(readings[range])
            let offset = split.index - range.lowerBound
            replacement.replaceSubrange(offset...offset, with: split.parts)
            for text in matches.sorted() {
                result.append(CandidateEntry(text: text, languageID: focus.languageID, replacementKey: key,
                    replacementReadings: replacement, sourceRawInput: source.input, inputSpan: source))
            }
        }
        return result
    }

    /// 使用者開啟選單時，讓原本的一音讀法也能連同來源鍵一次還原。
    private static func originalCandidates(for focus: ComposedSegment, state: UnifiedCompositionState) -> [CandidateEntry] {
        guard (2...maximumLength).contains(focus.length), focus.languageID == "zh-Hant",
              focus.value.count == focus.length,
              let weight = words[focus.reading]?[focus.value],
              hasSupport(length: focus.length, weight: weight) else { return [] }
        let parts = focus.syllables(in: state.allReadings)
        let key = CompositionSegmentKey(start: focus.start, length: focus.length, reading: focus.reading)
        guard parts.count == focus.length, !state.explicitLockedKeys.contains(where: {
            $0 != key && $0.start < focus.start + focus.length && focus.start < $0.start + $0.length
        }), let span = state.inputSpan(for: key),
              SessionCtl.mapKeySequence(span.input) == focus.reading else { return [] }
        var entries: [CandidateEntry] = []
        for i in 1..<parts.count {
            let single = parts[i - 1] + parts[i]
            let values = characters(single)
            guard !values.isEmpty else { continue }
            if parts.count == 2 && values.count != 1 { continue }
            var replacement = parts
            replacement.replaceSubrange((i - 1)...i, with: [single])
            let text = SessionCtl.resolveCommittedText(allReadings: replacement)
            guard text.count == replacement.count, text.unicodeScalars.allSatisfy(HanCharacter.contains) else { continue }
            entries.append(CandidateEntry(text: text, languageID: focus.languageID, replacementKey: key,
                replacementReadings: replacement, sourceRawInput: span.input, inputSpan: span))
        }
        return entries
    }
}
