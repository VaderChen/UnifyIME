import AppKit
import Carbon
import InputMethodKit
import UserNotifications


extension SessionCtl {
    static func mapKeySequence(_ chars: String) -> String? {
        guard !chars.isEmpty else { return nil }
        var mapped = String.UnicodeScalarView()
        for byte in chars.utf8 {
            guard let symbol = bopomofoKeys[Int(byte)] else { return nil }
            mapped.append(symbol)
        }
        return String(mapped)
    }

    /// 依 ASCII 鍵碼直接查注音符號，供逐鍵路徑使用。
    private static let bopomofoKeys: [Unicode.Scalar?] = {
        var table = [Unicode.Scalar?](repeating: nil, count: 256)
        for (key, symbol) in bopomofoMap { table[Int(key.utf8.first!)] = symbol.unicodeScalars.first }
        return table
    }()

    /// 讀音逐一拆成注音符號。內容全是注音時不必做字素切分。
    static func readingSymbols(_ readings: [String]) -> [String] {
        let joined = readings.joined()
        guard joined.unicodeScalars.allSatisfy({ BopomofoOrderCorrection.group(of: $0) != nil }) else {
            return joined.map { String($0) }
        }
        return joined.unicodeScalars.map { String($0) }
    }

    static func resolveCandidates(for buffer: String) -> [String] {
        traditionalChineseProvider.resolveCandidates(for: buffer)
    }

    static func isDisplayableCandidate(_ candidate: String) -> Bool {
        LexiconStore.isDisplayableCandidate(candidate)
    }

    static func shouldAutoCommit(current: String, incoming: String) -> Bool {
        false
    }

    static func shouldFinalizeCurrentReading(current: String, incoming: String) -> Bool {
        guard !current.isEmpty else { return false }
        guard incoming.unicodeScalars.count == 1, let scalar = incoming.unicodeScalars.first else { return false }
        if BopomofoOrderCorrection.isTone(scalar) {
            let currentState = analyzeSyllablePrefix(current)
            let continuedState = analyzeSyllablePrefix(current + incoming)
            if continuedState.possible {
                return false
            }
            return currentState.complete
        }
        guard BopomofoOrderCorrection.group(of: scalar) != nil else { return false }
        let currentState = analyzeSyllablePrefix(current)
        guard currentState.complete else { return false }
        let continuedState = analyzeSyllablePrefix(current + incoming)
        return !continuedState.possible
            || BopomofoOrderCorrection.hasSyllableBoundary(before: incoming, after: current)
    }

    struct SyllablePrefixState {
        let possible: Bool
        let complete: Bool
    }

    static func analyzeSyllablePrefix(_ reading: String) -> SyllablePrefixState {
        let impossible = SyllablePrefixState(possible: false, complete: false)
        let complete = SyllablePrefixState(possible: true, complete: true)
        var symbols = reading.unicodeScalars[...]
        if let last = symbols.last, BopomofoOrderCorrection.isTone(last) {
            // 聲調只能接在完整音節之後。
            symbols = symbols.dropLast()
            let base = analyzeToneless(symbols)
            return base.complete ? complete : impossible
        }
        return analyzeToneless(symbols)

        func analyzeToneless(_ symbols: Substring.UnicodeScalarView) -> SyllablePrefixState {
            var rest = symbols
            guard let first = rest.first else { return impossible }
            if BopomofoOrderCorrection.group(of: first) == 0 {
                rest = rest.dropFirst()
                if rest.isEmpty { return .init(possible: true, complete: ("ㄓ"..."ㄙ").contains(first)) }
            }
            guard let next = rest.popFirst() else { return impossible }
            switch BopomofoOrderCorrection.group(of: next) {
            case 1:
                guard let final = rest.popFirst() else { return complete }
                return rest.isEmpty && finals(after: next).contains(final) ? complete : impossible
            case 2: return rest.isEmpty ? complete : impossible
            default: return impossible
            }
        }

        func finals(after medial: Unicode.Scalar) -> String.UnicodeScalarView {
            switch medial {
            case "ㄧ": return "ㄚㄛㄝㄠㄡㄢㄣㄤㄥ".unicodeScalars
            case "ㄨ": return "ㄚㄛㄞㄟㄢㄣㄤㄥ".unicodeScalars
            default: return "ㄝㄢㄣㄥ".unicodeScalars
            }
        }
    }

    static func resolveCommittedText(allReadings: [String]) -> String {
        if let protected = protectedSegments(for: allReadings) {
            return protected.map(\.value).joined()
        }
        return resolveWalk(allReadings).map(\.value).joined()
    }

    // 追加、預覽和候選窗常在同一個按鍵事件內查詢相同的音節。
    // 只快取詞庫解碼，不儲存前文、游標或使用者鎖定狀態。
    private struct WalkKey: Hashable {
        let readings: [String]
        let frequencyRevision: UInt64
        let vocabularyGeneration: UInt64
        let mode: CandidateEngineMode
        let hasCommitModel: Bool
    }
    private static let recentWalks = BoundedLRUCache<WalkKey, [ComposedSegment]>(capacity: 64)

    static func resolveWalk(_ readings: [String]) -> [ComposedSegment] {
        guard !readings.isEmpty else { return [] }
        let key: WalkKey? = !isRuntimeTraceEnabled && readings.count <= 96
            ? WalkKey(readings: readings, frequencyRevision: UserFrequencyStore.revision(for: traditionalChineseProvider.languageID),
                      vocabularyGeneration: PersonalVocabularyStore.generation, mode: currentCandidateEngineMode,
                      hasCommitModel: CommitModel.shared != nil)
            : nil
        if let key, let known = recentWalks.value(for: key) { return known }
        let result = traditionalChineseProvider.resolveComposition(
            tokens: readings.map { InputToken(languageID: traditionalChineseProvider.languageID, rawValue: $0) }
        )
        if let key { recentWalks.store(result, for: key) }
        return result
    }

    var hasIncompleteCurrentReading: Bool {
        !currentReading.isEmpty && !Self.analyzeSyllablePrefix(currentReading).complete
    }

    func protectedSegmentsRespectingOverrides(for allReadings: [String]) -> [ComposedSegment]? {
        guard !allReadings.isEmpty else { return nil }
        guard allReadings.allSatisfy({ Self.numericProtectedValue(for: $0) != nil }) else { return nil }
        let values = allReadings.enumerated().compactMap { index, reading -> ComposedSegment? in
            let key = CompositionSegmentKey(start: index, length: 1, reading: reading)
            let lockedValue: String?
            if explicitLockedKeys.contains(key) {
                lockedValue = segmentOverrides[key]
            } else {
                lockedValue = nil
            }
            guard let value = lockedValue ?? Self.numericProtectedValue(for: reading) else { return nil }
            return ComposedSegment(
                languageID: Self.traditionalChineseProvider.languageID,
                reading: reading,
                value: value,
                start: index,
                length: 1
            )
        }
        return values.count == allReadings.count ? values : nil
    }

    static func protectedSegments(for allReadings: [String]) -> [ComposedSegment]? {
        guard !allReadings.isEmpty else { return nil }
        guard allReadings.allSatisfy({ numericProtectedValue(for: $0) != nil }) else { return nil }
        let values = allReadings.enumerated().compactMap { index, reading -> ComposedSegment? in
            guard let value = numericProtectedValue(for: reading) else { return nil }
            return ComposedSegment(
                languageID: traditionalChineseProvider.languageID,
                reading: reading,
                value: value,
                start: index,
                length: 1
            )
        }
        return values.count == allReadings.count ? values : nil
    }

    static func numericProtectedValue(for reading: String) -> String? {
        switch reading {
        case "ㄧ", "ㄧ˙", "ㄧˋ", "ㄧˊ": return "一"
        case "ㄦˋ": return "二"
        case "ㄙㄢ", "ㄙㄢ˙": return "三"
        case "ㄙˋ": return "四"
        case "ㄨˇ": return "五"
        case "ㄌㄧㄡˋ": return "六"
        case "ㄑㄧ": return "七"
        case "ㄅㄚ": return "八"
        case "ㄐㄧㄡˇ": return "九"
        case "ㄌㄧㄥˊ": return "零"
        default: return nil
        }
    }

    static func manualSegments(for readings: [String], targetText: String) -> [ComposedSegment]? {
        func consumePrefix(_ text: String, count: Int) -> String {
            String(text.dropFirst(count))
        }

        func resolve(readings: ArraySlice<String>, target: String, start: Int) -> [ComposedSegment]? {
            if readings.isEmpty { return target.isEmpty ? [] : nil }
            guard !target.isEmpty else { return nil }

            let readingArray = Array(readings)
            for spanLength in stride(from: readingArray.count, through: 1, by: -1) {
                let chunk = Array(readingArray.prefix(spanLength))
                let combinedReading = chunk.joined()
                var candidates = resolveCandidates(for: combinedReading)
                let fallback = resolveWalk(chunk).map(\.value).joined()
                if !fallback.isEmpty, !candidates.contains(fallback) {
                    candidates.append(fallback)
                }
                for candidate in candidates where target.hasPrefix(candidate) {
                    let remainder = consumePrefix(target, count: candidate.count)
                    if let tail = resolve(
                        readings: readings.dropFirst(spanLength),
                        target: remainder,
                        start: start + spanLength
                    ) {
                        let segment = ComposedSegment(
                            languageID: traditionalChineseProvider.languageID,
                            reading: combinedReading,
                            value: candidate,
                            start: start,
                            length: spanLength
                        )
                        return [segment] + tail
                    }
                }
            }
            return nil
        }

        return resolve(readings: ArraySlice(readings), target: targetText, start: 0)
    }

    @discardableResult
    func moveFocus(delta: Int) -> Bool {
        guard currentReading.isEmpty else { return false }
        guard !allReadings.isEmpty else { return false }
        let currentIndex = currentCompositionCursorIndex()
        let next = max(0, min(allReadings.count, currentIndex + delta))
        compositionCursorIndex = next
        selectedCandidateIndex = 0
        candidateMode = false
        return next != currentIndex
    }
}
