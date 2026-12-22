import AppKit
import Carbon
import InputMethodKit
import UserNotifications


extension SessionCtl {
    static func mapKeySequence(_ chars: String) -> String? {
        guard !chars.isEmpty else { return nil }
        var mapped = ""
        for character in chars {
            guard let symbol = bopomofoMap[String(character)] else { return nil }
            mapped += symbol
        }
        return mapped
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
        if toneMarks.contains(scalar) {
            let currentState = analyzeSyllablePrefix(current)
            let continuedState = analyzeSyllablePrefix(current + incoming)
            if continuedState.possible {
                return false
            }
            return currentState.complete
        }
        guard syllableStarters.contains(scalar) else { return false }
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
        guard !reading.isEmpty else { return .init(possible: false, complete: false) }
        let chars = reading.map(String.init)
        let toneCount = chars.filter { toneMarks.contains($0.unicodeScalars.first!) }.count
        if toneCount > 1 { return .init(possible: false, complete: false) }
        if toneCount == 1 {
            guard let last = chars.last,
                  toneMarks.contains(last.unicodeScalars.first!),
                  chars.count > 1 else {
                return .init(possible: false, complete: false)
            }
            let base = chars.dropLast().joined()
            let baseState = analyzeSyllablePrefix(base)
            return .init(possible: baseState.complete, complete: baseState.complete)
        }

        var index = 0
        let onset: String?
        if let first = chars.first, initials.contains(first.unicodeScalars.first!) {
            onset = first
            index = 1
        } else {
            onset = nil
        }

        let remain = Array(chars[index...])
        if remain.isEmpty {
            if let onset {
                return .init(possible: true, complete: syllabicInitialSet.contains(onset))
            }
            return .init(possible: false, complete: false)
        }

        if let first = remain.first, medialSet.contains(first) {
            if remain.count == 1 {
                return .init(possible: true, complete: true)
            }
            guard remain.count == 2, let allowed = allowedFinalsAfterMedial[first], allowed.contains(remain[1]) else {
                return .init(possible: false, complete: false)
            }
            return .init(possible: true, complete: true)
        }

        if remain.count == 1, finalSet.contains(remain[0]) {
            return .init(possible: true, complete: true)
        }

        return .init(possible: false, complete: false)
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
