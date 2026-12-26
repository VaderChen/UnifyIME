import AppKit
import Carbon
import InputMethodKit
import UserNotifications


extension SessionCtl {
    var hasComposition: Bool {
        !readings.isEmpty || !currentReading.isEmpty || !rawInputTokens.isEmpty
    }

    var allReadings: [String] {
        if trailingReadings.isEmpty { return readings }
        if readings.isEmpty { return trailingReadings }
        return readings + trailingReadings
    }

    var joinedReading: String {
        allReadings.joined()
    }

    var activeCandidates: [String] {
        let final = snapshot().candidateEntries.map(\.text)
        appendRuntimeTrace("activeCandidates readings=\(allReadings.joined(separator: "/")) current=\(currentReading) final=\(final.joined(separator: "|"))")
        return final
    }

    var activeCandidateEntries: [CandidateEntry] {
        let final = snapshot().candidateEntries
        appendRuntimeTrace("activeCandidates readings=\(allReadings.joined(separator: "/")) current=\(currentReading) final=\(final.map(\.text).joined(separator: "|"))")
        return final
    }

    static func actualCandidateCursorIndex(cursor: Int, totalReadings: Int) -> Int {
        guard totalReadings > 0 else { return 0 }
        if cursor >= totalReadings {
            return totalReadings - 1
        }
        if cursor > 0 {
            return cursor - 1
        }
        return 0
    }

    static func candidatesAtReadingLocation(in readings: [String], readingIndex: Int) -> [String] {
        guard !readings.isEmpty else { return [] }
        let target = max(0, min(readings.count - 1, readingIndex))
        var spans: [(start: Int, end: Int, combined: String)] = []
        for start in stride(from: target, through: 0, by: -1) {
            var combined = ""
            for end in start..<readings.count {
                combined += readings[end]
                if start <= target && target < (end + 1) {
                    spans.append((start, end + 1, combined))
                }
            }
        }
        spans.sort {
            let lhsLength = $0.end - $0.start
            let rhsLength = $1.end - $1.start
            if lhsLength != rhsLength { return lhsLength > rhsLength }
            return $0.start > $1.start
        }
        var merged: [String] = []
        for span in spans {
            let candidates = resolveCandidates(for: span.combined)
            guard candidates != [span.combined] else { continue }
            for value in candidates where !merged.contains(value) {
                merged.append(value)
            }
        }
        return merged
    }

    static func candidatesCoveringFocus(in readings: [String], focus: ComposedSegment) -> [String] {
        guard !readings.isEmpty else { return [] }
        let focusStart = focus.start
        let focusEnd = focus.start + focus.length
        var merged: [String] = []

        // Match refCode behavior more closely: exact candidates for the focused
        // segment should come first, before any overlapping shorter/longer spans.
        var exactFocusCandidates = resolveCandidates(for: focus.reading)
        if focus.length == 1, exactFocusCandidates == [focus.reading] {
            // 第一聲沒有字，表示省略了聲調。列出同音節的常用字。
            exactFocusCandidates = MixedSegmentation.commonCharacters(forToneless: focus.reading) + [focus.reading]
        }
        appendFocusedTrace("focus.resolve readings=\(readings.joined(separator: "/")) focus=\(focus.start):\(focus.length):\(focus.reading)=\(focus.value) exact=\(exactFocusCandidates.joined(separator: "|"))")
        if exactFocusCandidates != [focus.reading] {
            for value in exactFocusCandidates where !merged.contains(value) {
                merged.append(value)
            }
        }

        // Match vChewing / 小麥注音 span behavior more closely:
        // when the focused span is a single syllable, only expose that
        // syllable's own candidates. Do not let longer overlapping phrases
        // compete with a single-syllable selection.
        if focus.length == 1 {
            appendFocusedTrace("focus.resolve singleSyllable candidates=\(merged.joined(separator: "|")) overlappingSpans=excluded")
            return merged
        }

        for start in stride(from: focusStart, through: 0, by: -1) {
            var combined = ""
            for end in start..<readings.count {
                combined += readings[end]
                let segmentEnd = end + 1
                let coversFocus = start < focusEnd && segmentEnd > focusStart
                guard coversFocus else { continue }
                let candidates = resolveCandidates(for: combined)
                guard candidates != [combined] else { continue }
                for value in candidates where !merged.contains(value) {
                    merged.append(value)
                }
            }
        }

        appendFocusedTrace("focus.resolve multiSyllable candidates=\(merged.joined(separator: "|"))")
        return merged
    }

    static func rankCandidates(
        _ candidates: [String],
        allReadings: [String],
        combinedReading: String,
        spanLength: Int,
        precedingValues: [String],
        followingReadings: [String],
        focusedReading: String
    ) -> [String] {
        let tokens = allReadings.map { InputToken(languageID: traditionalChineseProvider.languageID, rawValue: $0) }
        let start = allReadings.count - followingReadings.count - spanLength
        guard start >= 0, start + spanLength <= tokens.count,
              tokens[start..<(start + spanLength)].map(\.rawValue).joined() == combinedReading else { return candidates }
        return rankCandidateSpan(candidates, tokens: tokens, start: start, length: spanLength,
            precedingValues: precedingValues, limit: candidates.count)
    }

    static func rankCandidateSpan(_ candidates: [String], tokens: [InputToken], start: Int,
                                  length: Int, precedingValues: [String], limit: Int) -> [String] {
        guard let input = CandidateScoringInput.make(candidates: candidates, tokens: tokens,
            start: start, length: length, precedingValues: precedingValues) else { return [] }
        return candidateRanker.ranked(units: input.units, context: input.context, limit: limit).map(\.unit.surface)
    }
}
