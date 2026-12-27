import AppKit

extension SessionCtl {
    var vocabularySelectionRange: Range<Int>? {
        guard let anchor = vocabularySelectionAnchor else { return nil }
        let cursor = currentCompositionCursorIndex()
        guard anchor != cursor else { return nil }
        return min(anchor, cursor)..<max(anchor, cursor)
    }

    func extendVocabularySelection(towardEnd: Bool, boundary: Bool, client: Any!) -> Bool {
        completePendingRecognition()
        adoptPreviewedSplit()
        guard !basicCandidateWindowRequested, currentReading.isEmpty else { return true }
        let cursor = currentCompositionCursorIndex()
        let anchor = vocabularySelectionAnchor ?? cursor
        let readings = allReadings
        // 只標記具有完整讀音的連續中文音節，最多八字。
        var destination = cursor
        for _ in 0..<(boundary ? 8 : 1) {
            let next = destination + (towardEnd ? 1 : -1)
            guard (0...readings.count).contains(next), abs(next - anchor) <= 8,
                  BopomofoOrderCorrection.normalize(readings[min(destination, next)]) != nil else { break }
            destination = next
        }
        guard destination != cursor else { return true }
        vocabularySelectionAnchor = destination == anchor ? nil : anchor
        moveVocabularySelectionCursor(to: destination)
        updateMarkedText(client)
        return true
    }

    func moveVocabularySelectionCursor(to destination: Int) {
        var state = unifiedState()
        guard UnifiedCompositionEngine.moveCursor(
            delta: destination - state.currentCompositionCursorIndex(), state: &state) else { return }
        applyUnifiedState(state)
        rebaseRawReplayOnCurrentState()
    }

    func saveVocabularySelection(_ client: Any!) {
        guard let range = vocabularySelectionRange, range.upperBound <= allReadings.count else { return }
        let snap = snapshot()
        let start = displayCursorLocation(forInsertionIndex: range.lowerBound, segments: snap.displayedSegments)
        let end = displayCursorLocation(forInsertionIndex: range.upperBound, segments: snap.displayedSegments)
        guard start >= 0, end > start,
              let textRange = Range(NSRange(location: start, length: end - start), in: snap.markedText) else {
            NSSound.beep()
            return
        }
        let entry = PersonalVocabularyStore.Entry(syllables: Array(allReadings[range]),
            surface: String(snap.markedText[textRange]), priority: 200)
        do {
            try PersonalVocabularyStore.addPhrase(entry)
            vocabularySelectionAnchor = nil
            var state = unifiedState()
            let phrase = ComposedSegment(languageID: Self.traditionalChineseProvider.languageID,
                reading: entry.reading, value: entry.surface, start: range.lowerBound, length: range.count)
            state.confirmSegments([phrase], replacing: range)
            applyUnifiedState(state)
            rebaseRawReplayOnCurrentState()
            updateMarkedText(client)
        } catch {
            NSSound.beep()
        }
    }
}
