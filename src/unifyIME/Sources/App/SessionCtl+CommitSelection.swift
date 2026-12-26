import AppKit
import Carbon
import InputMethodKit
import UserNotifications


extension SessionCtl {
    var composingBuffer: String {
        snapshot().markedText
    }

    func finalizePendingReadingForCommit() {
        var state = unifiedState()
        UnifiedCompositionEngine.finalizePendingReadingForCommit(state: &state)
        applyUnifiedState(state)
        rebaseRawReplayOnCurrentState()
    }

    func handleBackspace() {
        traceState("handleBackspace.entry")
        var state = unifiedState()
        UnifiedCompositionEngine.pressBackspace(state: &state)
        applyUnifiedState(state)
        rebaseRawReplayOnCurrentState()
        traceState("handleBackspace.exit")
    }

    func handleDeleteForward() {
        traceState("handleDeleteForward.entry")
        appendFocusedTrace("handleDeleteForward.before cursor=\(currentCompositionCursorIndex()) readings=\(readings.joined(separator: "/")) current=\(currentReading) composing=\(composingBuffer)")
        let deleteIndex = max(0, min(readings.count, currentCompositionCursorIndex()))
        appendFocusedTrace("handleDeleteForward.deleteIndex=\(deleteIndex) readingsCount=\(readings.count)")
        var state = unifiedState()
        UnifiedCompositionEngine.pressDeleteForward(state: &state)
        applyUnifiedState(state)
        rebaseRawReplayOnCurrentState()
        appendFocusedTrace("handleDeleteForward.after cursor=\(currentCompositionCursorIndex()) readings=\(readings.joined(separator: "/")) current=\(currentReading) composing=\(composingBuffer)")
        traceState("handleDeleteForward.exit")
    }

    func commitCurrentComposition(_ client: Any!, reason: String, waitForModel: Bool = false) {
        traceState("commitCurrentComposition.before reason=\(reason)")
        guard hasComposition else { return }
        lastCommitReason = reason
        guard let input = client as? IMKTextInput else { return }
        vocabularySelectionAnchor = nil
        completePendingRecognition()
        finalizePendingReadingForCommit()
        let snap = snapshot()
        let output = resolveCommitModel(snap.markedText, input: input, waitForModel: waitForModel)
        let replaceRange = currentMarkedRange(for: client)
        let candidates = snap.candidateEntries.map(\.text)
        let selectedValue = candidates.indices.contains(selectedCandidateIndex) ? candidates[selectedCandidateIndex] : "nil"
        let focusTrace: String
        if let focus = snap.focusedSegment {
            focusTrace = "focusStart=\(focus.start) focusLength=\(focus.length) focusReading=\(focus.reading) focusValue=\(focus.value)"
        } else {
            focusTrace = "focus=nil"
        }
        appendFocusedTrace("commit.sync reason=\(reason) selectedIndex=\(selectedCandidateIndex) selectedValue=\(selectedValue) candidateMode=\(candidateMode) output=\(output) markedText=\(snap.markedText) \(focusTrace) candidates=\(candidates.joined(separator: "|"))")
        appendRuntimeTrace("commitCurrentComposition output=\(output) rawBuffer=\(rawInputBuffer)")

        // 自動提交不記為使用者選字；提交前須清除原始按鍵及延遲重播。
        resetRawReplayState()
        readings = []
        trailingReadings = []
        currentReading = ""
        compositionCursorIndex = nil
        rawReadingSymbols = []
        selectedCandidateIndex = 0
        selectedCandidateEntryHint = nil
        candidateMode = false
        basicCandidateWindowRequested = false
        segmentOverrides = [:]
        explicitLockedKeys = []
        previewSegmentOverrides = [:]
        mergedCompositionActive = false
        pendingMergeWorkItem?.cancel()
        pendingMergeWorkItem = nil
        targetState = MultiTargetCompositionState(targets: CompositionLanguageRegistry.targets)
        recentEvents.removeAll()
        clearCompositionUndoStack()
        clearMarkedText(client)
        publishIMEState("")

        input.insertText(output, replacementRange: replaceRange)
        recentText.append(output)
        resetSelectionSentenceTracking()
        traceState("commitCurrentComposition.after reason=\(reason)")
    }

    enum CandidateConfirmResult {
        case failed
        case confirmed
        case confirmedAndReachedEnd
    }

    /// Unified entry point: lock the chosen candidate, optionally advance cursor to next segment.
    /// Returns `.confirmedAndReachedEnd` when advance moves past the last segment (caller should auto-commit).
    @discardableResult
    func applyCandidateSelection(index: Int, advance: Bool, learnSelection: Bool = true) -> CandidateConfirmResult {
        let snap = snapshot()
        let candidates = snap.candidateEntries.map(\.text)
        guard snap.candidateEntries.indices.contains(index),
              let focus = CompositionPresentationBuilder.segment(
                for: snap.candidateEntries[index], in: snap.presentation.baseSegments
              ) else { return .failed }
        let selectionReadings = allReadings
        let selectionSegments = snap.displayedSegments
        let selectionText = snap.markedText
        let selectionEntries = snap.candidateEntries
        let entry = snap.candidateEntries[index]
        let chosen = entry.text
        if let span = entry.inputSpan, unifiedState().inputSpan(for: entry.replacementKey) != span {
            return .failed
        }
        let candidateTrace = candidates.joined(separator: "|")
        appendFocusedTrace("commitCandidate.before focusStart=\(focus.start) focusLength=\(focus.length) focusReading=\(focus.reading) focusValue=\(focus.value) chosen=\(chosen) advance=\(advance) candidates=\(candidateTrace)")
        var state = unifiedState()
        let focusRange = focus.start..<(focus.start + focus.length)
        let chosenSegments = PredictionSnapshot.materializeSelection(
            entry: entry, focus: focus, baseSegments: snap.presentation.baseSegments, readings: state.allReadings
        )
        let previewSegments = chosenSegments.filter { segment in
            let segmentRange = segment.start..<(segment.start + segment.length)
            return segmentRange.lowerBound < focusRange.upperBound && focusRange.lowerBound < segmentRange.upperBound
        }
        if let replacement = entry.replacementReadings {
            let range = entry.replacementKey.start..<(entry.replacementKey.start + entry.replacementKey.length)
            guard state.currentReading.isEmpty, !replacement.isEmpty,
                  range.lowerBound >= 0, range.upperBound <= state.allReadings.count else { return .failed }
            state.readings = state.allReadings
            state.trailingReadings = []
            let rawInputs = replacement.count == 1
                ? [entry.inputSpan?.input ?? entry.sourceRawInput ?? UnifiedCompositionState.sourceInput(for: replacement[0])]
                : replacement.map(UnifiedCompositionState.sourceInput(for:))
            guard rawInputs.joined() == (entry.inputSpan?.input ?? entry.sourceRawInput ?? rawInputs.joined()) else { return .failed }
            state.rebaseOverrides(replacing: range, insertedCount: replacement.count, insertedRawInputs: rawInputs)
            state.readings.replaceSubrange(range, with: replacement)
            let newKey = CompositionSegmentKey(start: range.lowerBound, length: replacement.count,
                reading: replacement.joined())
            state.segmentOverrides[newKey] = chosen
            state.explicitLockedKeys.insert(newKey)
            state.compositionCursorIndex = range.lowerBound + replacement.count
            state.rawReadingSymbols = state.readings.joined().map(String.init)
        } else if previewSegments.isEmpty {
            state.segmentOverrides[entry.replacementKey] = chosen
            state.explicitLockedKeys.insert(entry.replacementKey)
        } else {
            applyLockedPreviewSegments(previewSegments, replacingRange: focusRange, to: &state)
        }
        state.selectedCandidateIndex = 0

        var reachedEnd = false
        if advance {
            // 從實際選取範圍前進，雙側模式不能固定從左側計算。
            state.compositionCursorIndex = entry.replacementReadings.map {
                entry.replacementKey.start + $0.count
            } ?? (focus.start + focus.length)
            // Re-predict after commit to get updated segments, then advance.
            let updatedPrediction = UnifiedCompositionEngine.predict(state)
            reachedEnd = UnifiedCompositionEngine.advanceCursorToNextSegment(
                segments: updatedPrediction.presentation.displayedSegments,
                state: &state
            )
        }

        applyUnifiedState(state)
        mergedCompositionActive = false
        detectedEnglishCandidates = []
        previewSegmentOverrides = entry.replacementReadings != nil ? [:] : Dictionary(uniqueKeysWithValues: previewSegments.map {
            (CompositionSegmentKey(start: $0.start, length: $0.length, reading: $0.reading), $0.value)
        })
        invalidateSnapshot()
        rebaseRawReplayOnCurrentState()
        let updatedSnap = snapshot()
        let overrideTrace = state.segmentOverrides.map { "\($0.key.start):\($0.key.length):\($0.key.reading)=\($0.value)" }.sorted().joined(separator: "|")
        let segmentTrace = updatedSnap.displayedSegments.map { "\($0.start):\($0.length):\($0.reading)=\($0.value)" }.joined(separator: " || ")
        appendFocusedTrace("commitCandidate.after advance=\(advance) reachedEnd=\(reachedEnd) overrides=\(overrideTrace) segments=\(segmentTrace)")
        if learnSelection {
            logUserSelection(
                allReadings: selectionReadings,
                entry: entry,
                candidates: candidates,
                candidateEntries: selectionEntries,
                displayedSegments: selectionSegments,
                compositionText: selectionText,
                chosenIndex: index,
                chosen: chosen
            )
            UserFrequencyStore.record(languageID: entry.languageID,
                reading: entry.replacementReadings?.joined() ?? entry.replacementKey.reading, surface: chosen)
        }
        selectedCandidateIndex = 0
        candidateMode = false
        return reachedEnd ? .confirmedAndReachedEnd : .confirmed
    }

    func didChooseCandidate(index: Int) {
        let snap = snapshot()
        let focusTrace: String
        if let focus = snap.focusedSegment {
            focusTrace = "focusStart=\(focus.start) focusLength=\(focus.length) focusReading=\(focus.reading) focusValue=\(focus.value)"
        } else {
            focusTrace = "focus=nil"
        }
        appendFocusedTrace("didChooseCandidate uiIndex=\(index) selectedBefore=\(selectedCandidateIndex) candidateModeBefore=\(candidateMode) \(focusTrace)")
        appendFocusedTrace("didChooseCandidate applyIndex=\(index)")
        pushCompositionUndoSnapshot()
        let result = applyCandidateSelection(index: index, advance: false)
        guard result != .failed else { return }
        candidateMode = false
        basicCandidateWindowRequested = false
        if let client = self.client() {
            updateMarkedText(client)
        }
    }

    func logUserSelection(
        allReadings: [String],
        entry: CandidateEntry,
        candidates: [String],
        candidateEntries: [CandidateEntry],
        displayedSegments: [ComposedSegment],
        compositionText: String,
        chosenIndex: Int,
        chosen: String
    ) {
        guard isSelectionLoggingEnabled else { return }
        let focus = entry.replacementKey
        let top1 = candidates.first ?? ""
        let focusEnd = focus.start + focus.length
        let precedingValues = displayedSegments
            .filter { $0.start + $0.length <= focus.start }
            .map(\.value)
        let followingSegments = displayedSegments
            .filter { $0.start >= focusEnd }
        let followingValues = followingSegments.map(\.value)
        let followingReadings = Array(allReadings.dropFirst(min(focusEnd, allReadings.count)))
        let tokenLanguages = allReadings.indices.map { index in
            displayedSegments.first(where: {
                $0.start <= index && index < $0.start + $0.length
            })?.languageID ?? Self.traditionalChineseProvider.languageID
        }
        let segmentPayloads: [[String: Any]] = displayedSegments.map { segment in
            [
                "language_id": segment.languageID,
                "reading": segment.reading,
                "surface": segment.value,
                "start": segment.start,
                "length": segment.length,
            ]
        }
        let contextValues = allReadings + displayedSegments.map(\.value) + candidates
        let containsLatin = contextValues.contains { value in
            value.unicodeScalars.contains { scalar in
                (65...90).contains(Int(scalar.value)) || (97...122).contains(Int(scalar.value))
            }
        }
        selectionSequence += 1
        let payload: [String: Any] = [
            "schema_version": 2,
            "event_id": UUID().uuidString,
            "session_id": selectionSessionID,
            "sentence_id": selectionSentenceID,
            "selection_sequence": selectionSequence,
            "timestamp": ISO8601DateFormatter().string(from: Date()),
            "record_source": "runtime_user_selection",
            "language_id": entry.languageID,
            "reading": entry.replacementReadings?.joined() ?? focus.reading,
            "surface": chosen,
            "chosen_index": chosenIndex,
            "top1": top1,
            "top1_changed": top1 != chosen,
            "candidates": Array(candidates.prefix(visibleCandidateLimit)),
            "candidate_languages": Array(candidateEntries.map(\.languageID).prefix(visibleCandidateLimit)),
            "span_start": focus.start,
            "span_length": focus.length,
            "all_readings": allReadings,
            "token_languages": tokenLanguages,
            "preceding_values": Array(precedingValues.suffix(3)),
            "following_readings": followingReadings,
            "following_values": Array(followingValues.prefix(3)),
            "composition_text": compositionText,
            "segments": segmentPayloads,
            "mixed_context": containsLatin,
        ]
        appendJSONL(payload, to: userSelectionLogURL)
        if top1 != chosen {
            appendJSONL(payload, to: regressionBacklogURL)
        }
    }
}
