import AppKit
import Carbon
import InputMethodKit
import UserNotifications


extension SessionCtl {
    func rawReplayCacheKey(for tokens: ArraySlice<String>) -> String {
        tokens.joined(separator: "\u{1F}")
    }
    func rawReplayCacheKey(for tokens: [String]) -> String {
        tokens.joined(separator: "\u{1F}")
    }

    func cacheRawReplayState(_ state: MultiTargetCompositionState, for tokens: [String]) {
        let key = rawReplayCacheKey(for: tokens)
        guard !key.isEmpty else { return }
        if rawReplayStateCache[key] == nil {
            rawReplayCacheOrder.append(key)
        }
        rawReplayStateCache[key] = state
        while rawReplayCacheOrder.count > rawReplayCacheLimit {
            rawReplayStateCache.removeValue(forKey: rawReplayCacheOrder.removeFirst())
        }
    }

    func makeCompositionUndoSnapshot() -> CompositionUndoSnapshot {
        CompositionUndoSnapshot(
            readings: readings,
            trailingReadings: trailingReadings,
            currentReading: currentReading,
            compositionCursorIndex: compositionCursorIndex,
            rawReadingSymbols: rawReadingSymbols,
            rawInputTokens: rawInputTokens,
            selectedCandidateEntryHint: selectedCandidateEntryHint,
            selectedCandidateIndex: selectedCandidateIndex,
            candidateMode: candidateMode,
            candidateUI: candidateUI,
            segmentOverrides: segmentOverrides,
            explicitLockedKeys: explicitLockedKeys,
            previewSegmentOverrides: previewSegmentOverrides,
            mergedCompositionActive: mergedCompositionActive,
            detectedEnglishCandidates: detectedEnglishCandidates,
            targetState: targetState,
            replayedRawTokenCount: replayedRawTokenCount,
            rawReplayBaseline: rawReplayBaseline,
            cachedRawInputBuffer: cachedRawInputBuffer
        )
    }

    func pushCompositionUndoSnapshot() {
        compositionUndoStack.append(makeCompositionUndoSnapshot())
        if compositionUndoStack.count > 128 {
            compositionUndoStack.removeFirst(compositionUndoStack.count - 128)
        }
    }

    func clearCompositionUndoStack() {
        compositionUndoStack = []
    }

    func resetSelectionSentenceTracking() {
        selectionSentenceID = UUID().uuidString
        selectionSequence = 0
    }

    func restorePreviousCompositionStep(client: Any!) -> Bool {
        guard let snapshot = compositionUndoStack.popLast() else { return false }
        pendingRawReplayWorkItem?.cancel()
        pendingRawReplayWorkItem = nil
        pendingMergeWorkItem?.cancel()
        pendingMergeWorkItem = nil
        invalidateSnapshot()
        readings = snapshot.readings
        trailingReadings = snapshot.trailingReadings
        currentReading = snapshot.currentReading
        compositionCursorIndex = snapshot.compositionCursorIndex
        rawReadingSymbols = snapshot.rawReadingSymbols
        rawInputTokens = snapshot.rawInputTokens
        selectedCandidateEntryHint = snapshot.selectedCandidateEntryHint
        selectedCandidateIndex = snapshot.selectedCandidateIndex
        candidateMode = snapshot.candidateMode
        candidateUI = snapshot.candidateUI
        segmentOverrides = snapshot.segmentOverrides
        explicitLockedKeys = snapshot.explicitLockedKeys
        previewSegmentOverrides = snapshot.previewSegmentOverrides
        mergedCompositionActive = snapshot.mergedCompositionActive
        detectedEnglishCandidates = snapshot.detectedEnglishCandidates
        targetState = snapshot.targetState
        replayedRawTokenCount = snapshot.replayedRawTokenCount
        rawReplayBaseline = snapshot.rawReplayBaseline
        rawReplayStateCache = [:]
        rawReplayCacheOrder = []
        cachedRawInputBuffer = snapshot.cachedRawInputBuffer
        suppressCommitUntil = Date.distantPast
        // 快照可能取自延後辨識之前；復原後重新排程，讓下一次提交仍能完成辨識。
        if !mergedCompositionActive { scheduleMergeCheck() }
        if hasComposition {
            updateMarkedText(client)
        } else {
            clearMarkedText(client)
        }
        return true
    }
    func traceState(_ label: String) {
        guard isRuntimeTraceEnabled else { return }
        appendRuntimeTrace(
            "\(label) build=\(runtimeBuildTag) hasComposition=\(hasComposition) cursor=\(currentCompositionCursorIndex()) readings=\(readings.joined(separator: "/")) trailing=\(trailingReadings.joined(separator: "/")) current=\(currentReading) rawBuffer=\(rawInputBuffer) composing=\(composingBuffer) selected=\(selectedCandidateIndex) candidateMode=\(candidateMode) recentEvents=\(recentEvents.count) pendingRaw=\(pendingRawCommitReason)"
        )
    }

    static let bopomofoGarbageSet = CharacterSet(charactersIn: "ㄅㄆㄇㄈㄉㄊㄋㄌㄍㄎㄏㄐㄑㄒㄓㄔㄕㄖㄗㄘㄙㄧㄨㄩㄚㄛㄜㄝㄞㄟㄠㄡㄢㄣㄤㄥㄦˇˋˊ˙")

    /// Schedule merge check to run after a short delay. Avoids blocking the keystroke handler.
    func scheduleMergeCheck() {
        pendingMergeWorkItem?.cancel()
        // Quick pre-check: skip scheduling if no English chars in buffer
        guard rawInputBuffer.unicodeScalars.contains(where: { englishMergeTriggerSet.contains($0) }) else { return }
        let item = DispatchWorkItem { [weak self] in
            guard let self else { return }
            self.pendingMergeWorkItem = nil
            self.recomputeRawSpanMerge()
            if self.mergedCompositionActive {
                self.refreshMarkedTextIfPossible()
            }
        }
        pendingMergeWorkItem = item
        DispatchQueue.main.asyncAfter(deadline: .now() + currentPauseRecognitionMode.interval, execute: item)
    }

    func flushPendingMerge() {
        guard pendingMergeWorkItem != nil else { return }
        pendingMergeWorkItem?.cancel()
        pendingMergeWorkItem = nil
        recomputeRawSpanMerge()
    }

    /// 等候停頓的混打辨識會得到的組字，不改變目前狀態。沒有等候中的辨識，或辨識後不必更動時傳回 nil。
    func pendingMergedState() -> UnifiedCompositionState? {
        pendingMergeWorkItem == nil ? nil : resolveRawSpans()?.materializedState
    }

    private func resolveRawSpans() -> MixedCompositionResolution? {
        guard rawInputBuffer.unicodeScalars.contains(where: { englishMergeTriggerSet.contains($0) }) else { return nil }
        // 前文在組字期間不變，只向應用程式讀取一次。
        if precedingEnglish == nil, let input = client() ?? IMEUIController.shared.activeClient {
            precedingEnglish = PrecedingEnglish(text: leftContext(of: input))
        }
        return MixedCompositionResolver.resolve(
            rawBuffer: rawInputBuffer,
            primaryTargetID: primaryTargetID,
            primaryLanguageID: Self.traditionalChineseProvider.languageID,
            primaryBehavior: CompositionLanguageRegistry.primary,
            primaryState: unifiedState(),
            primarySegments: unifiedPrediction().presentation.displayedSegments
        )
    }

    func recomputeRawSpanMerge() {
        profileRuntime("session.recomputeRawSpanMerge", details: "buffer_len=\(rawInputBuffer.count)") {
            mergedCompositionActive = false
            detectedEnglishCandidates = []
            guard let resolution = resolveRawSpans() else { return }
            let analysis = resolution.analysis
            detectedEnglishCandidates = analysis.detectedEnglishCandidates
            let merge = analysis.merge
            let usesSecondaryTarget = merge.coverages.contains { $0.targetID != primaryTargetID }
            let usesPrimaryTarget = merge.coverages.contains { $0.targetID == primaryTargetID }
            if isRuntimeTraceEnabled {
                let coverageSummary = merge.coverages.map { "\($0.targetID):\($0.start)-\($0.end)=\($0.text)" }.joined(separator: " || ")
                appendRuntimeTrace("rawSpanMerge buffer=\(rawInputBuffer) full=\(merge.fullCoverage) covered=\(merge.coveredRawLength) usesSecondary=\(usesSecondaryTarget) usesPrimary=\(usesPrimaryTarget) merged=\(merge.mergedText) coverages=\(coverageSummary)")
            }
            guard let materializedState = resolution.materializedState else { return }
            applyUnifiedState(materializedState)
            pendingRawReplayWorkItem?.cancel()
            pendingRawReplayWorkItem = nil
            pendingMergeWorkItem?.cancel()
            pendingMergeWorkItem = nil
            // 保留最近的未合併檢查點，下一鍵只重播新增後綴。
            replayedRawTokenCount = rawInputTokens.count
            invalidateSnapshot()
            mergedCompositionActive = true
            if isRuntimeTraceEnabled {
                appendRuntimeTrace("applyMergedComposition readings=\(readings.joined(separator: "/")) overrides=\(segmentOverrides.count) locked=\(explicitLockedKeys.count)")
            }
        }
    }

    func rebuildTargetsFromRawInputBuffer(mergeImmediately: Bool = true) {
        let tokens = rawInputTokens
        let buffer = rawInputBuffer
        guard !tokens.isEmpty else {
            targetState = rawReplayBaseline
            rawReplayStateCache = [:]
            rawReplayCacheOrder = []
            applyMultiTargetState(targetState)
            if mergeImmediately { recomputeRawSpanMerge() }
            appendRuntimeTrace("rebuildTargets buffer=(empty)")
            return
        }

        let currentKey = rawReplayCacheKey(for: tokens)
        var startIndex = 0
        var workingState = rawReplayBaseline
        if let cached = rawReplayStateCache[currentKey] {
            workingState = cached
            startIndex = tokens.count
        } else {
            for length in stride(from: tokens.count - 1, through: 0, by: -1) {
                let prefixKey = rawReplayCacheKey(for: tokens.prefix(length))
                if let cached = rawReplayStateCache[prefixKey] {
                    workingState = cached
                    startIndex = length
                    break
                }
            }
        }

        for token in tokens[startIndex...] {
            var mutable = workingState
            UnifiedCompositionEngine.feedAll(token: token, state: &mutable)
            workingState = mutable
            let consumed = Array(tokens.prefix(startIndex + 1))
            cacheRawReplayState(workingState, for: consumed)
            startIndex += 1
        }

        targetState = workingState
        replayedRawTokenCount = tokens.count
        applyMultiTargetState(targetState)
        if mergeImmediately { recomputeRawSpanMerge() }
        if isRuntimeTraceEnabled {
            let primaryPrediction = unifiedPrediction()
            appendRuntimeTrace("rebuildTargets buffer=\(buffer) primaryMarked=\(primaryPrediction.presentation.markedText)")
        }
    }

    func refreshMarkedTextIfPossible() {
        if let client = client() ?? IMEUIController.shared.activeClient {
            updateMarkedText(client)
        } else {
            appendRuntimeTrace("rawReplay.fire missingClient rawBuffer=\(rawInputBuffer) replayed=\(replayedRawTokenCount)")
        }
    }

    func flushPendingRawReplay() {
        guard pendingRawReplayWorkItem != nil else { return }
        pendingRawReplayWorkItem?.cancel()
        pendingRawReplayWorkItem = nil
        rebuildTargetsFromRawInputBuffer()
    }

    /// 提交或改變編輯基準前，先完成同一批按鍵的重播與混打辨識。
    func completePendingRecognition() {
        flushPendingRawReplay()
        flushPendingMerge()
    }

    func resetRawReplayState() {
        pendingMergeWorkItem?.cancel()
        pendingMergeWorkItem = nil
        pendingRawReplayWorkItem?.cancel()
        pendingRawReplayWorkItem = nil
        rawInputTokens = []
        cachedRawInputBuffer = nil
        replayedRawTokenCount = 0
        rawReplayStateCache = [:]
        rawReplayCacheOrder = []
        rawReplayBaseline = MultiTargetCompositionState(targets: CompositionLanguageRegistry.targets)
    }

    func rebaseRawReplayOnCurrentState() {
        pendingMergeWorkItem?.cancel()
        pendingMergeWorkItem = nil
        pendingRawReplayWorkItem?.cancel()
        pendingRawReplayWorkItem = nil
        rawInputTokens = []
        cachedRawInputBuffer = nil
        replayedRawTokenCount = 0
        rawReplayBaseline = targetState
        rawReplayStateCache = [:]
        rawReplayCacheOrder = []
    }

    func unifiedState() -> UnifiedCompositionState {
        // 來源按鍵與確認狀態由引擎狀態保存，復原快照也沿用同一份資料。
        var state = targetState[primaryTargetID] ?? UnifiedCompositionState()
        state.readings = readings
        state.trailingReadings = trailingReadings
        state.currentReading = currentReading
        state.compositionCursorIndex = compositionCursorIndex
        state.rawReadingSymbols = rawReadingSymbols
        state.selectedCandidateIndex = selectedCandidateIndex
        state.segmentOverrides = segmentOverrides
        state.explicitLockedKeys = explicitLockedKeys
        state.precedingEnglish = precedingEnglish ?? .none
        return state
    }

    func applyUnifiedState(_ state: UnifiedCompositionState) {
        if isRuntimeTraceEnabled {
            let before = cachedUnifiedPrediction?.presentation.displayedSegments ?? []
            let after = UnifiedCompositionEngine.predict(state).presentation.displayedSegments
            let beforeTrace = before.map { "\($0.start):\($0.length):\($0.reading)=\($0.value)" }.joined(separator: " || ")
            let afterTrace = after.map { "\($0.start):\($0.length):\($0.reading)=\($0.value)" }.joined(separator: " || ")
            if beforeTrace != afterTrace {
                appendRuntimeTrace("segmentTransition before=\(beforeTrace.isEmpty ? "(empty)" : beforeTrace) after=\(afterTrace.isEmpty ? "(empty)" : afterTrace) overrides=\(state.segmentOverrides.count) locked=\(state.explicitLockedKeys.count)")
            }
        }
        invalidateSnapshot()
        targetState[primaryTargetID] = state
        readings = state.readings
        trailingReadings = state.trailingReadings
        currentReading = state.currentReading
        compositionCursorIndex = state.compositionCursorIndex
        rawReadingSymbols = state.rawReadingSymbols
        selectedCandidateIndex = state.selectedCandidateIndex
        segmentOverrides = state.segmentOverrides
        explicitLockedKeys = state.explicitLockedKeys
    }

    func multiTargetState() -> MultiTargetCompositionState {
        targetState
    }

    func applyMultiTargetState(_ state: MultiTargetCompositionState) {
        invalidateSnapshot()
        targetState = state
        guard let primaryState = state[primaryTargetID] else { return }
        applyUnifiedState(primaryState)
    }

    func feedUnified(token: String) {
        clearPreviewSegmentOverrides()
        UnifiedCompositionEngine.feedAll(token: token, state: &targetState)
        applyMultiTargetState(targetState)
    }

    func unifiedPrediction() -> UnifiedCompositionPrediction {
        if let cachedUnifiedPrediction {
            return cachedUnifiedPrediction
        }
        let prediction = UnifiedCompositionEngine.predict(unifiedState())
        cachedUnifiedPrediction = prediction
        return prediction
    }

    func invalidateSnapshot() {
        cachedUnifiedPrediction = nil
    }

    func boundaryCandidateEntries(segments: [ComposedSegment]) -> [CandidateEntry] {
        // 待完成音節尚無穩定替換範圍，完成音節後才提供跨語言替換。
        guard currentReading.isEmpty, !allReadings.isEmpty,
              CompositionLanguageRegistry.targets.contains(where: { $0.id == "english-ime" }),
              CompositionLanguageRegistry.targets.contains(where: { $0.id == "bopomofo-zh-hant" }) else { return [] }
        let state = unifiedState()
        let sourceReadings = state.allReadings
        let rawUnits = state.sourceInputs
        let raw = rawUnits.joined()
        let activeStart = raw.count - rawInputBuffer.count
        let hasActiveRawMapping = activeStart >= 0 && raw.hasSuffix(rawInputBuffer)
        var offsets = [0]
        for unit in rawUnits { offsets.append(offsets.last! + unit.count) }
        let focusIndices = currentCandidateCursorAlignment.readingIndices(
            insertionIndex: currentCompositionCursorIndex(), totalReadings: sourceReadings.count)
        var entries: [CandidateEntry] = []
        var wordEntries: [CandidateEntry] = []
        var seen = Set<CandidateIdentity>()
        let provider = Self.traditionalChineseProvider
        let lexicon = provider.lexicon
        let tokens = basicCandidateWindowRequested
            ? sourceReadings.map { InputToken(languageID: provider.languageID, rawValue: $0) } : []
        let phonetic = tokens.map { BopomofoOrderCorrection.normalize($0.rawValue) == $0.rawValue }
        // 最長只取五個詞段，較早的起點不可能覆蓋目前的游標焦點。
        let focusSegments = focusIndices.compactMap { index in
            segments.firstIndex { $0.start <= index && index < $0.start + $0.length }
        }
        var starts = Set<Int>()
        for index in focusSegments { starts.formUnion(max(0, index - 4)...index) }
        for first in starts.sorted() {
            for last in first..<min(segments.count, first + 5) {
                let start = segments[first].start
                let end = segments[last].start + segments[last].length
                guard start >= 0, end <= sourceReadings.count, end > start,
                      focusIndices.contains(where: { start <= $0 && $0 < end }) else { continue }
                let oldText = segments[first...last].map(\.value).joined()
                let rawSlice = rawUnits[start..<end].joined()
                guard !rawSlice.isEmpty, rawSlice.count <= 32 else { continue }
                let key = CompositionSegmentKey(start: start, length: end - start,
                    reading: sourceReadings[start..<end].joined())
                let span = CompositionInputSpan(start: offsets[start], end: offsets[end], input: rawSlice)
                if !tokens.isEmpty, first != last, key.length <= 8,
                   phonetic[start..<end].allSatisfy({ $0 }),
                   !state.explicitLockedKeys.contains(where: { $0.start < end && start < $0.start + $0.length }) {
                    // 保留跨越游標的已知精確詞，讓被拆開的常用整詞仍可一次選取。
                    let words = provider.readingWalker.rankedCandidates(tokens, start: start, length: key.length,
                        precedingValues: CandidateScoringInput.precedingValues(segments: segments, before: start),
                        followingValue: CandidateScoringInput.followingValue(segments: segments, at: end),
                        limit: 4, forMenu: true, allowToneCompletion: false)
                    wordEntries += words.compactMap {
                        guard $0.unit.surface != oldText else { return nil }
                        return CandidateEntry(text: $0.unit.surface, languageID: provider.languageID,
                            replacementKey: key, inputSpan: span)
                    }
                }
                // 英文候選使用偵測到的原始範圍，不套用到另一個焦點詞段。
                let matchingEnglish = hasActiveRawMapping ? detectedEnglishCandidates.filter {
                    $0.rawStart + activeStart == offsets[start] && $0.rawEnd + activeStart == offsets[end]
                }.map(\.text) : []
                let english = matchingEnglish + EnglishIMEEngine.exactSurfaceCandidates(for: rawSlice)
                for text in english where text != oldText {
                    let entry = CandidateEntry(text: text, languageID: "english-ime", replacementKey: key,
                        replacementReadings: [rawSlice], sourceRawInput: rawSlice, inputSpan: span)
                    if seen.insert(entry.identity).inserted { entries.append(entry) }
                }
                // 將含英文的局部範圍交回中文引擎重切，支援語言交界更正。
                guard sourceReadings[start..<end].contains(where: { reading in
                    reading.unicodeScalars.contains { $0.isASCII && CharacterSet.letters.contains($0) }
                }) else { continue }
                var chinese = UnifiedCompositionState()
                CompositionLanguageRegistry.primary.feed(token: rawSlice, state: &chinese)
                CompositionLanguageRegistry.primary.feed(token: "<space>", state: &chinese)
                let replacement = chinese.allReadings
                guard !replacement.isEmpty else { continue }
                let reading = replacement.joined()
                let candidates = (lexicon.phraseCandidateMap[reading] ?? []) + (lexicon.commonCharacterMap[reading] ?? [])
                for text in candidates.prefix(5) where text != oldText && LexiconStore.isDisplayableCandidate(text) {
                    let entry = CandidateEntry(text: text, languageID: Self.traditionalChineseProvider.languageID,
                        replacementKey: key, replacementReadings: replacement, sourceRawInput: rawSlice, inputSpan: span)
                    if seen.insert(entry.identity).inserted { entries.append(entry) }
                }
            }
        }
        return wordEntries + entries
    }

    func candidateEntries(
        prediction: UnifiedCompositionPrediction
    ) -> [CandidateEntry] {
        let entries = prediction.presentation.candidateEntries
        var alternatives = boundaryCandidateEntries(segments: prediction.presentation.baseSegments)
        if currentReading.isEmpty, candidateMode || basicCandidateWindowRequested,
           let focus = prediction.presentation.focusedSegment {
            alternatives += ReadingBoundary.alternatives(for: focus, in: prediction.presentation.baseSegments,
                                                        state: unifiedState())
        }
        guard !alternatives.isEmpty else { return entries }
        let current = entries.first
        let preferred = Array(entries.lazy.filter { entry in
            current?.languageID == "zh-Hant" && entry.languageID == current?.languageID
                && entry.replacementKey == current?.replacementKey && entry.replacementReadings == nil
                && !entry.isBopomofoLiteral && entry.identity != current?.identity
        }.prefix(3))
        return CandidateListPolicy.merge([entries, alternatives], current: current,
            limit: visibleCandidateLimit, preferred: preferred)
    }

    func snapshot() -> PredictionSnapshot {
        let state = unifiedState()
        let prediction = unifiedPrediction()
        let entries = candidateEntries(prediction: prediction)
        let resolvedSelectedIndex: Int
        if let selectedCandidateEntryHint,
           let matchedIndex = entries.firstIndex(where: { $0.identity == selectedCandidateEntryHint.identity }) {
            resolvedSelectedIndex = matchedIndex
        } else {
            resolvedSelectedIndex = min(selectedCandidateIndex, max(entries.count - 1, 0))
        }
        return PredictionSnapshot(
            readings: state.allReadings,
            prediction: prediction,
            candidateEntries: entries,
            selectedCandidateIndex: resolvedSelectedIndex,
            totalReadings: state.allReadings.count,
            insertionIndex: state.currentCompositionCursorIndex(),
            shouldPreviewSelection: candidateMode || basicCandidateWindowRequested,
            segmentOverrides: state.segmentOverrides,
            explicitLockedKeys: state.protectedKeys,
            previewSegmentOverrides: previewSegmentOverrides,
            previewLockedKeys: Set(previewSegmentOverrides.keys)
        )
    }

    func clearPreviewSegmentOverrides() {
        guard !previewSegmentOverrides.isEmpty else { return }
        previewSegmentOverrides = [:]
        invalidateSnapshot()
    }

    func applyLockedPreviewSegments(
        _ previewSegments: [ComposedSegment],
        replacingRange range: Range<Int>,
        to state: inout UnifiedCompositionState
    ) {
        state.confirmSegments(previewSegments, replacing: range)
    }

    func setSelectedCandidateIndexDirectly(_ newValue: Int) {
        suspendSelectedCandidateEntryHint = true
        selectedCandidateIndex = newValue
        suspendSelectedCandidateEntryHint = false
    }
}
