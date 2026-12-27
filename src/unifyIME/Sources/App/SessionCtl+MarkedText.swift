import AppKit
import Carbon
import InputMethodKit
import UserNotifications


extension SessionCtl {
    func updateMarkedText(_ client: Any!) {
        guard let input = client as? IMKTextInput else { return }
        prepareCommitModel(input)
        renderMarkedText(input)
    }

    func renderMarkedText(_ input: IMKTextInput, preview: String? = nil, previewCursor: Int? = nil) {
        let snap = snapshot()
        let candidateEntries = snap.candidateEntries
        let candidates = candidateEntries.map(\.text)
        let displayed = snap.displayedSegments
        let visibleText = preview ?? snap.markedText
        let computedBaseCursorLocation = snap.presentation.cursorLocation
        let shouldLockDisplayCursor = basicCandidateWindowRequested && !candidates.isEmpty
        if shouldLockDisplayCursor {
            if let lockedDisplayCursorLocation {
                _ = lockedDisplayCursorLocation
            } else {
                lockedDisplayCursorLocation = computedBaseCursorLocation
            }
        } else {
            lockedDisplayCursorLocation = nil
        }
        let cursorLocation = previewCursor ?? snap.cursorLocation
        lazy var debugComposing = (text: preview ?? snap.debugText, focus: snap.focusInfo)
        let marked = NSMutableAttributedString(attributedString: visibleMarkedText(text: visibleText))
        if (candidateMode || basicCandidateWindowRequested), snap.selectedCandidateIndex > 0,
           candidateEntries.indices.contains(snap.selectedCandidateIndex) {
            let key = candidateEntries[snap.selectedCandidateIndex].replacementKey
            let start = CompositionPresentationBuilder.displayCursorLocation(forInsertionIndex: key.start, segments: displayed)
            let end = CompositionPresentationBuilder.displayCursorLocation(forInsertionIndex: key.start + key.length, segments: displayed)
            if start >= 0, end > start, end <= marked.length {
                marked.addAttribute(.backgroundColor, value: NSColor.controlAccentColor.withAlphaComponent(0.16),
                    range: NSRange(location: start, length: end - start))
            }
        }
        if let range = vocabularySelectionRange {
            let start = displayCursorLocation(forInsertionIndex: range.lowerBound, segments: displayed)
            let end = displayCursorLocation(forInsertionIndex: range.upperBound, segments: displayed)
            if start >= 0, end > start, end <= marked.length {
                marked.addAttribute(.backgroundColor, value: NSColor.selectedTextBackgroundColor,
                    range: NSRange(location: start, length: end - start))
            }
        }
        let cursor = NSRange(location: cursorLocation, length: 0)
        let replace = NSRange(location: NSNotFound, length: NSNotFound)
        appendRuntimeTrace("setMarkedText selection=\(NSStringFromRange(cursor)) textLength=\(marked.length) markedText=\(marked.string) primaryMarked=\(snap.markedText)")
        input.setMarkedText(marked, selectionRange: cursor, replacementRange: replace)
        let anchor = candidateAnchor(for: input, cursorIndex: cursorLocation) ?? lastKnownCandidateAnchor
        if let anchor {
            lastKnownCandidateAnchor = anchor
        }
        lazy var primaryDisplayText = displayed.map(\.value).joined()
        if isRuntimeTraceEnabled, !candidates.isEmpty {
            let selectedValue = candidates.indices.contains(selectedCandidateIndex) ? candidates[selectedCandidateIndex] : "nil"
            let focusTrace: String
            if let focus = snap.focusedSegment {
                focusTrace = "focusStart=\(focus.start) focusLength=\(focus.length) focusReading=\(focus.reading) focusValue=\(focus.value)"
            } else {
                focusTrace = "focus=nil"
            }
            appendFocusedTrace("preview.sync selectedIndex=\(selectedCandidateIndex) selectedValue=\(selectedValue) candidateMode=\(candidateMode) primaryDisplay=\(primaryDisplayText) markedText=\(snap.markedText) \(focusTrace) candidates=\(candidates.joined(separator: "|"))")
        }
        appendRuntimeTrace("updateMarkedText composing=\(snap.markedText) primaryDisplay=\(primaryDisplayText) count=\(candidates.count) cursor=\(cursorLocation) lockedCursor=\(String(describing: lockedDisplayCursorLocation)) anchor=\(String(describing: anchor)) candidates=\(candidates.joined(separator: "|")) rawBuffer=\(rawInputBuffer)")
        if visibleText.isEmpty && displayed.isEmpty {
            imeDebugLog("updateMarkedText empty")
            if let textClient = input as? NSTextInputClient {
                textClient.unmarkText()
            }
            CompositionPanelController.shared.hide()
            BasicCandidatePanelController.shared.hide()
            CandidateCaretOverlayController.shared.hide()
            publishIMEState("", anchor: nil)
            IMEUIController.shared.clear()
        } else {
            imeDebugLog("updateMarkedText marked=\(displayed.map(\.value).joined()) candidates=\(candidates.count) values=\(candidates.joined(separator: "|"))")
            let safeIndex = min(selectedCandidateIndex, max(candidates.count - 1, 0))
            switch currentCandidateWindowMode {
            case .basic:
                CompositionPanelController.shared.hide()
                CandidateCaretOverlayController.shared.hide()
                let shouldShowBasicCandidates = basicCandidateWindowRequested && !candidates.isEmpty
                appendFocusedTrace("panel.sync mode=basic selectedIndex=\(selectedCandidateIndex) safeIndex=\(safeIndex) shouldShow=\(shouldShowBasicCandidates) basicRequested=\(basicCandidateWindowRequested) primaryDisplay=\(primaryDisplayText) markedText=\(snap.markedText) candidates=\(candidates.joined(separator: "|"))")
                publishBasicCandidateView(candidateEntries: candidateEntries, selectedIndex: safeIndex, anchor: anchor, isVisible: shouldShowBasicCandidates)
                if !shouldShowBasicCandidates {
                    BasicCandidatePanelController.shared.hide()
                } else {
                    BasicCandidatePanelController.shared.show(anchor: anchor, candidateEntries: candidateEntries, selectedIndex: safeIndex)
                }
                IMEUIController.shared.clear()
            case .detailed:
                CandidateCaretOverlayController.shared.hide()
                BasicCandidatePanelController.shared.hide()
                IMEUIController.shared.clear()
                publishIMEProbe(route: lastRouteDebug, input: lastInputDebug, composing: debugComposing.text, candidateEntries: candidateEntries, selectedIndex: safeIndex, focusInfo: debugComposing.focus, anchor: anchor)
                CompositionPanelController.shared.show(
                    text: "組字：\n\(debugComposing.text)",
                    candidateEntries: candidateEntries,
                    selectedIndex: safeIndex,
                    client: input
                )
            }
        }
    }

    func visibleMarkedText(text: String) -> NSAttributedString {
        let rendered = NSMutableAttributedString(
            string: text,
            attributes: [
                .font: NSFont.systemFont(ofSize: NSFont.systemFontSize),
                .foregroundColor: NSColor.labelColor
            ]
        )
        return rendered
    }

    func displayCursorLocation(forInsertionIndex insertionIndex: Int, segments: [ComposedSegment]) -> Int {
        CompositionPresentationBuilder.displayCursorLocation(forInsertionIndex: insertionIndex, segments: segments)
    }

    func currentCompositionCursorIndex() -> Int {
        let total = readings.count
        return max(0, min(total, compositionCursorIndex ?? total))
    }

    func candidateAnchor(for client: IMKTextInput, cursorIndex: Int) -> CGPoint? {
        if let textClient = client as? NSTextInputClient {
            var actual = NSRange(location: NSNotFound, length: 0)
            let targetRange = NSRange(location: max(cursorIndex, 0), length: 0)
            let rect = textClient.firstRect(forCharacterRange: targetRange, actualRange: &actual)
            appendRuntimeTrace("anchor firstRect cursor=\(cursorIndex) target=\(NSStringFromRange(targetRange)) actual=\(NSStringFromRange(actual)) rect=\(NSStringFromRect(rect))")
            if rect.origin != .zero || rect.size != .zero {
                return CGPoint(x: rect.maxX, y: rect.minY)
            }
        }

        var cursorRect = NSRect(x: 0, y: 0, width: 16, height: 16)
        client.attributes(forCharacterIndex: cursorIndex, lineHeightRectangle: &cursorRect)
        appendRuntimeTrace("anchor attrRect cursor=\(cursorIndex) rect=\(NSStringFromRect(cursorRect))")
        if cursorRect.origin != .zero || cursorRect.size != .zero {
            return CGPoint(x: cursorRect.maxX, y: cursorRect.minY)
        }

        var lineHeightRect = NSRect(x: 0, y: 0, width: 16, height: 16)
        var queryIndex = cursorIndex > 0 ? cursorIndex - 1 : 0
        let originalQueryIndex = queryIndex
        while lineHeightRect.origin.x == 0 && lineHeightRect.origin.y == 0 && queryIndex >= 0 {
            client.attributes(forCharacterIndex: queryIndex, lineHeightRectangle: &lineHeightRect)
            queryIndex -= 1
        }
        appendRuntimeTrace("anchor fallbackRect cursor=\(cursorIndex) queryIndex=\(queryIndex) rect=\(NSStringFromRect(lineHeightRect))")
        guard lineHeightRect.origin != .zero || lineHeightRect.size != .zero else { return nil }
        let resolvedIndex = queryIndex + 1
        let skippedCount = max(0, originalQueryIndex - resolvedIndex + 1)
        let inferredX = lineHeightRect.maxX + CGFloat(skippedCount) * fallbackCandidateAdvanceX
        appendRuntimeTrace("anchor fallbackAdvance cursor=\(cursorIndex) resolvedIndex=\(resolvedIndex) skipped=\(skippedCount) inferredX=\(inferredX)")
        return CGPoint(x: inferredX, y: lineHeightRect.minY)
    }

    func currentMarkedRange(for client: Any!) -> NSRange {
        guard let textClient = client as? NSTextInputClient else {
            return NSRange(location: NSNotFound, length: NSNotFound)
        }
        let marked = textClient.markedRange()
        return marked.location == NSNotFound
            ? NSRange(location: NSNotFound, length: NSNotFound)
            : marked
    }

    func clearMarkedText(_ client: Any!) {
        cancelCommitModelPreparation()
        precedingEnglish = nil
        traceState("clearMarkedText.before")
        basicCandidateWindowRequested = false
        guard let input = client as? IMKTextInput else { return }
        let empty = NSRange(location: 0, length: 0)
        let replace = currentMarkedRange(for: client)
        input.setMarkedText("", selectionRange: empty, replacementRange: replace)
        if let textClient = client as? NSTextInputClient {
            textClient.unmarkText()
        }
        CompositionPanelController.shared.hide()
        BasicCandidatePanelController.shared.hide()
        CandidateCaretOverlayController.shared.hide()
        publishIMEState("", anchor: nil)
        IMEUIController.shared.clear()
        traceState("clearMarkedText.after")
    }

    func clearComposition(_ client: Any!) {
        traceState("clearComposition.before")
        resetSelectionSentenceTracking()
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
        clearPreviewSegmentOverrides()
        mergedCompositionActive = false
        detectedEnglishCandidates = []
        pendingMergeWorkItem?.cancel()
        pendingMergeWorkItem = nil
        targetState = MultiTargetCompositionState(targets: CompositionLanguageRegistry.targets)
        clearCompositionUndoStack()
        clearMarkedText(client)
        traceState("clearComposition.after")
    }

    func commitRawText(_ text: String, client: Any!) {
        guard let input = client as? IMKTextInput, !text.isEmpty else { return }
        guard shouldAllowRawCommit(text, reason: pendingRawCommitReason) else { return }
        let printableScalars = text.unicodeScalars.filter {
            !CharacterSet.controlCharacters.contains($0) && !CharacterSet.whitespacesAndNewlines.contains($0)
        }
        guard !printableScalars.isEmpty else { return }
        if hasComposition {
            commitCurrentComposition(client, reason: pendingRawCommitReason)
        }
        input.insertText(text, replacementRange: NSRange(location: NSNotFound, length: NSNotFound))
        recentText.append(text)
    }
}
