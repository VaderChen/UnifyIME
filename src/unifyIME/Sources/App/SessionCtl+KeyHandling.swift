import AppKit
import Carbon
import InputMethodKit
import UserNotifications


extension SessionCtl {
    override func recognizedEvents(_ sender: Any!) -> Int {
        Int(NSEvent.EventTypeMask.keyDown.rawValue | NSEvent.EventTypeMask.flagsChanged.rawValue)
    }

    override func activateServer(_ client: Any!) {
        shiftLanguageGesture.reset()

        traceState("activateServer.before")
        appendRuntimeTrace("activateServer client=\(String(describing: client))")
        resetSelectionSentenceTracking()
        resetRawReplayState()
        targetState = MultiTargetCompositionState(targets: CompositionLanguageRegistry.targets)
        readings = []
        trailingReadings = []
        currentReading = ""
        compositionCursorIndex = nil
        selectedCandidateIndex = 0
        selectedCandidateEntryHint = nil
        lastInputDebug = "（尚未輸入）"
        candidateMode = false
        basicCandidateWindowRequested = false
        segmentOverrides = [:]
        explicitLockedKeys = []
        rawReadingSymbols = []
        previewSegmentOverrides = [:]
        mergedCompositionActive = false
        detectedEnglishCandidates = []
        clearCompositionUndoStack()
        CompositionPanelController.shared.hide()
        publishIMEState("")
        IMEUIController.shared.activate(client: client, selectionHandler: self)
        traceState("activateServer.after")
    }

    override func deactivateServer(_ client: Any!) {
        InputLanguageCaretIndicator.shared.hide()
        shiftLanguageGesture.reset()
        appendRuntimeTrace("deactivateServer client=\(String(describing: client))")
        lastCommitReason = "deactivateServer"
        commitCurrentComposition(client, reason: "deactivateServer")
        CompositionPanelController.shared.hide()
        publishIMEState("")
        IMEUIController.shared.deactivate()
    }

    override func commitComposition(_ client: Any!) {
        traceState("commitComposition.entry")
        guard hasComposition else { return }
        completePendingRecognition()
        lastRouteDebug = "commitComposition"
        publishDetailedProbeIfNeeded(route: lastRouteDebug, input: lastInputDebug, composing: composingBuffer, candidateEntries: Array(activeCandidateEntries.prefix(visibleCandidateLimit)), selectedIndex: selectedCandidateIndex)
        if Date() < suppressCommitUntil {
            updateMarkedText(client)
            return
        }
        if candidateMode {
            updateMarkedText(client)
            return
        }
        finalizePendingReadingForCommit()
        lastCommitReason = "commitComposition"
        commitCurrentComposition(client, reason: "commitComposition")
    }

    @objc(didCommandBySelector:client:)
    override func didCommand(by selector: Selector!, client: Any!) -> Bool {
        appendRuntimeTrace("didCommand selector=\(NSStringFromSelector(selector)) hasComposition=\(hasComposition)")
        if selector == #selector(NSResponder.deleteForward(_:)) {
            appendFocusedTrace("delete.didCommand hasComposition=\(hasComposition) selector=\(NSStringFromSelector(selector))")
        }
        lastRouteDebug = "didCommand(\(NSStringFromSelector(selector)))"
        publishDetailedProbeIfNeeded(route: lastRouteDebug, input: lastInputDebug, composing: composingBuffer, candidateEntries: Array(activeCandidateEntries.prefix(visibleCandidateLimit)), selectedIndex: selectedCandidateIndex)
        guard hasComposition else { return false }

        switch selector {
        case #selector(NSResponder.moveUp(_:)):
            completePendingRecognition()
            if !currentReading.isEmpty { finalizePendingReadingForCommit() }
            guard !activeCandidates.isEmpty else { return true }
            pushCompositionUndoSnapshot()
            suppressCommitUntil = Date().addingTimeInterval(0.5)
            let wasCandidateMode = candidateMode
            candidateMode = true
            let wasWindowRequested = basicCandidateWindowRequested
            basicCandidateWindowRequested = true
            if wasWindowRequested && wasCandidateMode {
                setSelectedCandidateIndexDirectly(selectedCandidateIndex > 0 ? (selectedCandidateIndex - 1) : (activeCandidates.count - 1))
            } else {
                setSelectedCandidateIndexDirectly(0)
            }
            updateMarkedText(client)
            return true
        case #selector(NSResponder.moveDown(_:)):
            completePendingRecognition()
            if !currentReading.isEmpty { finalizePendingReadingForCommit() }
            guard !activeCandidates.isEmpty else { return true }
            pushCompositionUndoSnapshot()
            suppressCommitUntil = Date().addingTimeInterval(0.5)
            let wasCandidateMode = candidateMode
            candidateMode = true
            let wasWindowRequested = basicCandidateWindowRequested
            basicCandidateWindowRequested = true
            if wasWindowRequested && wasCandidateMode {
                setSelectedCandidateIndexDirectly((selectedCandidateIndex + 1) % activeCandidates.count)
            } else {
                setSelectedCandidateIndexDirectly(0)
            }
            updateMarkedText(client)
            return true
        case #selector(NSResponder.moveLeft(_:)):
            return false
        case #selector(NSResponder.moveRight(_:)):
            return false
        case #selector(NSResponder.insertNewline(_:)):
            completePendingRecognition()
            basicCandidateWindowRequested = false
            finalizePendingReadingForCommit()
            lastCommitReason = "didCommand(insertNewline:)"
            commitCurrentComposition(client, reason: "didCommand(insertNewline:)")
            return true
        case #selector(NSResponder.deleteForward(_:)):
            pushCompositionUndoSnapshot()
            completePendingRecognition()
            basicCandidateWindowRequested = false
            handleDeleteForward()
            updateMarkedText(client)
            return true
        default:
            return false
        }
    }

    override func handle(_ event: NSEvent!, client: Any!) -> Bool {
        guard let event else { return false }
        let startedAt = isRuntimeProfilingEnabled ? DispatchTime.now().uptimeNanoseconds : 0
        var processedCharacterCount = 0
        defer {
            if isRuntimeProfilingEnabled, startedAt > 0, processedCharacterCount > 0 {
                let elapsedNs = DispatchTime.now().uptimeNanoseconds - startedAt
                recordRuntimePerCharacterProcessing(elapsedNs: elapsedNs, characterCount: processedCharacterCount)
            }
        }
        if !shiftLanguageToggleEnabled {
            shiftLanguageGesture.reset()
        }
        if event.type == .flagsChanged {
            let flags = event.modifierFlags.intersection([.shift, .control, .option, .command, .capsLock, .function])
            let toggleMode = shiftLanguageToggleMode
            if toggleMode != .disabled,
               shiftLanguageGesture.flagsChanged(keyCode: event.keyCode,
                   modifierActive: flags.contains(toggleMode.modifierFlag),
                   otherModifiers: !flags.subtracting(toggleMode.modifierFlag).isEmpty,
                   keyCodes: toggleMode.modifierKeyCodes),
               toggleMode.accepts(event.keyCode) {
                if hasComposition {
                    completePendingRecognition()
                    finalizePendingReadingForCommit()
                    commitCurrentComposition(client, reason: "shiftLanguageToggle")
                }
                if Self.lastShiftToggleTimestamp != event.timestamp {
                    Self.lastShiftToggleTimestamp = event.timestamp
                    shiftEnglishInputActive.toggle()
                }
                // 重複通知仍可帶有較完整的客戶端游標資訊；模式只切一次。
                InputLanguageCaretIndicator.shared.show(client: client, english: shiftEnglishInputActive)

            }
            return false
        }
        guard event.type == .keyDown else { return false }
        InputLanguageCaretIndicator.shared.hide()
        // characters 與 charactersIgnoringModifiers 僅能用於文字按鍵事件。
        // flagsChanged 必須先處理完，連診斷紀錄也不能提前讀取這些欄位。
        appendRuntimeTrace("handle entry type=\(event.type.rawValue) keyCode=\(event.keyCode) chars=\(event.characters ?? "∅") raw=\(event.charactersIgnoringModifiers ?? "∅")")
        let deletionKey = CompositionDeletionKey.resolve(keyCode: event.keyCode)
        if deletionKey != nil {
            appendFocusedTrace("delete.handle keyCode=\(event.keyCode) chars=\(event.characters ?? "∅") raw=\(event.charactersIgnoringModifiers ?? "∅") hasComposition=\(hasComposition)")
        }
        traceState("handle.pre keyCode=\(event.keyCode)")
        shiftLanguageGesture.keyDown()
        // 英文直輸交由目前應用程式處理，保留大小寫與所有快捷鍵。
        if shiftEnglishInputActive { return false }

        let modifiers = event.modifierFlags.intersection([.shift, .control, .option, .command, .capsLock, .numericPad, .function])
        // 不將修飾鍵刪除組合攔截為單字刪除。function 亦可能是獨立
        // Delete 鍵本身的事件旗標，因此按系統提供的標準鍵碼判斷。
        if deletionKey != nil && !modifiers.intersection([.shift, .control, .option, .command]).isEmpty {
            return false
        }
        let hasComposition = hasComposition
        let inputChars = event.characters ?? ""
        let rawChars = event.charactersIgnoringModifiers ?? ""
        let firstInputScalar = inputChars.unicodeScalars.first
        let isControlLetterHotKey = modifiers.contains(.control) && firstInputScalar?.properties.isAlphabetic == true
        let functionArrowScalars = CharacterSet(charactersIn: String(UnicodeScalar(NSUpArrowFunctionKey)!) + String(UnicodeScalar(NSDownArrowFunctionKey)!) + String(UnicodeScalar(NSLeftArrowFunctionKey)!) + String(UnicodeScalar(NSRightArrowFunctionKey)!))

        rememberEvent(event, chars: inputChars, rawChars: rawChars, modifiers: modifiers)
        lastInputDebug = "key=\(event.keyCode) chars=\(inputChars.isEmpty ? "∅" : inputChars) raw=\(rawChars.isEmpty ? "∅" : rawChars) mods=\(modifiers.rawValue)"
        lastRouteDebug = "handle(keyCode=\(event.keyCode))"
        publishDetailedProbeIfNeeded(route: lastRouteDebug, input: lastInputDebug, composing: composingBuffer, candidateEntries: Array(activeCandidateEntries.prefix(visibleCandidateLimit)), selectedIndex: selectedCandidateIndex)
        if handleSymbolShortcut(event, client: client) { return true }
        if !modifiers.intersection([.command, .option, .control]).isEmpty {
            if hasComposition { commitCurrentComposition(client, reason: "applicationShortcut") }
            return false
        }
        if !hasComposition && (modifiers.contains(.numericPad) || isControlLetterHotKey) {
            return false
        }

        if modifiers.contains(.capsLock),
           let chars = event.characters, !chars.isEmpty,
           chars.unicodeScalars.allSatisfy({ $0.isASCII && CharacterSet.alphanumerics.contains($0) }) {
            if hasComposition { commitCurrentComposition(client, reason: "capsLock") }
            if modifiers.contains(.shift) {
                return false
            }
            pendingRawCommitReason = "capsLock"
            commitRawText(chars.lowercased(), client: client)
            return true
        }

        if deletionKey == .forward {
            guard hasComposition else { return false }
            pushCompositionUndoSnapshot()
            completePendingRecognition()
            basicCandidateWindowRequested = false
            handleDeleteForward()
            updateMarkedText(client)
            return true
        }

        if handleNumericPadInput(event, client: client) {
            return true
        }

        switch deletionKey == .backward ? 51 : Int(event.keyCode) {
        case 53:
            traceState("escape.before")
            guard hasComposition else { return false }
            _ = restorePreviousCompositionStep(client: client)
            traceState("escape.after")
            return true
        case 115, 119, 123, 124:
            if hasComposition {
                // 先取得重播後狀態，避免移動時套回尚未更新的舊快照。
                completePendingRecognition()
                let keyCode = Int(event.keyCode)
                func move(_ state: inout UnifiedCompositionState) -> Bool {
                    if keyCode == 115 || keyCode == 119 {
                        return UnifiedCompositionEngine.moveCursorToBoundary(toEnd: keyCode == 119, state: &state)
                    }
                    return UnifiedCompositionEngine.moveCursor(delta: keyCode == 123 ? -1 : 1, state: &state)
                }
                let shouldConfirmPreview = basicCandidateWindowRequested && !activeCandidates.isEmpty
                var state = unifiedState()
                let movedWithoutConfirm = move(&state)
                guard shouldConfirmPreview || movedWithoutConfirm else { return true }
                pushCompositionUndoSnapshot()
                if shouldConfirmPreview {
                    _ = applyCandidateSelection(index: selectedCandidateIndex, advance: false)
                    state = unifiedState()
                    _ = move(&state)
                }
                basicCandidateWindowRequested = false
                applyUnifiedState(state)
                rebaseRawReplayOnCurrentState()
                candidateMode = false
                updateMarkedText(client)
                return true
            }
            return false
        case 126:
            guard hasComposition else { return false }
            completePendingRecognition()
            if !currentReading.isEmpty { finalizePendingReadingForCommit() }
            guard !activeCandidates.isEmpty else { return true }
            pushCompositionUndoSnapshot()
            suppressCommitUntil = Date().addingTimeInterval(0.5)
            let wasCandidateMode = candidateMode
            candidateMode = true
            let wasWindowRequested = basicCandidateWindowRequested
            basicCandidateWindowRequested = true
            if wasWindowRequested && wasCandidateMode {
                setSelectedCandidateIndexDirectly(selectedCandidateIndex > 0 ? (selectedCandidateIndex - 1) : (activeCandidates.count - 1))
            } else {
                setSelectedCandidateIndexDirectly(0)
            }
            updateMarkedText(client)
            return true
        case 125:
            guard hasComposition else { return false }
            completePendingRecognition()
            if !currentReading.isEmpty { finalizePendingReadingForCommit() }
            guard !activeCandidates.isEmpty else { return true }
            pushCompositionUndoSnapshot()
            suppressCommitUntil = Date().addingTimeInterval(0.5)
            let wasCandidateMode = candidateMode
            candidateMode = true
            let wasWindowRequested = basicCandidateWindowRequested
            basicCandidateWindowRequested = true
            if wasWindowRequested && wasCandidateMode {
                setSelectedCandidateIndexDirectly((selectedCandidateIndex + 1) % activeCandidates.count)
            } else {
                setSelectedCandidateIndexDirectly(0)
            }
            updateMarkedText(client)
            return true
        case 49:
            guard hasComposition else { return false }
            pushCompositionUndoSnapshot()
            basicCandidateWindowRequested = false
            if !currentReading.isEmpty {
                // Space is an explicit boundary. Replay immediately so
                // correction doesn't wait for a later cursor move/flush.
                if allReadings.joined().contains("ㄈㄚ") || currentReading.contains("ㄈ") {
                    appendFocusedTrace("space before readings=\(readings.joined(separator: "/")) current=\(currentReading) composing=\(composingBuffer)")
                }
                rawInputTokens.append("<space>")
                cachedRawInputBuffer = nil
                pendingRawReplayWorkItem?.cancel()
                pendingRawReplayWorkItem = nil
                rebuildTargetsFromRawInputBuffer()
                updateMarkedText(client)
                if allReadings.joined().contains("ㄈㄚ") || currentReading.contains("ㄈ") {
                    appendFocusedTrace("space after readings=\(readings.joined(separator: "/")) current=\(currentReading) composing=\(composingBuffer)")
                }
            } else {
                // No pending reading → confirm current segment's top candidate and advance.
                completePendingRecognition()
                let confirmIndex = selectedCandidateIndex
                let result = applyCandidateSelection(index: confirmIndex, advance: true)
                if result == .confirmedAndReachedEnd {
                    lastCommitReason = "handle(space-reachedEnd)"
                    commitCurrentComposition(client, reason: lastCommitReason)
                } else if result == .confirmed {
                    candidateMode = true
                    updateMarkedText(client)
                } else {
                    // .failed — no candidates or no focus; treat as no-op for now.
                    updateMarkedText(client)
                }
            }
            return true
        case 36, 76:
            guard hasComposition else { return false }
            completePendingRecognition()
            if basicCandidateWindowRequested && !activeCandidates.isEmpty {
                pushCompositionUndoSnapshot()
                let result = applyCandidateSelection(index: selectedCandidateIndex, advance: false)
                guard result != .failed else {
                    updateMarkedText(client)
                    return true
                }
                candidateMode = false
                basicCandidateWindowRequested = false
                updateMarkedText(client)
                return true
            }
            basicCandidateWindowRequested = false
            finalizePendingReadingForCommit()
            lastCommitReason = "handle(enter)"
            commitCurrentComposition(client, reason: "handle(enter)")
            return true
        case 51:
            guard hasComposition else { return false }
            pushCompositionUndoSnapshot()
            completePendingRecognition()
            basicCandidateWindowRequested = false
            traceState("backspace.before")
            // 中間輸入時 readings 只有左側前綴，右側仍保存在 trailingReadings。
            // 取消第一個未完成音節，不代表整段組字已清空。
            let willClearComposition = !currentReading.isEmpty
                ? allReadings.isEmpty && currentReading.count == 1
                : allReadings.count == 1 && currentCompositionCursorIndex() > 0
            appendRuntimeTrace("backspace decision willClear=\(willClearComposition)")
            if willClearComposition {
                var state = unifiedState()
                UnifiedCompositionEngine.reset(state: &state)
                applyUnifiedState(state)
                targetState = MultiTargetCompositionState(targets: CompositionLanguageRegistry.targets)
                resetRawReplayState()
                clearMarkedText(client)
                CompositionPanelController.shared.hide()
                IMEUIController.shared.clear()
                traceState("backspace.afterDirectClear")
                return true
            }
            handleBackspace()
            traceState("backspace.afterHandle")
            updateMarkedText(client)
            traceState("backspace.afterUpdate")
            return true
        case 117:
            guard hasComposition else { return false }
            pushCompositionUndoSnapshot()
            completePendingRecognition()
            basicCandidateWindowRequested = false
            handleDeleteForward()
            updateMarkedText(client)
            return true
        default:
            break
        }

        if hasComposition,
           let raw = event.charactersIgnoringModifiers,
           raw.unicodeScalars.contains(where: { functionArrowScalars.contains($0) }) {
            return true
        }

        if handleShiftedPunctuation(event, client: client) {
            return true
        }
        if handleShiftedPassthrough(event, client: client) {
            return true
        }

        guard let chars = event.charactersIgnoringModifiers?.lowercased(), !chars.isEmpty else { return false }
        processedCharacterCount = chars.count
        if let mapped = Self.mapKeySequence(chars) {
            pushCompositionUndoSnapshot()
            basicCandidateWindowRequested = false
            if focusedTraceRawTokens.contains(chars) {
                appendFocusedTrace("mapped chars=\(chars) mapped=\(mapped) before readings=\(readings.joined(separator: "/")) current=\(currentReading) composing=\(composingBuffer)")
            }
            rawInputTokens.append(chars)
            cachedRawInputBuffer = nil
            if mergedCompositionActive {
                rebuildTargetsFromRawInputBuffer(mergeImmediately: false)
                mergedCompositionActive = false
                detectedEnglishCandidates = []
            } else {
                feedUnified(token: chars)
                cacheRawReplayState(targetState, for: rawInputTokens)
            }
            scheduleMergeCheck()
            updateMarkedText(client)
            if focusedTraceRawTokens.contains(chars) {
                appendFocusedTrace("mapped chars=\(chars) after readings=\(readings.joined(separator: "/")) current=\(currentReading) composing=\(composingBuffer) selected=\(selectedCandidateIndex) candidateMode=\(candidateMode)")
            }
            return true
        }

        if handleDirectPunctuation(event, client: client) {
            return true
        }

        if hasComposition {
            lastCommitReason = "handle(fallback)"
            commitCurrentComposition(client, reason: "handle(fallback)")
        }
        return false
    }
}
