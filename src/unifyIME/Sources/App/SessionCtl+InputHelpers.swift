import AppKit
import Carbon
import InputMethodKit
import UserNotifications


extension SessionCtl {
    func handleNumericPadInput(_ event: NSEvent, client: Any!) -> Bool {
        guard !shouldTreatAsArrowLike(event) else { return false }
        // 導航鍵也可能帶有 numericPad 旗標；只有實際數字與運算符號走此路徑。
        if event.modifierFlags.contains(.numericPad),
           let chars = event.characters, !chars.isEmpty,
           chars.unicodeScalars.allSatisfy({ Self.numericPadAllowedSet.contains($0) }) {
            pendingRawCommitReason = "numericPad"
            commitRawText(chars, client: client)
            return true
        }
        return false
    }

    func insertComposingSymbol(_ symbol: String, client: Any!) {
        completePendingRecognition()
        pushCompositionUndoSnapshot()
        var state = unifiedState()
        SymbolCandidates.insert(symbol, state: &state)
        applyUnifiedState(state)
        clearPreviewSegmentOverrides()
        selectedCandidateEntryHint = nil
        basicCandidateWindowRequested = false
        candidateMode = false
        mergedCompositionActive = false
        detectedEnglishCandidates = []
        rebaseRawReplayOnCurrentState()
        updateMarkedText(client)
    }

    func handleSymbolShortcut(_ event: NSEvent, client: Any!) -> Bool {
        let flags = event.modifierFlags.intersection([.command, .control, .option, .shift, .function])
        let shortcuts = flags.intersection([.command, .control])
        guard shortcuts == [.command] || shortcuts == [.control],
              !flags.contains(.option), !flags.contains(.function),
              let fallback = SymbolCandidates.shortcutByKeyCode[event.keyCode] else { return false }
        let symbol = flags.contains(.shift)
            ? (Self.directPunctuationMap[event.characters ?? ""] ?? fallback) : fallback
        insertComposingSymbol(symbol, client: client)
        return true
    }

    func handleShiftedPunctuation(_ event: NSEvent, client: Any!) -> Bool {
        guard event.modifierFlags.contains(.shift),
              let chars = event.characters, chars.count == 1 else { return false }
        if let mapped = Self.directPunctuationMap[chars] {
            insertComposingSymbol(mapped, client: client)
            return true
        }
        return false
    }

    func handleShiftedPassthrough(_ event: NSEvent, client: Any!) -> Bool {
        let modifiers = event.modifierFlags.intersection([.shift, .control, .option, .command, .function])
        guard modifiers == [.shift] else { return false }
        guard !shouldTreatAsArrowLike(event) else { return false }
        let committed: String?
        if let mapped = qwertyLetterByKeyCode[event.keyCode],
           mapped.unicodeScalars.allSatisfy({ CharacterSet.letters.contains($0) }) {
            committed = mapped.uppercased()
        } else if let rawChars = event.charactersIgnoringModifiers?.lowercased(),
                  rawChars.count == 1,
                  rawChars.unicodeScalars.allSatisfy({ $0.isASCII && CharacterSet.letters.contains($0) && !CharacterSet.controlCharacters.contains($0) }) {
            committed = rawChars.uppercased()
        } else {
            committed = nil
        }
        guard let committed else { return false }
        pendingRawCommitReason = "shiftedPassthrough"
        commitRawText(committed, client: client)
        return true
    }

    func handleDirectPunctuation(_ event: NSEvent, client: Any!) -> Bool {
        guard let chars = event.characters, chars.count == 1 else { return false }
        guard !shouldTreatAsArrowLike(event) else { return false }
        if let mapped = Self.directPunctuationMap[chars] {
            insertComposingSymbol(mapped, client: client)
            return true
        }
        return false
    }

    func rememberEvent(_ event: NSEvent, chars: String, rawChars: String, modifiers: NSEvent.ModifierFlags) {
        recentEvents.append(InputEventSnapshot(
            keyCode: event.keyCode,
            chars: chars,
            raw: rawChars,
            modifiers: modifiers,
            timestamp: Date().timeIntervalSince1970
        ))
        if recentEvents.count > 8 {
            recentEvents.removeFirst(recentEvents.count - 8)
        }
    }

    func shouldTreatAsArrowLike(_ event: NSEvent) -> Bool {
        if (123...126).contains(Int(event.keyCode)) { return true }
        let arrowSet = CharacterSet(charactersIn: String(UnicodeScalar(NSUpArrowFunctionKey)!) + String(UnicodeScalar(NSDownArrowFunctionKey)!) + String(UnicodeScalar(NSLeftArrowFunctionKey)!) + String(UnicodeScalar(NSRightArrowFunctionKey)!))
        if let raw = event.charactersIgnoringModifiers,
           raw.unicodeScalars.contains(where: { arrowSet.contains($0) }) {
            return true
        }
        return false
    }

    func shouldSuppressRawCommitFromRecentQueue() -> Bool {
        let now = Date().timeIntervalSince1970
        return recentEvents.suffix(3).contains { snapshot in
            now - snapshot.timestamp < 0.6 &&
            ((123...126).contains(Int(snapshot.keyCode)) ||
             snapshot.raw.unicodeScalars.contains(where: {
                 let arrowSet = CharacterSet(charactersIn: String(UnicodeScalar(NSUpArrowFunctionKey)!) + String(UnicodeScalar(NSDownArrowFunctionKey)!) + String(UnicodeScalar(NSLeftArrowFunctionKey)!) + String(UnicodeScalar(NSRightArrowFunctionKey)!))
                 return arrowSet.contains($0)
             }))
        }
    }

    func shouldAllowRawCommit(_ text: String, reason: String) -> Bool {
        if shouldSuppressRawCommitFromRecentQueue() {
            appendRuntimeTrace("rawCommit blocked reason=\(reason) text=\(text) queue=arrowLike")
            return false
        }
        if text.unicodeScalars.contains(where: { CharacterSet.controlCharacters.contains($0) }) {
            appendRuntimeTrace("rawCommit blocked reason=\(reason) text=\(text) controlCharacter")
            return false
        }
        let allowsMappedNonASCII = (reason == "directPunctuation" || reason == "shiftedPunctuation")
        if !allowsMappedNonASCII && text.unicodeScalars.contains(where: { !$0.isASCII }) {
            let arrowSet = CharacterSet(charactersIn: String(UnicodeScalar(NSUpArrowFunctionKey)!) + String(UnicodeScalar(NSDownArrowFunctionKey)!) + String(UnicodeScalar(NSLeftArrowFunctionKey)!) + String(UnicodeScalar(NSRightArrowFunctionKey)!))
            if text.unicodeScalars.contains(where: { arrowSet.contains($0) }) {
                appendRuntimeTrace("rawCommit blocked reason=\(reason) text=\(text) functionArrowScalar")
                return false
            }
        }
        if reason == "numericPad" {
            let allowed = text.unicodeScalars.allSatisfy { Self.numericPadAllowedSet.contains($0) }
            if !allowed {
                appendRuntimeTrace("rawCommit blocked reason=\(reason) text=\(text) numericPadDisallowed")
                return false
            }
        } else if allowsMappedNonASCII {
            let allowed = text.unicodeScalars.allSatisfy {
                Self.allowedCandidatePunctuation.contains($0) || Self.rawCommitPrintableSet.contains($0)
            }
            if !allowed {
                appendRuntimeTrace("rawCommit blocked reason=\(reason) text=\(text) punctuationDisallowed")
                return false
            }
        } else {
            let allowed = text.unicodeScalars.allSatisfy { Self.rawCommitPrintableSet.contains($0) }
            if !allowed {
                appendRuntimeTrace("rawCommit blocked reason=\(reason) text=\(text) nonPrintableRaw")
                return false
            }
        }
        if candidateMode && hasComposition && reason == "numericPad" {
            appendRuntimeTrace("rawCommit blocked reason=\(reason) text=\(text) candidateModeActive")
            return false
        }
        return true
    }
}
