import AppKit
import Carbon
import InputMethodKit
import UserNotifications

@objc(SessionCtl)
final class SessionCtl: IMKInputController, CandidateSelectionHandler {
    var shiftLanguageGesture = ShiftLanguageGesture()
    // InputMethodKit 可能把同一事件交給多個 session，僅切換一次。
    static var lastShiftToggleTimestamp: TimeInterval?
    struct InputEventSnapshot {
        let keyCode: UInt16
        let chars: String
        let raw: String
        let modifiers: NSEvent.ModifierFlags
        let timestamp: TimeInterval
    }

    struct CandidateUIState {
        var isWindowRequested = false
        var restoresPendingReadingOnCancel = false
        var lockedCursorLocation: Int?
    }

    struct CompositionUndoSnapshot {
        let readings: [String]
        let trailingReadings: [String]
        let currentReading: String
        let compositionCursorIndex: Int?
        let rawReadingSymbols: [String]
        let rawInputTokens: [String]
        let selectedCandidateEntryHint: CandidateEntry?
        let selectedCandidateIndex: Int
        let candidateMode: Bool
        let candidateUI: CandidateUIState
        let segmentOverrides: [CompositionSegmentKey: String]
        let explicitLockedKeys: Set<CompositionSegmentKey>
        let previewSegmentOverrides: [CompositionSegmentKey: String]
        let mergedCompositionActive: Bool
        let detectedEnglishCandidates: [(rawStart: Int, rawEnd: Int, text: String)]
        let targetState: MultiTargetCompositionState
        let replayedRawTokenCount: Int
        let rawReplayBaseline: MultiTargetCompositionState
        let cachedRawInputBuffer: String?
    }

    var readings: [String] = []
    var trailingReadings: [String] = []
    var currentReading = ""
    var compositionCursorIndex: Int?
    var rawReadingSymbols: [String] = []
    var rawInputTokens: [String] = []
    let selectionSessionID = UUID().uuidString
    var selectionSentenceID = UUID().uuidString
    var selectionSequence = 0
    var selectedCandidateEntryHint: CandidateEntry?
    var suspendSelectedCandidateEntryHint = false
    var selectedCandidateIndex = 0 {
        didSet {
            if suspendSelectedCandidateEntryHint {
                selectedCandidateEntryHint = nil
            } else if selectedCandidateIndex == 0 {
                selectedCandidateEntryHint = nil
            } else if let cachedUnifiedPrediction {
                let previousEntries = candidateEntries(prediction: cachedUnifiedPrediction)
                if previousEntries.indices.contains(selectedCandidateIndex) {
                    selectedCandidateEntryHint = previousEntries[selectedCandidateIndex]
                }
            }
            invalidateSnapshot()
            if selectedCandidateIndex != oldValue {
                appendFocusedTrace("selectedIndex.change old=\(oldValue) new=\(selectedCandidateIndex) route=\(lastRouteDebug) candidateMode=\(candidateMode) basicRequested=\(basicCandidateWindowRequested) readings=\(readings.joined(separator: "/")) current=\(currentReading)")
            }
        }
    }
    var lastInputDebug = "（尚未輸入）"
    var lastRouteDebug = "（尚未觸發）"
    var lastCommitReason = "（尚未送出）"
    var pendingRawCommitReason = "commitRawText"
    var lastCandidateNumberKeyCode: UInt16?
    var vocabularySelectionAnchor: Int?
    var candidateMode = false {
        didSet { invalidateSnapshot() }
    }
    var candidateUI = CandidateUIState()
    var basicCandidateWindowRequested: Bool {
        get { candidateUI.isWindowRequested }
        set {
            candidateUI.isWindowRequested = newValue
            if !newValue {
                candidateUI.restoresPendingReadingOnCancel = false
                candidateUI.lockedCursorLocation = nil
            }
        }
    }
    var lockedDisplayCursorLocation: Int? {
        get { candidateUI.lockedCursorLocation }
        set { candidateUI.lockedCursorLocation = newValue }
    }
    var suppressCommitUntil = Date.distantPast
    var recentEvents: [InputEventSnapshot] = []
    var segmentOverrides: [CompositionSegmentKey: String] = [:]
    var explicitLockedKeys = Set<CompositionSegmentKey>()
    var previewSegmentOverrides: [CompositionSegmentKey: String] = [:]
    var mergedCompositionActive = false
    var detectedEnglishCandidates: [(rawStart: Int, rawEnd: Int, text: String)] = []
    var primaryTargetID: String { CompositionLanguageRegistry.targets[0].id }
    var targetState = MultiTargetCompositionState(targets: CompositionLanguageRegistry.targets)
    var cachedUnifiedPrediction: UnifiedCompositionPrediction?
    var pendingRawReplayWorkItem: DispatchWorkItem?
    var pendingMergeWorkItem: DispatchWorkItem?
    var replayedRawTokenCount = 0
    var rawReplayBaseline = MultiTargetCompositionState(targets: CompositionLanguageRegistry.targets)
    var rawReplayCacheOrder: [String] = []
    let rawReplayCacheLimit = 64
    var rawReplayStateCache: [String: MultiTargetCompositionState] = [:]
    var pendingCommitModelPreparation: DispatchWorkItem?
    var lastCompositionKeyTime: DispatchTime?
    var pendingModelPreview: DispatchWorkItem?
    /// 預覽採用另一種切法時，該切法的讀音。
    var previewedSplit: [String]?
    var preparedCommitModel: CommitModel.Ticket?
    var preparedReadingCount = 0
    var recentText = RecentText()
    /// 這次組字之前的英文詞。組字期間不變，只讀取一次。
    var precedingEnglish: PrecedingEnglish?
    var cachedRawInputBuffer: String?
    var compositionUndoStack: [CompositionUndoSnapshot] = []
    var rawInputBuffer: String {
        if let cached = cachedRawInputBuffer { return cached }
        let buffer = rawInputTokens.filter { !$0.hasPrefix("<") }.joined()
        cachedRawInputBuffer = buffer
        return buffer
    }
}
