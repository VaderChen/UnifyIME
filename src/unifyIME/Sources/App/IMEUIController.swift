import AppKit
import InputMethodKit

protocol CandidateSelectionHandler: AnyObject {
    func didChooseCandidate(index: Int)
}

final class IMEUIController: NSObject, CandidateControllerDelegate {
    static let shared = IMEUIController()
    private let legacyCandidateControllerEnabled = false

    weak var selectionHandler: CandidateSelectionHandler?
    weak var activeClient: IMKTextInput?

    private var composingText = ""
    private var candidateEntries: [CandidateEntry] = []
    private var focusedReading: String?
    private(set) var selectedCandidateIndex = 0

    func activate(client: Any!, selectionHandler: CandidateSelectionHandler) {
        self.activeClient = client as? IMKTextInput
        self.selectionHandler = selectionHandler
        guard legacyCandidateControllerEnabled else { return }
    }

    func deactivate() {
        activeClient = nil
        selectionHandler = nil
        clear()
    }

    func clear() {
        composingText = ""
        candidateEntries = []
        focusedReading = nil
        selectedCandidateIndex = 0
        guard legacyCandidateControllerEnabled else { return }
        onMainActor { gCurrentCandidateController?.delegate = nil }
        // Diagnostics: keep legacy candidate controller from being force-hidden here
        // while tracing who dismisses the basic candidate window unexpectedly.
        // gCurrentCandidateController?.visible = false
    }

    func update(composingText: String, candidateEntries: [CandidateEntry], selectedIndex: Int, focusedReading: String?, anchor: CGPoint?) {
        self.composingText = composingText
        self.candidateEntries = candidateEntries
        self.focusedReading = focusedReading
        self.selectedCandidateIndex = max(0, min(selectedIndex, max(candidateEntries.count - 1, 0)))
        guard legacyCandidateControllerEnabled else { return }
        guard !candidateEntries.isEmpty else {
            // Diagnostics: suspend legacy force-hide path.
            // gCurrentCandidateController?.visible = false
            return
        }
        let index = UInt(self.selectedCandidateIndex)
        onMainActor {
            if gCurrentCandidateController == nil {
                gCurrentCandidateController = CandidateController.preferred
            }
            gCurrentCandidateController?.delegate = self
            gCurrentCandidateController?.selectedCandidateIndex = index
            if let controller = gCurrentCandidateController, let anchor {
                controller.windowTopLeftPoint = NSPoint(x: anchor.x, y: anchor.y + 22)
                controller.visible = true
            }
        }
    }

    /// 候選窗屬於 @MainActor；主執行緒直接執行，其他執行緒改以非同步交付，避免 main.sync 死鎖。
    private func onMainActor(_ work: @escaping @MainActor () -> Void) {
        if Thread.isMainThread {
            MainActor.assumeIsolated { work() }
        } else {
            DispatchQueue.main.async { work() }
        }
    }

    func highlightPrevious() -> Bool {
        guard legacyCandidateControllerEnabled else { return false }
        guard !candidateEntries.isEmpty else { return false }
        if selectedCandidateIndex > 0 {
            selectedCandidateIndex -= 1
            return true
        }
        return false
    }

    func highlightNext() -> Bool {
        guard legacyCandidateControllerEnabled else { return false }
        guard !candidateEntries.isEmpty else { return false }
        if selectedCandidateIndex + 1 < candidateEntries.count {
            selectedCandidateIndex += 1
            return true
        }
        return false
    }

    func candidateCountForController(_ controller: CandidateController) -> UInt {
        guard legacyCandidateControllerEnabled else { return 0 }
        return UInt(candidateEntries.count)
    }

    func candidateController(_ controller: CandidateController, candidateAtIndex index: UInt) -> String {
        guard legacyCandidateControllerEnabled else { return "" }
        guard candidateEntries.indices.contains(Int(index)) else { return "" }
        return candidateEntries[Int(index)].text
    }

    func candidateController(_ controller: CandidateController, readingAtIndex index: UInt) -> String? {
        guard legacyCandidateControllerEnabled else { return nil }
        return focusedReading
    }

    func candidateController(_ controller: CandidateController, requestExplanationFor candidate: String, reading: String) -> String? {
        guard legacyCandidateControllerEnabled else { return nil }
        return nil
    }

    func candidateController(_ controller: CandidateController, didSelectCandidateAtIndex index: UInt) {
        guard legacyCandidateControllerEnabled else { return }
        selectedCandidateIndex = Int(index)
        selectionHandler?.didChooseCandidate(index: Int(index))
    }
}
