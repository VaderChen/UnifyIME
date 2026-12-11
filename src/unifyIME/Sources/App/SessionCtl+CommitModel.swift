import AppKit
import InputMethodKit

extension SessionCtl {
    func cancelCommitModelPreparation() {
        pendingCommitModelPreparation?.cancel()
        pendingCommitModelPreparation = nil
        preparedCommitModel?.cancel()
        preparedCommitModel = nil
    }

    func prepareCommitModel(_ input: IMKTextInput) {
        pendingCommitModelPreparation?.cancel()
        pendingCommitModelPreparation = nil
        guard let model = CommitModel.shared, !candidateMode,
              vocabularySelectionAnchor == nil, CommitModelRequest.permitsLocks(explicitLockedKeys),
              allReadings.count + (currentReading.isEmpty ? 0 : 1) >= 3 else {
            preparedCommitModel?.cancel()
            preparedCommitModel = nil
            return
        }

        // 等輸入稍停再預測。候選顯示與鍵盤事件照常進行。
        let preparation = DispatchWorkItem { [weak self, weak input] in
            guard let self, let input else { return }
            self.pendingCommitModelPreparation = nil
            var state = self.unifiedState()
            let prediction: String
            if state.currentReading.isEmpty {
                prediction = self.snapshot().markedText
            } else {
                UnifiedCompositionEngine.finalizePendingReadingForCommit(state: &state)
                prediction = UnifiedCompositionEngine.predict(state).presentation.markedText
            }
            let request = CommitModelRequest(baseline: prediction, state: state, left: self.commitModelLeftContext(input))
            guard self.preparedCommitModel?.request != request || self.preparedCommitModel == nil else { return }
            self.preparedCommitModel?.cancel()
            self.preparedCommitModel = request.map(model.submit)
        }
        pendingCommitModelPreparation = preparation
        DispatchQueue.main.asyncAfter(deadline: .now() + .milliseconds(90), execute: preparation)
    }

    func resolveCommitModel(_ baseline: String, input: IMKTextInput, waitForModel: Bool) -> String {
        defer { cancelCommitModelPreparation() }
        guard let model = CommitModel.shared, !candidateMode,
              let request = CommitModelRequest(baseline: baseline, state: unifiedState(),
                                               left: commitModelLeftContext(input)) else { return baseline }
        // 系統失焦、修飾鍵與應用程式快捷鍵路徑不等候工作程序。
        return model.interactiveAnswer(request, prepared: preparedCommitModel, mayWait: waitForModel)
    }

    private func commitModelLeftContext(_ input: IMKTextInput) -> String {
        let marked = input.markedRange()
        let insertion = marked.location == NSNotFound ? input.selectedRange().location : marked.location
        guard insertion != NSNotFound, insertion > 0 else { return "" }
        let length = min(64, insertion)
        let range = NSRange(location: insertion - length, length: length)
        return input.attributedSubstring(from: range)?.string ?? ""
    }
}
