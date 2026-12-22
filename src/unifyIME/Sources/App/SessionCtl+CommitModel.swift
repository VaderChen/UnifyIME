import AppKit
import InputMethodKit

extension SessionCtl {
    private func cancelPendingPreview() {
        pendingModelPreview?.cancel()
        pendingModelPreview = nil
    }

    func cancelCommitModelPreparation() {
        cancelPendingPreview()
        pendingCommitModelPreparation?.cancel()
        pendingCommitModelPreparation = nil
        preparedCommitModel?.cancel()
        preparedCommitModel = nil
    }

    func prepareCommitModel(_ input: IMKTextInput) {
        cancelPendingPreview()
        pendingCommitModelPreparation?.cancel()
        pendingCommitModelPreparation = nil
        guard let model = CommitModel.shared, !candidateMode,
              vocabularySelectionAnchor == nil, CommitModelRequest.permitsLocks(explicitLockedKeys),
              allReadings.count >= (currentReading.isEmpty ? 3 : 1) else {
            preparedCommitModel?.cancel()
            preparedCommitModel = nil
            return
        }

        let lastKey = lastCompositionKeyTime ?? .now()
        // 等輸入稍停再預測。候選顯示與鍵盤事件照常進行。
        let preparation = DispatchWorkItem { [weak self, weak input] in
            guard let self, let input else { return }
            self.pendingCommitModelPreparation = nil
            guard CommitModel.shared === model, let request = self.modelRequest(input) else {
                self.cancelCommitModelPreparation()
                return
            }
            if self.preparedCommitModel?.request != request {
                self.preparedCommitModel?.cancel()
                self.preparedCommitModel = model.submit(request)
            }
            self.scheduleModelPreview(input, model: model, lastKey: lastKey)
        }
        pendingCommitModelPreparation = preparation
        DispatchQueue.main.asyncAfter(deadline: .now() + .milliseconds(90), execute: preparation)
    }

    private func scheduleModelPreview(_ input: IMKTextInput, model: CommitModel, lastKey: DispatchTime) {
        let delay = ModelPreviewDelay.milliseconds
        guard delay > 0, let ticket = preparedCommitModel else { return }
        let request = ticket.request
        let marked = input.markedRange()
        let preview = DispatchWorkItem { [weak self, weak input, weak ticket] in
            guard let self, let input, let ticket, self.preparedCommitModel === ticket,
                  self.hasComposition, !self.candidateMode, !self.basicCandidateWindowRequested,
                  self.vocabularySelectionAnchor == nil, CommitModel.shared === model,
                  ModelPreviewDelay.milliseconds == delay,
                  let answer = ticket.answer(until: .now()), answer != request.baseline,
                  input.markedRange() == marked, self.modelRequest(input) == request else { return }
            // 模型輸出與讀音一一對應，AppKit 的游標則以 UTF-16 計算。
            // 副本補完音節時可能新增詞界。游標後方的音節數保持不變。
            let suffixCount = self.allReadings.count - self.currentCompositionCursorIndex()
            let index = max(0, request.readings.count - suffixCount)
            self.renderMarkedText(input, preview: answer, previewCursor: answer.prefix(index).utf16.count)
        }
        pendingModelPreview = preview
        // 兩個條件都滿足才顯示。即使模型較慢，主執行緒也不等待。
        ticket.notifyWhenReady(DispatchWorkItem {
            DispatchQueue.main.asyncAfter(deadline: lastKey + .milliseconds(delay), execute: preview)
        })
    }

    private func modelRequest(_ input: IMKTextInput) -> CommitModelRequest? {
        var state = unifiedState()
        let prediction: String
        if state.currentReading.isEmpty {
            prediction = snapshot().markedText
        } else {
            // 只在副本上補齊最後一個音節，讓使用者仍能接著輸入聲調。
            UnifiedCompositionEngine.finalizePendingReadingForCommit(state: &state)
            prediction = UnifiedCompositionEngine.predict(state).presentation.markedText
        }
        return CommitModelRequest(baseline: prediction, state: state, left: commitModelLeftContext(input))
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
