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
        preparedReadingCount = 0
    }

    func prepareCommitModel(_ input: IMKTextInput) {
        cancelPendingPreview()
        pendingCommitModelPreparation?.cancel()
        pendingCommitModelPreparation = nil
        guard let model = CommitModel.shared, !candidateMode,
              vocabularySelectionAnchor == nil, CommitModelRequest.permitsLocks(explicitLockedKeys),
              hasComposition else {
            preparedCommitModel?.cancel()
            preparedCommitModel = nil
            preparedReadingCount = 0
            return
        }

        let count = allReadings.count
        let syllableCompleted = currentReading.isEmpty && count > preparedReadingCount
        preparedReadingCount = count
        let lastKey = lastCompositionKeyTime ?? .now()
        // 打完一個音節就開始預測，使用者按 Enter 時通常已有結果。音節打到一半、刪除或移動
        // 游標時，等輸入稍停再預測。兩者都在按鍵處理完之後才執行。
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
        if syllableCompleted {
            DispatchQueue.main.async(execute: preparation)
        } else {
            DispatchQueue.main.asyncAfter(deadline: .now() + .milliseconds(90), execute: preparation)
        }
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
            // 模型輸出與讀音逐格對應，AppKit 的游標則以 UTF-16 計算。
            // 副本補完音節時可能新增詞界。游標後方的音節數保持不變。
            let suffixCount = self.allReadings.count - self.currentCompositionCursorIndex()
            let index = max(0, request.readings.count - suffixCount)
            self.renderMarkedText(input, preview: answer, previewCursor: answer.prefix(request.characterCount(ofReadings: index)).utf16.count)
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
        let output = model.interactiveAnswer(request, prepared: preparedCommitModel, mayWait: waitForModel)
        model.noteCommitted(request, output)
        return output
    }

    /// 游標前的文字。應用程式不提供時，改用輸入法自己送出的文字。
    private func commitModelLeftContext(_ input: IMKTextInput) -> String {
        let marked = input.markedRange()
        let insertion = marked.location == NSNotFound ? input.selectedRange().location : marked.location
        guard insertion != NSNotFound, insertion > 0 else { return recentText.context(provided: "") }
        let length = min(CommitModelRequest.leftContextLength, insertion)
        let range = NSRange(location: insertion - length, length: length)
        return recentText.context(provided: input.attributedSubstring(from: range)?.string ?? "")
    }
}
