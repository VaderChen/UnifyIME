import AppKit
import InputMethodKit

extension SessionCtl {
    private func cancelPendingPreview() {
        pendingModelPreview?.cancel()
        pendingModelPreview = nil
        previewedSplit = nil
    }

    /// 預覽採用另一種切法時，選字和移動游標都以畫面上的切法為準。
    func adoptPreviewedSplit() {
        guard let readings = previewedSplit, currentReading.isEmpty,
              let split = MixedCompositionResolver.alternatives(to: unifiedState())
                .first(where: { $0.state.allReadings == readings }) else { return }
        previewedSplit = nil
        applyUnifiedState(split.state)
        rebaseRawReplayOnCurrentState()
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
        // 打完一個音節就開始預測，使用者按 Enter 時通常已有結果。沒打聲調但已能成字的音節
        // 可能就是最後一個字，也不等待；使用者繼續打字時，過時的計算會很快放棄。
        // 不能拼成一個音節的按鍵含有還沒辨識的英文，每次按鍵都可能是最後一個字，同樣不等待。
        // 音節打到一半、刪除或移動游標時，等輸入稍停再預測。都在按鍵處理完之後才執行。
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
        let syllable = Self.analyzeSyllablePrefix(currentReading)
        if syllableCompleted || syllable.complete || !currentReading.isEmpty && !syllable.possible {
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
                  // 英文還顯示成注音時不預覽，混打辨識完成後會再排定。
                  self.pendingMergedState() == nil, ModelPreviewDelay.milliseconds == delay,
                  let answer = ticket.answer(until: .now()), answer.text != request.baseline,
                  input.markedRange() == marked, self.modelRequest(input) == request else { return }
            // 模型輸出與讀音逐格對應，AppKit 的游標則以 UTF-16 計算。
            // 副本補完音節時可能新增詞界。游標後方的音節數保持不變。
            let suffixCount = self.allReadings.count - self.currentCompositionCursorIndex()
            let split = answer.request
            let length = split.characterCount(ofReadings: max(0, split.readings.count - suffixCount))
            self.previewedSplit = split.readings == request.readings ? nil : split.readings
            self.renderMarkedText(input, preview: answer.text, previewCursor: answer.text.prefix(length).utf16.count)
        }
        pendingModelPreview = preview
        // 兩個條件都滿足才顯示。即使模型較慢，主執行緒也不等待。
        ticket.notifyWhenReady(DispatchWorkItem {
            DispatchQueue.main.asyncAfter(deadline: lastKey + .milliseconds(delay), execute: preview)
        })
    }

    private func modelRequest(_ input: IMKTextInput) -> CommitModelRequest? {
        // 英文在停頓前仍顯示成注音。先在副本上完成混打辨識，按 Enter 時才能直接採用預測結果。
        let merged = pendingMergedState()
        var state = merged ?? unifiedState()
        let prediction: String
        if merged == nil, state.currentReading.isEmpty {
            prediction = snapshot().markedText
        } else {
            // 只在副本上補齊最後一個音節，讓使用者仍能接著輸入聲調。
            UnifiedCompositionEngine.finalizePendingReadingForCommit(state: &state)
            prediction = UnifiedCompositionEngine.predict(state).presentation.markedText
        }
        return CommitModelRequest(baseline: prediction, state: state, left: leftContext(of: input))
    }

    func resolveCommitModel(_ baseline: String, input: IMKTextInput, waitForModel: Bool) -> String {
        defer { cancelCommitModelPreparation() }
        guard let model = CommitModel.shared, !candidateMode,
              let request = CommitModelRequest(baseline: baseline, state: unifiedState(),
                                               left: leftContext(of: input)) else { return baseline }
        // 系統失焦、修飾鍵與應用程式快捷鍵路徑不等候工作程序。
        let answer = model.interactiveAnswer(request, prepared: preparedCommitModel, mayWait: waitForModel)
        model.noteCommitted(answer)
        return answer.text
    }

    /// 游標前的文字。應用程式不提供時，改用輸入法自己送出的文字。
    func leftContext(of input: IMKTextInput) -> String {
        let marked = input.markedRange()
        let insertion = marked.location == NSNotFound ? input.selectedRange().location : marked.location
        guard insertion != NSNotFound, insertion > 0 else { return recentText.context(provided: "") }
        let length = min(CommitModelRequest.leftContextLength, insertion)
        let range = NSRange(location: insertion - length, length: length)
        return recentText.context(provided: input.attributedSubstring(from: range)?.string ?? "")
    }
}
