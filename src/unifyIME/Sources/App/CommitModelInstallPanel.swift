import AppKit

final class CommitModelInstallPanel: NSObject {
    static let shared = CommitModelInstallPanel()

    private var job: CommitModelInstallJob?
    private var menuDescription = "本機模型安裝進度…"
    var progressMenuTitle: String? { job == nil ? nil : menuDescription }

    private let message = NSTextField(labelWithString: "")
    private let progress = NSProgressIndicator()
    private let button = NSButton(title: "取消", target: nil, action: nil)
    private let downloadButton = NSButton(title: "下載並安裝", target: nil, action: nil)
    private lazy var panel = buildPanel()

    func confirmDownload() {
        guard job == nil else { show(); return }
        guard let size = CommitModel.downloadSize, size > 0 else { return }
        let amount = ByteCountFormatter.string(fromByteCount: size, countStyle: .file)
        message.stringValue = "將從 GitHub 下載 \(amount)。安裝後，排序與讀音校正會在你的 Mac 上執行。"
        progress.isHidden = true
        downloadButton.isHidden = false
        button.title = "取消"
        show()
    }

    @objc private func startDownload() {
        guard panel.isVisible, !downloadButton.isHidden else { return }
        begin(from: nil)
    }

    func begin(from directory: String?) {
        guard job == nil else { show(); return }
        let task = CommitModelInstallJob { update in
            DispatchQueue.main.async { CommitModelInstallPanel.shared.update(update) }
        }
        job = task
        downloadButton.isHidden = true
        progress.isHidden = false
        menuDescription = "本機模型安裝進度…"
        button.title = "取消"
        button.isEnabled = true
        update(.status("正在準備安裝本機模型…"))
        show()
        DispatchQueue.global(qos: .utility).async {
            let result = Result { try CommitModel.installAssets(from: directory, job: task) }
            DispatchQueue.main.async { CommitModelInstallPanel.shared.finish(result, task: task) }
        }
    }

    func show() {
        NSApp.activate(ignoringOtherApps: true)
        panel.makeKeyAndOrderFront(nil)
        panel.orderFrontRegardless()
    }

    private func buildPanel() -> NSPanel {
        let view = NSView()
        let window = NSPanel(contentRect: NSRect(x: 0, y: 0, width: 425, height: 151),
                             styleMask: [.titled, .closable], backing: .buffered, defer: false)
        window.title = "本機 AI 輔助選字"
        window.isReleasedWhenClosed = false
        window.hidesOnDeactivate = false
        window.level = .floating
        window.collectionBehavior = [.moveToActiveSpace, .fullScreenAuxiliary]
        window.contentView = view
        window.center()

        message.lineBreakMode = .byWordWrapping
        message.maximumNumberOfLines = 3
        progress.minValue = 0
        progress.maxValue = 1
        button.target = self
        button.action = #selector(toggleButton)
        button.keyEquivalent = "\u{1b}"
        downloadButton.target = self
        downloadButton.action = #selector(startDownload)
        downloadButton.keyEquivalent = "\r"

        for control in [message, progress, button, downloadButton] {
            control.translatesAutoresizingMaskIntoConstraints = false
            view.addSubview(control)
        }
        NSLayoutConstraint.activate([
            message.topAnchor.constraint(equalTo: view.topAnchor, constant: 20),
            message.leadingAnchor.constraint(equalTo: view.leadingAnchor, constant: 20),
            message.trailingAnchor.constraint(equalTo: view.trailingAnchor, constant: -20),
            progress.leadingAnchor.constraint(equalTo: message.leadingAnchor),
            progress.trailingAnchor.constraint(equalTo: message.trailingAnchor),
            progress.topAnchor.constraint(equalTo: view.topAnchor, constant: 82),
            button.trailingAnchor.constraint(equalTo: message.trailingAnchor),
            button.bottomAnchor.constraint(equalTo: view.bottomAnchor, constant: -16),
            downloadButton.trailingAnchor.constraint(equalTo: button.leadingAnchor, constant: -12),
            downloadButton.centerYAnchor.constraint(equalTo: button.centerYAnchor),
        ])
        return window
    }

    private func update(_ update: CommitModelInstallJob.Update) {
        guard let job, !job.isCancelled else { return }
        switch update {
        case .status(let text):
            progress.isIndeterminate = true
            progress.startAnimation(nil)
            message.stringValue = text
            menuDescription = text
        case .download(let file, let received, let total):
            let fraction = Double(received) / Double(total)
            progress.stopAnimation(nil)
            progress.isIndeterminate = false
            progress.doubleValue = fraction
            let actual = ByteCountFormatter.string(fromByteCount: received, countStyle: .file)
            let expected = ByteCountFormatter.string(fromByteCount: total, countStyle: .file)
            menuDescription = "正在下載\(file) \(Int(fraction * 100))%"
            message.stringValue = "\(menuDescription)（\(actual)／\(expected)）"
        }
    }

    private func finish(_ result: Result<Void, Error>, task: CommitModelInstallJob) {
        guard job === task else { return }
        job = nil
        progress.stopAnimation(nil)
        progress.isIndeterminate = false
        progress.doubleValue = 0
        button.title = "關閉"
        button.isEnabled = true
        if CommitModel.hasAssets {
            CommitModel.setEnabled(true)
            message.stringValue = "本機 AI 輔助選字已啟用。"
            progress.doubleValue = 1
        } else if task.isCancelled {
            message.stringValue = "已取消本機模型安裝。可從輸入法選單重新開始。"
        } else if case .failure(let error) = result {
            message.stringValue = error.localizedDescription
        } else {
            message.stringValue = "安裝完成後找不到可用的本機模型。"
        }
    }

    @objc private func toggleButton() {
        guard let job else { panel.orderOut(nil); return }
        job.cancel()
        button.isEnabled = false
        message.stringValue = "正在取消本機模型安裝…"
        menuDescription = "正在取消本機模型安裝…"
    }
}
