import Foundation

/// 讓背景安裝程序在不同下載與驗證階段共用取消信號。
final class CommitModelInstallJob: @unchecked Sendable {
    enum Update: Sendable {
        case status(String)
        case download(String, received: Int64, total: Int64)
    }

    private let lock = NSLock()
    private let onUpdate: @Sendable (Update) -> Void
    private var process: Process?
    private var cancelled = false

    init(onUpdate: @escaping @Sendable (Update) -> Void) {
        self.onUpdate = onUpdate
    }

    var isCancelled: Bool { lock.withLock { cancelled } }

    func cancel() {
        lock.withLock {
            cancelled = true
            if let process, process.isRunning { process.terminate() }
        }
    }

    func checkCancellation() throws {
        if isCancelled { throw CancellationError() }
    }

    func report(_ update: Update) {
        if !isCancelled { onUpdate(update) }
    }

    func run(_ child: Process, readOutput: () -> Void = {}) throws -> Int32 {
        try lock.withLock {
            guard !cancelled else { throw CancellationError() }
            try child.run()
            process = child
        }
        defer { lock.withLock { process = nil } }
        readOutput()
        child.waitUntilExit()
        try checkCancellation()
        return child.terminationStatus
    }

    func readProgress(from output: FileHandle) -> String? {
        var pending = Data()
        var failure: String?
        while true {
            let data = output.availableData
            if data.isEmpty { break }
            pending.append(data)
            while let end = pending.firstIndex(of: 10) {
                let line = String(decoding: pending[..<end], as: UTF8.self)
                pending.removeSubrange(...end)
                if line.hasPrefix("模型安裝失敗：") {
                    failure = line
                } else if line.hasPrefix("commit_model_install\t") {
                    let fields = line.split(separator: "\t")
                    guard fields.count == 4 else { continue }
                    if fields[1] == "verify" {
                        report(.status("正在驗證並安裝模型權重…"))
                    } else if fields[1] == "download", let received = Int64(fields[2]), let total = Int64(fields[3]),
                              total > 0, 0...total ~= received {
                        report(.download("模型權重", received: received, total: total))
                    }
                }
            }
        }
        return failure
    }
}
