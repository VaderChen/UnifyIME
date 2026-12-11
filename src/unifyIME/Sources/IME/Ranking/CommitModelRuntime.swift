import Darwin
import Foundation

struct CommitModelRuntime: Decodable {
    static let archive = "UnifyIME-CommitModel-Runtime-arm64.zip"
    static let bundleName = "UnifyIMECommitModelRuntime.app"
    static let identifier = "com.vader.UnifyIME.CommitModelRuntime"
    let size: Int64
    let sha256: String

    var isValid: Bool {
        (1...536_870_912).contains(size) && sha256.count == 64
            && sha256.allSatisfy { $0.isASCII && $0.isHexDigit && !$0.isUppercase }
    }

    func python(in root: URL) -> URL? {
        let folder = root.appendingPathComponent("Runtime-\(sha256)", isDirectory: true)
        let marker = folder.appendingPathComponent(".verified")
        let python = folder.appendingPathComponent(Self.bundleName + "/Contents/Resources/runtime/bin/python3.12")
        guard (try? String(contentsOf: marker, encoding: .utf8)) == sha256,
              FileManager.default.isExecutableFile(atPath: python.path) else { return nil }
        return python
    }

    func install(in root: URL, from directory: URL?, releaseURL: URL) throws -> URL {
        let fm = FileManager.default
        guard isValid else { throw ReleaseUpdater.failure("模型執行環境的校驗資料無效。") }
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
        let descriptor = open(root.appendingPathComponent(".runtime-install.lock").path, O_CREAT | O_WRONLY, 0o600)
        guard descriptor >= 0 else { throw ReleaseUpdater.failure("無法鎖定模型執行環境的安裝目錄。") }
        defer { close(descriptor) }
        guard flock(descriptor, LOCK_EX) == 0 else { throw ReleaseUpdater.failure("無法鎖定模型執行環境的安裝目錄。") }
        if let existing = python(in: root) { return existing }
        let stage = root.appendingPathComponent(".runtime-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: stage, withIntermediateDirectories: false)
        defer { try? fm.removeItem(at: stage) }
        let payload = stage.appendingPathComponent("payload", isDirectory: true)
        try fm.createDirectory(at: payload, withIntermediateDirectories: false)

        let archive: URL
        if let directory {
            // 驗證與解開使用同一份快照，避免來源在兩個操作間被其他程序改寫。
            archive = stage.appendingPathComponent(Self.archive)
            try fm.copyItem(at: directory.appendingPathComponent(Self.archive), to: archive)
        } else {
            archive = stage.appendingPathComponent(Self.archive)
            let url = releaseURL.appendingPathComponent(Self.archive)
            _ = try ReleaseUpdater.run("/usr/bin/curl", [
                "-q", "--proto", "=https", "--proto-redir", "=https", "--location",
                "--fail", "--silent", "--show-error", "--connect-timeout", "30",
                "--speed-limit", "1024", "--speed-time", "120", "--max-filesize", String(size),
                "--user-agent", "UnifyIME-CommitModel", "--output", archive.path, url.absoluteString
            ])
        }
        try ReleaseUpdater.verifyFile(archive, size: size, sha256: sha256)
        _ = try ReleaseUpdater.run("/usr/bin/ditto", ["-x", "-k", archive.path, payload.path])
        let app = payload.appendingPathComponent(Self.bundleName)
        try ReleaseUpdater.verifyApp(app, identifier: Self.identifier)
        let executable = app.appendingPathComponent("Contents/Resources/runtime/bin/python3.12")
        guard fm.isExecutableFile(atPath: executable.path) else { throw ReleaseUpdater.failure("模型執行環境缺少 Python。") }
        try sha256.write(to: payload.appendingPathComponent(".verified"), atomically: true, encoding: .utf8)
        let final = root.appendingPathComponent("Runtime-\(sha256)")
        try fm.moveItem(at: payload, to: final)
        guard let installed = python(in: root) else { throw ReleaseUpdater.failure("無法載入已安裝的模型執行環境。") }
        return installed
    }
}
