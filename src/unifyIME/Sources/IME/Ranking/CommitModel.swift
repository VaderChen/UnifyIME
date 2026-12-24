import Darwin
import Foundation

struct CommitModelRequest: Encodable, Equatable {
    let left: String
    let readings: [String]
    /// 每個讀音一格。中文和標點各佔一字，英文詞整段佔一格。
    let units: [String]
    private let clauses: [Range<Int>]

    var baseline: String { units.joined() }

    private enum CodingKeys: String, CodingKey { case left, readings, units = "baseline", clauses }

    static func permitsLocks(_ locked: Set<CompositionSegmentKey>) -> Bool {
        locked.allSatisfy { $0.length == 1 && isFixed($0.reading) }
    }

    /// 標點、英文詞和語言間的空格沒有注音，模型只能把它們當作前文。
    private static func isFixed(_ reading: String) -> Bool {
        !SymbolCandidates.values(for: reading).isEmpty
            || !reading.isEmpty && reading.utf8.allSatisfy { (32...126).contains($0) }
    }

    init?(baseline: String, state: UnifiedCompositionState, left: String) {
        let readings = state.allReadings
        guard state.currentReading.isEmpty, Self.permitsLocks(state.explicitLockedKeys),
              state.selectedCandidateIndex == 0, (1...96).contains(readings.count) else { return nil }
        var units: [String] = []
        var clauses: [Range<Int>] = []
        var start = 0
        var rest = baseline[...]
        for (index, reading) in readings.enumerated() {
            let unit: String
            if Self.isFixed(reading) {
                let key = CompositionSegmentKey(start: index, length: 1, reading: reading)
                unit = state.segmentOverrides[key] ?? reading
                if start < index { clauses.append(start..<index) }
                start = index + 1
            } else {
                unit = String(rest.prefix(1))
                guard !unit.isEmpty, unit.unicodeScalars.allSatisfy(HanCharacter.contains) else { return nil }
            }
            guard !unit.isEmpty, rest.hasPrefix(unit) else { return nil }
            rest = rest.dropFirst(unit.count)
            units.append(unit)
        }
        if start < readings.count { clauses.append(start..<readings.count) }
        guard rest.isEmpty, !clauses.isEmpty else { return nil }
        self.left = String(left.suffix(64))
        self.readings = readings
        self.units = units
        self.clauses = clauses
    }

    /// 前幾個讀音對應的字數。模型不改變任何一格的長度。
    func characterCount(ofReadings count: Int) -> Int {
        units.prefix(count).reduce(0) { $0 + $1.count }
    }

    /// 核對模型回覆，並保留個人詞和選字紀錄。回覆動到子句以外的內容時不採用。
    func accepted(_ output: String) -> String? {
        var rest = output[...]
        var result: [String] = []
        for (index, unit) in units.enumerated() {
            let value = String(rest.prefix(unit.count))
            rest = rest.dropFirst(unit.count)
            guard value == unit || clauses.contains(where: { $0.contains(index) }) && value.count == 1
                    && value.unicodeScalars.allSatisfy(HanCharacter.contains) else { return nil }
            result.append(value)
        }
        guard rest.isEmpty else { return nil }
        return Self.preservingPreferences(result, baseline: units, readings: readings).joined()
    }

    /// 在模型工作佇列核對實際改字處，只保留原組字已命中的個人詞或選字紀錄。
    static func preservingPreferences(_ output: [String], baseline original: [String], readings: [String]) -> [String] {
        guard output != original else { return output }
        var result = output
        guard original.count == readings.count, result.count == readings.count else { return original }
        let changed = original.indices.filter { original[$0] != result[$0] }
        positions: for position in changed {
            for start in max(0, position - 7)...position {
                var key = readings[start..<position].joined()
                for end in (position + 1)...min(start + 8, readings.count) {
                    key += readings[end - 1]
                    let entries = PersonalVocabularyStore.entries(reading: key)
                    guard !entries.isEmpty || UserFrequencyStore.hasSelections(languageID: "zh-Hant", reading: key)
                        else { continue }
                    let surface = original[start..<end].joined()
                    if entries.contains(where: { $0.priority >= 0 && $0.surface == surface &&
                        $0.syllables.elementsEqual(readings[start..<end]) }) ||
                        UserFrequencyStore.frequency(languageID: "zh-Hant", reading: key, surface: surface) > 0 {
                        result[position] = original[position]
                        continue positions
                    }
                }
            }
        }
        return result
    }
}

/// 同一程序只保留一個模型工作程序。IPC、模型啟動和推論一律離開 IMK 事件執行緒。
final class CommitModel {
    private struct AssetManifest: Decodable {
        let assetID: String
        let parts: [Part]
        let runtime: CommitModelRuntime?
        let releaseTag: String?
        struct Part: Decodable { let size: Int64 }
    }

    private static let disabledPreference = "UnifyIME.CommitModelDisabled"
    private static let installationLock = NSLock()
    private static var installed = make()
    static var shared: CommitModel? { installationLock.withLock { installed } }
    static let isReplay = CommandLine.arguments.dropFirst().first == "zh-ime-action-batch-replay"

    static func refreshInstallation() {
        installationLock.withLock {
            if installed == nil { installed = make() }
        }
    }

    private static var modelDirectory: URL? { Bundle.main.resourceURL?.appendingPathComponent("CommitModel") }
    private static var bundledPython: URL {
        Bundle.main.bundleURL.appendingPathComponent("Contents/Resources/CommitModel/runtime/bin/python3.12")
    }
    private static var dataDir: URL { fastChIMEDataDir.appendingPathComponent("CommitModel", isDirectory: true) }

    private static func runtimePython(for manifest: AssetManifest, at root: URL) -> URL? {
        if FileManager.default.isExecutableFile(atPath: bundledPython.path) { return bundledPython }
        return manifest.runtime?.python(in: root)
    }
    private static var manifest: AssetManifest? {
        guard let location = modelDirectory?.appendingPathComponent("asset-manifest.json"),
              let data = try? Data(contentsOf: location),
              let manifest = try? JSONDecoder().decode(AssetManifest.self, from: data),
              manifest.assetID.count == 64, manifest.assetID.allSatisfy({ $0.isASCII && $0.isHexDigit }) else {
            return nil
        }
        return manifest
    }

    static var downloadSize: Int64? {
        guard let manifest else { return nil }
        let modelSize = committedAssets(for: manifest, at: dataDir) == nil
            ? manifest.parts.reduce(0) { $0 + $1.size } : 0
        if runtimePython(for: manifest, at: dataDir) != nil { return modelSize }
        guard let runtime = manifest.runtime, runtime.isValid else { return nil }
        return modelSize + runtime.size
    }

    static var hasAssets: Bool {
        guard let manifest else { return false }
        return committedAssets(for: manifest, at: dataDir) != nil && runtimePython(for: manifest, at: dataDir) != nil
    }

    static var isEnabled: Bool { !imeDefaults.bool(forKey: disabledPreference) }

    static func setEnabled(_ enabled: Bool) {
        imeDefaults.set(!enabled, forKey: disabledPreference)
        installationLock.withLock { installed = make() }
        if enabled { shared?.warmUp() }
    }

    private static func committedAssets(for manifest: AssetManifest, at root: URL) -> URL? {
        let assets = root.appendingPathComponent(manifest.assetID, isDirectory: true)
        let marker = assets.appendingPathComponent(".verified")
        return (try? String(contentsOf: marker, encoding: .utf8)) == manifest.assetID ? assets : nil
    }

    private static func make() -> CommitModel? {
        #if arch(arm64)
        let env = ProcessInfo.processInfo.environment
        let fm = FileManager.default
        guard env["UNIFYIME_DISABLE_COMMIT_MODEL"] != "1", isReplay || isEnabled,
              let resources = Bundle.main.resourceURL, let model = modelDirectory else { return nil }
        let worker = model.appendingPathComponent("worker/worker.py")
        guard fm.fileExists(atPath: worker.path), let manifest else { return nil }
        let modelRoot = isReplay
            ? env["UNIFYIME_COMMIT_MODEL_DATA_DIR"].map { URL(fileURLWithPath: $0, isDirectory: true) }
            : nil
        let root = modelRoot ?? dataDir
        guard let assets = committedAssets(for: manifest, at: root),
              let python = runtimePython(for: manifest, at: root) else { return nil }
        return CommitModel(python: python, worker: worker, resources: resources, assets: assets)
        #else
        return nil
        #endif
    }

    static func installAssets(from directory: String?) -> Int32 {
        do {
            try installAssets(from: directory, job: CommitModelInstallJob { _ in }, interactive: false)
            return 0
        } catch {
            fputs("本機模型安裝失敗：\(error.localizedDescription)\n", stderr)
            return 2
        }
    }

    static func installAssets(from directory: String?, job: CommitModelInstallJob,
                              interactive: Bool = true) throws {
        guard let model = modelDirectory, let manifest,
              let build = Bundle.main.object(forInfoDictionaryKey: "UnifyIMEBuildVersion") as? String,
              let version = ReleaseUpdater.Version(build) else {
            throw ReleaseUpdater.failure("此安裝版未附 arm64 模型環境。")
        }
        let tag: String
        if let sourceTag = manifest.releaseTag {
            guard sourceTag.range(of: #"^v1\.[0-9]{2}\.[0-9]{4}-build-[0-9]{4}$"#,
                                  options: .regularExpression) != nil else {
                throw ReleaseUpdater.failure("模型清單的下載版本無效。")
            }
            tag = sourceTag
        } else {
            tag = "v" + version.display.replacingOccurrences(of: " build ", with: "-build-")
        }
        let releaseURL = URL(string: "https://github.com/VaderChen/UnifyIME/releases/download/\(tag)/")!
        let source = directory.map { ["--from-directory", $0] }
            ?? ["--release-url", releaseURL.absoluteString]
        let process = Process()
        process.arguments = [
            "-I", "-B", "-u", model.appendingPathComponent("worker/install_assets.py").path,
            "--manifest", model.appendingPathComponent("asset-manifest.json").path,
            "--destination", dataDir.path
        ] + source + (interactive ? ["--progress"] : [])
        if let python = runtimePython(for: manifest, at: dataDir) {
            process.executableURL = python
        } else if let runtime = manifest.runtime {
            process.executableURL = try runtime.install(in: dataDir, from: directory.map {
                URL(fileURLWithPath: $0, isDirectory: true)
            }, releaseURL: releaseURL, job: job)
        } else {
            throw ReleaseUpdater.failure("安裝清單缺少模型執行環境。")
        }
        job.report(.status(directory == nil ? "正在連線下載模型權重…" : "正在讀取本機模型權重…"))
        let pipe = interactive ? Pipe() : nil
        if let pipe {
            process.standardOutput = pipe
            process.standardError = pipe
        }
        var detail: String?
        let status = try job.run(process) {
            if let pipe { detail = job.readProgress(from: pipe.fileHandleForReading) }
        }
        guard status == 0 else {
            throw ReleaseUpdater.failure(detail ?? "本機模型安裝失敗（狀態碼 \(status)）。")
        }
    }

    final class Ticket {
        let request: CommitModelRequest
        private let done = DispatchGroup()
        private let lock = NSLock()
        private var result: String?
        private var cancelled = false

        init(_ request: CommitModelRequest) {
            self.request = request
            done.enter()
        }

        func cancel() { lock.withLock { cancelled = true } }
        var isCancelled: Bool { lock.withLock { cancelled } }

        func finish(_ text: String?) {
            lock.withLock { result = cancelled ? nil : text }
            done.leave()
        }

        func notifyWhenReady(_ work: DispatchWorkItem) {
            done.notify(queue: .main, work: work)
        }

        func answer(until limit: DispatchTime) -> String? {
            guard done.wait(timeout: limit) == .success else { return nil }
            return lock.withLock { cancelled ? nil : result }
        }
    }

    private let python: URL
    private let workerScript: URL
    private let resources: URL
    private let assets: URL
    private let queue = DispatchQueue(label: "com.vader.unifyime.commit-model", qos: .userInitiated)
    private let readinessLock = NSLock()
    private var isReady = false
    // 以下狀態由模型佇列獨占。
    private var worker: Worker?
    private var retryAfter = DispatchTime.now()

    private init(python: URL, worker: URL, resources: URL, assets: URL) {
        self.python = python
        self.workerScript = worker
        self.resources = resources
        self.assets = assets
    }

    func warmUp() {
        queue.async { _ = self.runningWorker() }
    }

    func submit(_ request: CommitModelRequest) -> Ticket {
        let ticket = Ticket(request)
        queue.async {
            guard !ticket.isCancelled, let worker = self.runningWorker(), !ticket.isCancelled else {
                ticket.finish(nil)
                return
            }
            do {
                let reply = try worker.predict(request)
                ticket.finish(reply)
            } catch {
                self.discardWorker()
                ticket.finish(nil)
            }
        }
        return ticket
    }

    func interactiveAnswer(_ query: CommitModelRequest, prepared: Ticket?, mayWait: Bool) -> String {
        let request = prepared?.request == query ? prepared : nil
        guard mayWait else { return request?.answer(until: .now()) ?? query.baseline }
        guard readinessLock.withLock({ isReady }) else {
            warmUp()
            return query.baseline
        }
        let ticket = request ?? submit(query)
        let answer = ticket.answer(until: .now() + .milliseconds(160))
        ticket.cancel()
        return answer ?? query.baseline
    }

    func replayAnswer(_ request: CommitModelRequest) -> String {
        let ticket = submit(request)
        let text = ticket.answer(until: .now() + .seconds(90))
        ticket.cancel()
        return text ?? request.baseline
    }

    static func finishReplay() {
        guard isReplay, let model = shared else { return }
        model.queue.sync {
            model.worker?.closeInput()
            model.worker?.waitForExit()
            model.discardWorker()
        }
    }

    private func runningWorker() -> Worker? {
        if let worker, worker.isRunning { return worker }
        guard DispatchTime.now() >= retryAfter else { return nil }
        do {
            let started = try Worker(python: python, script: workerScript, assets: assets, resources: resources)
            worker = started
            readinessLock.withLock { isReady = true }
            return started
        } catch {
            discardWorker()
            return nil
        }
    }

    private func discardWorker() {
        worker = nil
        retryAfter = .now() + .seconds(10)
        readinessLock.withLock { isReady = false }
    }

    private final class Worker {
        private struct Reply: Decodable { let text: String? }

        private let process = Process()
        private let request: FileHandle
        private let reply: FileHandle
        private var buffer = Data()

        var isRunning: Bool { process.isRunning }

        init(python: URL, script: URL, assets: URL, resources: URL) throws {
            let input = Pipe()
            let output = Pipe()
            request = input.fileHandleForWriting
            reply = output.fileHandleForReading
            _ = fcntl(request.fileDescriptor, F_SETNOSIGPIPE, 1)
            process.executableURL = python
            process.arguments = [
                "-I", "-B", "-u", "-c",
                "import runpy, sys; path = sys.argv.pop(1); sys.path.insert(0, path.rsplit('/', 1)[0]); runpy.run_path(path, run_name='__main__')",
                script.path, "--assets", assets.path, "--resources", resources.path
            ] + (CommitModel.isReplay ? ["--profile"] : [])
            process.environment = [
                "PATH": "/usr/bin:/bin", "LANG": "en_US.UTF-8", "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
                "TOKENIZERS_PARALLELISM": "false",
                // 詞表排序與讀音模型載入會短暫配置大型區塊。僅在獨立模型程序
                // 停用這些區塊的延遲回收，避免它們與後續語言模型同時佔用記憶體。
                "MallocLargeCache": "0"
            ]
            process.standardInput = input
            process.standardOutput = output
            process.standardError = CommitModel.isReplay ? FileHandle.standardError : FileHandle.nullDevice
            try process.run()
            guard let line = readLine(milliseconds: 60_000),
                  (try? JSONDecoder().decode([String: Bool].self, from: line))?["ready"] == true else {
                if process.isRunning { process.terminate() }
                throw CocoaError(.fileReadCorruptFile)
            }
        }

        deinit {
            closeInput()
            if process.isRunning { process.terminate() }
        }

        func closeInput() { try? request.close() }
        func waitForExit() { process.waitUntilExit() }

        func predict(_ query: CommitModelRequest) throws -> String? {
            var data = try JSONEncoder().encode(query)
            data.append(10)
            try request.write(contentsOf: data)
            guard let line = readLine(milliseconds: 2200) else { throw CocoaError(.fileReadUnknown) }
            let output = try JSONDecoder().decode(Reply.self, from: line).text
            return output.flatMap(query.accepted)
        }

        private func readLine(milliseconds: Int) -> Data? {
            let deadline = DispatchTime.now().uptimeNanoseconds + UInt64(milliseconds) * 1_000_000
            while buffer.count < 4096 {
                if let end = buffer.firstIndex(of: 10) {
                    let line = Data(buffer[..<end])
                    buffer.removeSubrange(...end)
                    return line
                }
                let now = DispatchTime.now().uptimeNanoseconds
                guard deadline > now else { return nil }
                var descriptor = pollfd(fd: reply.fileDescriptor, events: Int16(POLLIN), revents: 0)
                let timeout = Int32((deadline - now + 999_999) / 1_000_000)
                let ready = Darwin.poll(&descriptor, 1, timeout)
                if ready < 0 && errno == EINTR { continue }
                guard ready > 0 else { return nil }
                var bytes = [UInt8](repeating: 0, count: 4096 - buffer.count)
                let count = bytes.withUnsafeMutableBytes {
                    Darwin.read(reply.fileDescriptor, $0.baseAddress, $0.count)
                }
                guard count > 0 else { return nil }
                buffer.append(contentsOf: bytes.prefix(count))
            }
            return nil
        }
    }
}
