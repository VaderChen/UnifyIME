import Darwin
import Foundation

struct CommitModelRequest: Encodable, Equatable {
    /// 送給本機模型的前文字數。同一份文件寫過的人名和術語，之後可沿用相同的寫法。
    static let leftContextLength = 500

    let left: String
    let readings: [String]
    /// 每個讀音一格。中文和標點各佔一字，英文詞整段佔一格。
    let units: [String]
    private let clauses: [Range<Int>]
    /// 同一串按鍵分數接近的其他切法，由模型依整句內容挑選。
    private(set) var alternatives: [Alternative] = []

    struct Alternative: Encodable, Equatable {
        let request: CommitModelRequest
        /// 與原切法的分數差。
        let score: Double

        private enum CodingKeys: String, CodingKey { case readings, units = "baseline", clauses, score }

        func encode(to encoder: Encoder) throws {
            var container = encoder.container(keyedBy: CodingKeys.self)
            try container.encode(request.readings, forKey: .readings)
            try container.encode(request.units, forKey: .units)
            try container.encode(request.clauses, forKey: .clauses)
            try container.encode(score, forKey: .score)
        }
    }

    var baseline: String { units.joined() }

    private enum CodingKeys: String, CodingKey { case left, readings, units = "baseline", clauses, alternatives }

    private struct SplitKey: Hashable {
        let readings: [String]
        let inputs: [String]
        let fixed: [CompositionSegmentKey: String]
        let confirmed: Set<CompositionSegmentKey>
        let precedingEnglish: PrecedingEnglish
    }
    /// 同一組字會在預測、預覽和送出時各建立一次請求，沿用已算好的切法。
    private static let splitCache = BoundedLRUCache<SplitKey, [(baseline: String, state: UnifiedCompositionState, score: Double)]>(capacity: 4)

    static func permitsLocks(_ locked: Set<CompositionSegmentKey>) -> Bool {
        locked.allSatisfy { $0.length == 1 && isFixed($0.reading) }
    }

    /// 標點、英文詞和語言間的空格沒有注音，模型只能把它們當作前文。
    private static func isFixed(_ reading: String) -> Bool {
        !SymbolCandidates.values(for: reading).isEmpty
            || !reading.isEmpty && reading.utf8.allSatisfy { (32...126).contains($0) }
    }

    init?(baseline: String, state: UnifiedCompositionState, left: String) {
        self.init(baseline: baseline, split: state, left: left)
        let key = SplitKey(readings: readings, inputs: state.sourceInputs, fixed: state.segmentOverrides,
                           confirmed: state.explicitLockedKeys, precedingEnglish: state.precedingEnglish)
        let splits = Self.splitCache.value(for: key) ?? {
            let splits = MixedCompositionResolver.alternatives(to: state).map {
                (UnifiedCompositionEngine.predict($0.state).presentation.markedText, $0.state, $0.score)
            }
            Self.splitCache.store(splits, for: key)
            return splits
        }()
        alternatives = splits.compactMap { split in
            Self(baseline: split.baseline, split: split.state, left: left).map { Alternative(request: $0, score: split.score) }
        }
    }

    private init?(baseline: String, split state: UnifiedCompositionState, left: String) {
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
        self.left = String(left.suffix(Self.leftContextLength))
        self.readings = readings
        self.units = units
        self.clauses = clauses
    }

    /// 把同一組讀音的文字拆成每格一段。
    func split(_ text: String) -> [String] {
        var rest = text[...]
        return units.map { unit in
            defer { rest = rest.dropFirst(unit.count) }
            return String(rest.prefix(unit.count))
        }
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

    /// 這次的預測來不及時，把先前較短組字的答案接上目前的原組字。只沿用左文和讀音都沒有改變的
    /// 開頭部分，也不拆開原組字中跨越交界的詞。
    func continuing(_ earlier: CommitModelRequest, answer: String,
                    isWord: (_ surface: String, _ readings: ArraySlice<String>) -> Bool) -> String? {
        guard earlier.left == left else { return nil }
        var rest = answer[...]
        var result: [String] = []
        for index in 0..<min(units.count, earlier.units.count) {
            guard readings[index] == earlier.readings[index],
                  !Self.isFixed(readings[index]) || units[index] == earlier.units[index] else { break }
            result.append(String(rest.prefix(earlier.units[index].count)))
            rest = rest.dropFirst(earlier.units[index].count)
        }
        let cut = result.count
        if cut < units.count,
           let start = (max(0, cut - 3)..<cut).first(where: { start in
               (cut + 1...min(units.count, start + 4)).contains { end in
                   isWord(units[start..<end].joined(), readings[start..<end])
               }
           }) {
            result.removeSubrange(start...)
        }
        guard !result.isEmpty else { return nil }
        return accepted((result + units[result.count...]).joined())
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

    /// 選字結果。request 是採用的切法。
    struct Answer {
        let request: CommitModelRequest
        let text: String
    }

    final class Ticket {
        let request: CommitModelRequest
        private let done = DispatchGroup()
        private let lock = NSLock()
        private var result: Answer?
        private var early: Answer?
        private var cancelled = false
        private var stop: (() -> Void)?

        init(_ request: CommitModelRequest) {
            self.request = request
            done.enter()
        }

        func cancel() {
            lock.withLock {
                cancelled = true
                stop?()
                stop = nil
            }
        }

        /// 執行可中途取消的工作，已取消時傳回 nil。start 和 stop 在同一個鎖內執行，stop 不會影響之後的工作。
        func run<T>(start: () throws -> Void, stop: @escaping () -> Void, wait: () throws -> T) throws -> T? {
            guard try lock.withLock({
                guard !cancelled else { return false }
                try start()
                self.stop = stop
                return true
            }) else { return nil }
            defer { lock.withLock { self.stop = nil } }
            return try wait()
        }

        var isCancelled: Bool { lock.withLock { cancelled } }

        /// 最終結果來不及時使用的初步結果。
        var draft: Answer? { lock.withLock { cancelled ? nil : early } }

        func offer(_ answer: Answer?) { lock.withLock { early = answer } }

        func finish(_ answer: Answer?) {
            lock.withLock { result = cancelled ? nil : answer }
            done.leave()
        }

        func notifyWhenReady(_ work: DispatchWorkItem) {
            done.notify(queue: .main, work: work)
        }

        func answer(until limit: DispatchTime) -> Answer? {
            guard done.wait(timeout: limit) == .success else { return nil }
            return lock.withLock { cancelled ? nil : result }
        }
    }

    private let python: URL
    private let workerScript: URL
    private let resources: URL
    private let assets: URL
    // 按 Enter 時主執行緒會等這個佇列轉交結果，兩者的優先權要相同。
    private let queue = DispatchQueue(label: "com.vader.unifyime.commit-model", qos: .userInteractive)
    private let readinessLock = NSLock()
    private var isReady = false
    private let latestLock = NSLock()
    private var latest: Answer?
    /// 上次請求之後送出的文字，隨下一個請求交給工作程序，用來判斷使用者是否省略聲調。
    private var committed: [Committed] = []

    private struct Committed: Encodable {
        let readings: [String]
        let units: [String]
    }

    private struct Message: Encodable {
        let request: CommitModelRequest
        let committed: [Committed]
        private enum CodingKeys: String, CodingKey { case committed }

        func encode(to encoder: Encoder) throws {
            try request.encode(to: encoder)
            guard !committed.isEmpty else { return }
            var container = encoder.container(keyedBy: CodingKeys.self)
            try container.encode(committed, forKey: .committed)
        }
    }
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
                let reply = try worker.predict(ticket, message: self.message(for: ticket.request), onDraft: self.record)
                self.record(reply)
                ticket.finish(reply)
            } catch {
                self.discardWorker()
                ticket.finish(nil)
            }
        }
        return ticket
    }

    func interactiveAnswer(_ query: CommitModelRequest, prepared: Ticket?, mayWait: Bool) -> Answer {
        let request = prepared?.request == query ? prepared : nil
        guard mayWait else { return request?.answer(until: .now()) ?? fallback(query, request) }
        guard readinessLock.withLock({ isReady }) else {
            warmUp()
            return Answer(request: query, text: query.baseline)
        }
        let ticket = request ?? submit(query)
        let answer = ticket.answer(until: .now() + .milliseconds(160)) ?? fallback(query, ticket)
        ticket.cancel()
        return answer
    }

    /// 記下實際送出的文字。
    func noteCommitted(_ answer: Answer) {
        latestLock.withLock {
            committed.append(Committed(readings: answer.request.readings, units: answer.request.split(answer.text)))
            committed.removeFirst(max(0, committed.count - 8))
        }
    }

    private func message(for request: CommitModelRequest) -> Message {
        latestLock.withLock {
            defer { committed.removeAll() }
            return Message(request: request, committed: committed)
        }
    }

    private func record(_ answer: Answer?) {
        guard let answer else { return }
        latestLock.withLock { latest = answer }
    }

    /// 最終結果來不及時，依序採用初步結果、先前較短組字的答案和原組字。
    private func fallback(_ query: CommitModelRequest, _ ticket: Ticket?) -> Answer {
        if let draft = ticket?.draft { return draft }
        guard let earlier = latestLock.withLock({ latest }) else { return Answer(request: query, text: query.baseline) }
        let lexicon = SessionCtl.traditionalChineseProvider.lexicon
        let text = query.continuing(earlier.request, answer: earlier.text) { surface, readings in
            lexicon.compositionCandidates(reading: readings.joined(), syllableCount: readings.count).contains(surface)
        }
        return Answer(request: query, text: text ?? query.baseline)
    }

    func replayAnswer(_ request: CommitModelRequest) -> Answer {
        let ticket = submit(request)
        let answer = ticket.answer(until: .now() + .seconds(90))
        ticket.cancel()
        return answer ?? Answer(request: request, text: request.baseline)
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
        /// choice 是採用的切法，0 或沒有時為原切法。progress 是計算途中較好的答案，之後還有其他回覆。
        private struct Reply: Decodable { let text: String?; let draft: String?; let progress: String?; let choice: Int? }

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

        /// 先取得初步結果，有其他切法時會再收到一次。使用者已改變輸入時，不再要求較慢的
        /// 最終結果，已經在計算的也會中途放棄。
        func predict(_ ticket: Ticket, message: Message, onDraft: (Answer?) -> Void) throws -> Answer? {
            let query = ticket.request
            var data = try JSONEncoder().encode(message)
            data.append(10)
            try request.write(contentsOf: data)
            func offer(_ text: String, choice: Int?) {
                let draft = accepted(text, choice: choice, query: query)
                ticket.offer(draft)
                onDraft(draft)
            }
            var reply = try receive()
            while let text = reply.draft {
                let choice = reply.choice
                offer(text, choice: choice)
                guard let next = try ticket.run(
                    start: { try request.write(contentsOf: Data("rank\n".utf8)) },
                    stop: { [request] in try? request.write(contentsOf: Data("stop\n".utf8)) },
                    wait: {
                        while true {
                            let reply = try receive()
                            guard let text = reply.progress else { return reply }
                            offer(text, choice: choice)
                        }
                    }) else { return nil }
                reply = next
            }
            return reply.text.flatMap { accepted($0, choice: reply.choice, query: query) }
        }

        private func accepted(_ text: String, choice: Int?, query: CommitModelRequest) -> Answer? {
            let choice = choice ?? 0
            guard (0...query.alternatives.count).contains(choice) else { return nil }
            let request = choice == 0 ? query : query.alternatives[choice - 1].request
            return request.accepted(text).map { Answer(request: request, text: $0) }
        }

        private func receive() throws -> Reply {
            // 使用者不會等這麼久。這個期限只用來找出卡住的程序。電腦忙碌時若太早關閉，重新載入期間反而沒有 AI 可用。
            guard let line = readLine(milliseconds: 10_000) else { throw CocoaError(.fileReadUnknown) }
            return try JSONDecoder().decode(Reply.self, from: line)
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
