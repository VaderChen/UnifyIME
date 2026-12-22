import Foundation

// 大多數注音超過 Swift 短字串的容量。把所有讀音串接成 UTF-8，
// 以列號參照原文；雜湊只用來縮小搜尋範圍，命中仍須檢查完整字串。
private struct ReadingIndex {
    private var text = [UInt8]()
    private var offsets: [Int32] = [0]
    private var hashes = [UInt32]()
    private var slots = [Int32](repeating: -1, count: 16)

    var count: Int { hashes.count }

    func key(at id: Int) -> String {
        String(decoding: text[Int(offsets[id])..<Int(offsets[id + 1])], as: UTF8.self)
    }

    mutating func reserveCapacity(_ count: Int, bytes: Int) {
        text.reserveCapacity(bytes)
        offsets.reserveCapacity(count + 1)
        hashes.reserveCapacity(count)
        var size = slots.count
        while size * 3 / 4 < count { size *= 2 }
        guard size > slots.count else { return }
        slots = Array(repeating: -1, count: size)
        for (id, hash) in hashes.enumerated() {
            var slot = Int(hash) & (size - 1)
            while slots[slot] >= 0 { slot = (slot + 1) & (size - 1) }
            slots[slot] = Int32(id)
        }
    }

    private func locate(_ reading: String, hash: UInt32) -> Int {
        let mask = slots.count - 1
        var slot = Int(hash) & mask
        while slots[slot] >= 0 {
            let id = Int(slots[slot])
            if hashes[id] == hash {
                let bytes = text[Int(offsets[id])..<Int(offsets[id + 1])]
                // 非標準正規化的等價字串沿用 Swift String 的比較語意。
                if reading.utf8.elementsEqual(bytes) || key(at: id) == reading { break }
            }
            slot = (slot + 1) & mask
        }
        return slot
    }

    func id(for reading: String) -> Int? {
        let slot = locate(reading, hash: UInt32(truncatingIfNeeded: reading.hashValue))
        let id = slots[slot]
        return id < 0 ? nil : Int(id)
    }

    mutating func insert(_ reading: String) -> Int {
        if count >= slots.count * 3 / 4 { reserveCapacity(count + 1, bytes: text.count) }
        let hash = UInt32(truncatingIfNeeded: reading.hashValue)
        let slot = locate(reading, hash: hash)
        if slots[slot] >= 0 { return Int(slots[slot]) }
        let id = count
        slots[slot] = Int32(id)
        text.append(contentsOf: reading.utf8)
        offsets.append(Int32(text.count))
        hashes.append(hash)
        return id
    }
}

// 共用不可變詞庫。兩個來源沿用各自的候選順序，只共用讀音索引。
// 每筆記錄用陣列位置連接同讀音的下一個詞，免去數十萬個獨立小陣列。
final class LexiconStorage {
    struct Reading {
        var phrase: Int32 = -1
        var common: Int32 = -1
        var sourceCount: Int32 = 0
        var bestLength: Int32 = 0
        var nextTone: Int32 = -1
        var allowsCompletion = false
    }
    struct Entry {
        let surface: String
        var weight: Double
        var next: Int32 = -1
    }
    private var keys = ReadingIndex()
    private(set) var readings = [Reading]()
    private(set) var entries = [Entry]()
    private(set) var surfaceEntries: [Int32] = []
    private(set) var surfaceCount = 0
    private(set) var phraseCount = 0
    private(set) var commonCount = 0
    private var toneHeads = [Int32]()

    init() {
        load("phrase_map", phrases: true)
        phraseCount = readings.count
        load("common_map", phrases: false)
        // 去調索引只存讀音列號。還原時會逐音節檢查讀音和明確調號。
        var size = 16
        while size < readings.count { size *= 2 }
        toneHeads = Array(repeating: -1, count: size)
        for id in readings.indices where readings[id].allowsCompletion {
            let base = LexiconStore.baseReading(keys.key(at: id))
            let slot = base.hashValue & (size - 1)
            readings[id].nextTone = toneHeads[slot]
            toneHeads[slot] = Int32(id)
        }
    }

    func id(for reading: String) -> Int? { keys.id(for: reading) }
    func key(at id: Int) -> String { keys.key(at: id) }

    // 詞形統計只記最高權重所在的列號，避免再存一份詞形與權重。
    private func surfaceSlot(_ surface: String) -> Int {
        let mask = surfaceEntries.count - 1
        var slot = surface.hashValue & mask
        while surfaceEntries[slot] >= 0 {
            if entries[Int(surfaceEntries[slot])].surface == surface { break }
            slot = (slot + 1) & mask
        }
        return slot
    }

    func weight(for surface: String) -> Double? {
        guard !surfaceEntries.isEmpty else { return nil }
        let entry = surfaceEntries[surfaceSlot(surface)]
        return entry < 0 ? nil : entries[Int(entry)].weight
    }

    func toneVariants(for base: String) -> [String] {
        var index = toneHeads[base.hashValue & (toneHeads.count - 1)]
        var result: [String] = []
        while index >= 0 {
            let reading = key(at: Int(index))
            if LexiconStore.baseReading(reading) == base { result.append(reading) }
            index = readings[Int(index)].nextTone
        }
        return result
    }

    func candidates(start: Int32) -> [String]? {
        guard start >= 0 else { return nil }
        var index = start
        var result: [String] = []
        while index >= 0 {
            let entry = entries[Int(index)]
            result.append(entry.surface)
            index = entry.next
        }
        return result
    }

    func forEachSingleCharacter(_ visit: (String, String) -> Void) {
        for id in readings.indices {
            var index = readings[id].common
            while index >= 0 {
                let entry = entries[Int(index)]
                if entry.surface.count == 1 && LexiconStore.isDisplayableCandidate(entry.surface) {
                    visit(key(at: id), entry.surface)
                }
                index = entry.next
            }
        }
    }

    private func load(_ name: String, phrases: Bool) {
        guard let url = LexiconStore.resourceURL(named: name, ext: "tsv"),
              let text = try? String(contentsOf: url, encoding: .utf8) else { return }
        let bytes = text.utf8
        // 單獨的 CR 也能分行，避免外部詞庫整份被視為一筆。
        let rows = bytes.reduce(1) { ($1 == 10 || $1 == 13) ? $0 + 1 : $0 }
        if phrases {
            keys.reserveCapacity(rows, bytes: bytes.count)
            readings.reserveCapacity(rows)
            var size = 16
            while size * 3 / 4 < rows { size *= 2 }
            surfaceEntries = Array(repeating: -1, count: size)
        }
        entries.reserveCapacity(entries.count + rows)
        // 只在換行和欄位邊界切片，避免同時保留整份檔案的 Substring 陣列。
        var start = bytes.startIndex
        while start < bytes.endIndex {
            let end = bytes[start...].firstIndex { $0 == 10 || $0 == 13 } ?? bytes.endIndex
            let line = bytes[start..<end]
            start = end == bytes.endIndex ? end : bytes.index(after: end)
            guard let tab = line.firstIndex(of: 9), tab != line.startIndex else { continue }
            let reading = String(decoding: line[..<tab], as: UTF8.self)
            let tail = line[line.index(after: tab)...]
            let split = phrases ? tail.firstIndex(of: 9) ?? tail.endIndex : tail.endIndex
            guard split != tail.startIndex else { continue }
            let surface = String(decoding: tail[..<split], as: UTF8.self)
            var weight = 0.0
            if split != tail.endIndex {
                let raw = tail[tail.index(after: split)...].prefix { $0 != 9 }
                if let value = Double(String(decoding: raw, as: UTF8.self)), value.isFinite {
                    weight = max(0, value)
                }
            }
            let id = keys.insert(reading)
            if id == readings.count { readings.append(Reading()) }
            if phrases {
                // 訓練器計算來源列數，同詞異權重也計入。
                readings[id].sourceCount += 1
                readings[id].bestLength = max(readings[id].bestLength, Int32(surface.count))
            } else if readings[id].common < 0 {
                commonCount += 1
            }
            if !readings[id].allowsCompletion, (2...8).contains(surface.count),
               surface.unicodeScalars.allSatisfy(HanCharacter.contains) {
                readings[id].allowsCompletion = true
            }
            let head = phrases ? readings[id].phrase : readings[id].common
            let (updated, entry) = insert(surface: surface, weight: weight, head: head)
            if phrases {
                readings[id].phrase = updated
                let slot = surfaceSlot(surface)
                let previous = surfaceEntries[slot]
                if previous < 0 {
                    surfaceCount += 1
                    surfaceEntries[slot] = entry
                } else if entries[Int(previous)].weight < weight {
                    surfaceEntries[slot] = entry
                }
            } else {
                readings[id].common = updated
            }
        }
    }

    // 依權重遞減排列，平手以首次出現的列號決定。重複詞取最高權重並保留原列號。
    private func insert(surface: String, weight: Double, head: Int32) -> (head: Int32, entry: Int32) {
        var first = head
        var previous: Int32 = -1
        var current = first
        while current >= 0 {
            let entry = entries[Int(current)]
            if entry.surface == surface {
                guard weight > entry.weight else { return (first, current) }
                if previous < 0 { first = entry.next } else { entries[Int(previous)].next = entry.next }
                entries[Int(current)].weight = weight
                break
            }
            previous = current
            current = entry.next
        }
        if current < 0 {
            current = Int32(entries.count)
            entries.append(Entry(surface: surface, weight: weight))
        }
        previous = -1
        var next = first
        while next >= 0 {
            let entry = entries[Int(next)]
            if entry.weight < weight || (entry.weight == weight && next > current) { break }
            previous = next
            next = entry.next
        }
        entries[Int(current)].next = next
        if previous < 0 { return (current, current) }
        entries[Int(previous)].next = current
        return (first, current)
    }
}
