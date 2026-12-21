import Foundation

/// 只比較同一個已解碼音節的合法候選。個人確認、讀音和詞段邊界由呼叫端處理。
enum ChineseUsageContext {
    // 只讀取已篩選的繁中相鄰字統計，不需啟動 AI 或載入完整模型。
    private struct PairIndex {
        var scores: [UInt32: UInt8] = [:]
        var polyphonic: Set<UInt32> = []
    }

    private static let pairs: PairIndex = {
        guard let url = LexiconStore.resourceURL(named: "usage_pairs", ext: "bin"),
              let data = try? Data(contentsOf: url), data.count >= 12,
              data.starts(with: "UTWPAIR2".utf8) else { return PairIndex() }
        return data.withUnsafeBytes { (bytes: UnsafeRawBufferPointer) in
            let count = UInt32(littleEndian: bytes.loadUnaligned(fromByteOffset: 8, as: UInt32.self))
            let start = 12 + 2 * Int(count)
            guard start <= bytes.count, (bytes.count - start).isMultiple(of: 5) else { return PairIndex() }
            var result = PairIndex()
            result.polyphonic.reserveCapacity(Int(count))
            for offset in stride(from: 12, to: start, by: 2) {
                let key = bytes.loadUnaligned(fromByteOffset: offset, as: UInt16.self)
                result.polyphonic.insert(UInt32(UInt16(littleEndian: key)))
            }
            result.scores.reserveCapacity((bytes.count - start) / 5)
            for offset in stride(from: start, to: bytes.count, by: 5) {
                let key = bytes.loadUnaligned(fromByteOffset: offset, as: UInt32.self)
                result.scores[UInt32(littleEndian: key)] = bytes[offset + 4]
            }
            return result
        }
    }()

    struct Neighbors {
        private let left: UInt32
        private let right: UInt32
        private let referenceScore: Int

        init?(_ context: CandidateSelectionContext) {
            guard let reference = context.referenceSurface, reference.count == 1,
                  let scalar = reference.unicodeScalars.first?.value, scalar <= 0xffff else { return nil }
            let previous = context.precedingValues.last?.unicodeScalars.last?.value ?? 0
            let next = context.followingValue?.unicodeScalars.first?.value ?? 0
            left = previous <= 0xffff ? previous << 16 : 0
            right = next <= 0xffff ? next : 0
            guard left != 0 || right != 0 else { return nil }
            referenceScore = Self.score(left, scalar, right)
        }

        private static func score(_ left: UInt32, _ middle: UInt32, _ right: UInt32) -> Int {
            let before = left == 0 ? 0 : Int(pairs.scores[left | middle] ?? 0)
            let after = right == 0 ? 0 : Int(pairs.scores[middle << 16 | right] ?? 0)
            return before + after
        }

        func bonus(for word: String) -> Double {
            guard let value = word.unicodeScalars.first?.value, value <= 0xffff,
                  !pairs.polyphonic.contains(value) else { return 0 }
            return Double(min(140, max(0, Self.score(left, value, right) - referenceScore)))
        }
    }

    private struct Profile {
        let count: Int
        let independent: Double
        let right: [Substring: Int]
    }

    private struct SyntaxContext: Hashable {
        let word: String
        let left: Substring
        let right: Substring
    }

    private struct Index {
        var observations: [SyntaxContext: Int] = [:]
        var tags: [String: Substring] = [:]
        var profiles: [String: Profile] = [:]
        var compounds: [String: Int] = [:]
        var menuFrequencyScores: [String: Double] = [:]
        var localRoles: [SyntaxContext: Int] = [:]
    }

    private static let index: Index = {
        var result = Index()
        guard let url = LexiconStore.resourceURL(named: "context_usage", ext: "tsv"),
              let text = try? String(contentsOf: url, encoding: .utf8) else { return result }
        func distribution(_ field: Substring) -> [Substring: Int] {
            var values: [Substring: Int] = [:]
            for entry in field.split(separator: ",") {
                let pair = entry.split(separator: ":")
                if pair.count == 2, let value = Int(pair[1]) { values[pair[0]] = value }
            }
            return values
        }
        for line in text.split(whereSeparator: \.isNewline) {
            let fields = line.split(separator: "\t", omittingEmptySubsequences: false)
            guard fields.count >= 2 else { continue }
            let word = String(fields[0])
            if word.hasPrefix("@"), fields.count == 4, let count = Int(fields[3]) {
                result.observations[SyntaxContext(word: String(word.dropFirst()), left: fields[1], right: fields[2])] = count
            } else if word.hasPrefix("$"), let count = Int(fields[1]) {
                if count > 0 {
                    result.menuFrequencyScores[String(word.dropFirst())] = min(125, 24 * log1p(Double(count) / 20))
                }
            } else if word.hasPrefix("&"), fields.count == 4, let count = Int(fields[3]) {
                result.localRoles[SyntaxContext(word: String(word.dropFirst()), left: fields[1], right: fields[2])] = count
            } else if word.hasPrefix("+"), let score = Int(fields[1]) {
                result.compounds[String(word.dropFirst())] = score
            } else {
                if !fields[1].isEmpty { result.tags[word] = fields[1] }
                if fields.count == 5, let independent = Double(fields[2]), let count = Int(fields[3]) {
                    result.profiles[word] = Profile(count: count, independent: independent,
                        right: distribution(fields[4]))
                }
            }
        }
        return result
    }()

    static func association(for word: String) -> Double? {
        index.compounds[word].map(Double.init)
    }

    private static let functionTags: Set<Substring> = ["ADV", "ADP", "SCONJ", "CCONJ", "AUX", "DET", "PRON"]
    private static let conjunctions: Set<Substring> = ["SCONJ", "CCONJ"]

    private static func neighborTag(_ text: String) -> Substring? {
        if let tag = index.tags[text] { return tag }
        // 詞性表未收錄的合成詞，只在各組成字提供一致證據時回退。
        guard let first = text.first, text.count > 1, let tag = index.tags[String(first)],
              text.dropFirst().allSatisfy({ index.tags[String($0)] == tag }) else { return nil }
        return tag
    }

    static func menuFrequencyBonus(for surface: String) -> Double {
        index.menuFrequencyScores[surface] ?? 0
    }

    private static let contentRoles: Set<Substring> = ["NOUN", "VERB", "ADJ"]

    static func contextualRoleBonus(for word: String, relativeTo reference: String,
                                    left: String?, right: String?) -> Double {
        guard let left, let right, let role = index.tags[word], let referenceRole = index.tags[reference],
              role != referenceRole, contentRoles.contains(role), contentRoles.contains(referenceRole) else { return 0 }
        // 助詞與其他功能字仍由本來的雙側語法判斷。
        let rightTag = neighborTag(right)
        let tag: Substring = rightTag ?? "*"
        let count = index.localRoles[SyntaxContext(word: left, left: role, right: tag)] ?? 0
        let baseline = index.localRoles[SyntaxContext(word: left, left: referenceRole, right: tag)] ?? 0
        // 右詞性未知時，需要更充足的左詞觀測才套用回退。
        let ratio = Double(count + 1) / Double(baseline + 1)
        guard count >= (rightTag == nil ? 12 : 8), ratio >= (rightTag == nil ? 2.5 : 3) else { return 0 }
        return min(80, 44 * log(ratio))
    }

    static func isAttestedParticle(_ word: String, after left: String, before right: String) -> Bool {
        guard index.tags[word] == "PART", let leftTag = neighborTag(left), let rightTag = neighborTag(right) else { return false }
        return (index.observations[SyntaxContext(word: word, left: leftTag, right: rightTag)] ?? 0) >= 8
    }

    static func adjustment(for word: String, relativeTo first: String, left: String?, right: String?,
                           unknownCompound: Bool) -> Double {
        guard word != first, let candidate = index.profiles[word], let reference = index.profiles[first],
              candidate.count >= 8, candidate.count >= reference.count / 20 else { return 0 }
        let independent = (candidate.independent - reference.independent) * 5
        if unknownCompound {
            // 字幕常用單字稱呼人名。單憑獨立出現率不足以推斷此處應切換成專名。
            if index.tags[word] == "PROPN" && index.tags[first] != "PROPN" { return 0 }
            // 獨立使用比例容易放大字幕的稀少字或錯字，以另一語料的觀測量校正。
            let support = min(0, log(Double(candidate.count + 1) / Double(reference.count + 1))) * 35
            return max(0, min(100, independent) + support)
        }
        guard let tag = index.tags[word], let firstTag = index.tags[first] else { return 0 }
        // 助詞常有異讀。只在左右文都已辨識、語料中可見同樣詞性組合時調整。
        if (tag == "PART" && functionTags.contains(firstTag)) || (firstTag == "PART" && functionTags.contains(tag)),
           let left, let leftTag = neighborTag(left), let right, let rightTag = neighborTag(right),
           (candidate.right[rightTag] ?? 0) > (reference.right[rightTag] ?? 0) {
            let n = index.observations[SyntaxContext(word: word, left: leftTag, right: rightTag)] ?? 0
            guard n >= 8 else { return 0 }
            let baseline = index.observations[SyntaxContext(word: first, left: leftTag, right: rightTag)] ?? 0
            return min(140, max(0, 32 * log(Double(n + 1) / Double(baseline + 1))))
        }
        if functionTags.contains(tag), functionTags.contains(firstTag),
           let right, let rightTag = index.tags[right] {
            let odds = (candidate.right[rightTag] ?? 0) - (reference.right[rightTag] ?? 0)
            return min(120, max(0, Double(odds) * 7 + independent * 0.25))
        }
        if let left, left.count > 1, index.tags[left] != nil, conjunctions.contains(tag),
           right.flatMap({ index.tags[$0] }) == nil {
            return min(100, max(0, independent))
        }
        return 0
    }
}
