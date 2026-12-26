import Foundation

/// 只重排同一個未完成音節，不增刪注音、不猜聲調，也不跨越合法音節邊界。
enum BopomofoOrderCorrection {
    /// 注音符號的音類：聲母 0、介音 1、韻母 2、聲調 3。
    static func group(of symbol: Unicode.Scalar) -> Int? {
        switch symbol {
        case "ㄅ"..."ㄙ": return 0
        case "ㄧ"..."ㄩ": return 1
        case "ㄚ"..."ㄦ": return 2
        default: return isTone(symbol) ? 3 : nil
        }
    }
    static func isTone(_ symbol: Unicode.Scalar) -> Bool {
        symbol == "ˊ" || symbol == "ˇ" || symbol == "ˋ" || symbol == "˙"
    }
    /// 詞庫中有字的去調音節。
    static let knownBases: Set<String> = {
        let lexicon = SessionCtl.traditionalChineseProvider.lexicon
        var result = Set<String>()
        // 原注音候選不能證明這是可轉成中文字的音節。
        lexicon.forEachSingleCharacter { reading, _ in
            if let ordered = orderedSymbols(reading), ordered == reading {
                result.insert(base(reading))
            }
        }
        return result
    }()
    private static let orderedPrefixes: Set<String> = Set(knownBases.flatMap { reading in
        (1...reading.count).map { String(reading.prefix($0)) }
    })

    /// 前音節已可成字時，下一個符號先依詞庫確認能否延續同一音節。
    static func hasSyllableBoundary(before incoming: String, after current: String) -> Bool {
        knownBases.contains(current) && orderedPrefixes.contains(incoming)
            && !orderedPrefixes.contains(current + incoming)
    }
    // 合法音節的非空符號子集；聲調提前時可逐鍵補齊缺少的音類。
    // 每種音類最多一個符號，因此集合大小有界，不依輸入長度搜尋。
    private static let completableBases: Set<String> = {
        var result = Set<String>()
        for reading in knownBases {
            let symbols = Array(reading)
            for mask in 1..<(1 << symbols.count) {
                result.insert(String(symbols.indices.filter { mask & (1 << $0) != 0 }.map { symbols[$0] }))
            }
        }
        return result
    }()
    private static func base(_ reading: String) -> String {
        guard reading.unicodeScalars.contains(where: isTone) else { return reading }
        return String(String.UnicodeScalarView(reading.unicodeScalars.filter { !isTone($0) }))
    }
    private static func orderedSymbols(_ reading: String) -> String? {
        var slots: (Unicode.Scalar?, Unicode.Scalar?, Unicode.Scalar?, Unicode.Scalar?)
        var last = -1
        var ordered = true
        for symbol in reading.unicodeScalars {
            guard let index = group(of: symbol) else { return nil }
            switch index {
            case 0: guard slots.0 == nil else { return nil }; slots.0 = symbol
            case 1: guard slots.1 == nil else { return nil }; slots.1 = symbol
            case 2: guard slots.2 == nil else { return nil }; slots.2 = symbol
            default: guard slots.3 == nil else { return nil }; slots.3 = symbol
            }
            if index < last { ordered = false }
            last = index
        }
        guard slots.0 != nil || slots.1 != nil || slots.2 != nil else { return nil }
        if ordered { return reading }
        var result = String.UnicodeScalarView()
        for symbol in [slots.0, slots.1, slots.2, slots.3] { if let symbol { result.append(symbol) } }
        return String(result)
    }
    static func normalize(_ reading: String) -> String? {
        guard let ordered = orderedSymbols(reading), knownBases.contains(base(ordered)) else { return nil }
        return ordered
    }
    static func appending(_ symbol: String, to current: String) -> String? {
        // 依序輸入是最常見的情形，先排除，不必查詞庫。
        let typed = current + symbol
        guard !current.isEmpty, let ordered = orderedSymbols(typed), ordered != typed,
              !knownBases.contains(base(current)) else { return nil }
        if knownBases.contains(base(ordered)) { return ordered }
        // 已有聲調但尚不合法，只在仍能補成同一合法音節時保持待完成。
        guard current.unicodeScalars.contains(where: isTone),
              completableBases.contains(base(ordered)) else { return nil }
        return ordered
    }
}
