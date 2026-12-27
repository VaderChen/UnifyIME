import Foundation

/// 前文中的英文詞和詞組。同一篇文章常重複提到同一個名稱，包括詞庫沒有的縮寫。
struct PrecedingEnglish: Hashable {
    static let none = PrecedingEnglish(text: "")
    /// 和切分中英文時檢查的最長按鍵數相同。
    static let maximumLetters = 16

    /// 去掉空格的小寫字母，以及依前文寫法分開的各詞長度。
    private let phrases: [String: [Int]]
    /// 一次組字會反覆用來查詢快取，先算好雜湊值。
    private let digest: Int

    /// text 是游標前的文字。已達讀取上限時，開頭的詞可能不完整，不採用。
    init(text: String) {
        var phrases: [String: [Int]] = [:]
        let bytes = Array(text.utf8)
        func isLetter(_ byte: UInt8) -> Bool { (97...122).contains(byte | 0x20) }
        var index = 0
        if text.count >= CommitModelRequest.leftContextLength { while index < bytes.count, isLetter(bytes[index]) { index += 1 } }
        /// 以單一空格相連的詞，記錄到目前的詞為止。
        var run: [ArraySlice<UInt8>] = []
        while index < bytes.count {
            guard isLetter(bytes[index]) else {
                if bytes[index] != 32 || index + 1 == bytes.count || !isLetter(bytes[index + 1])
                    || index == 0 || !isLetter(bytes[index - 1]) { run = [] }
                index += 1
                continue
            }
            let start = index
            while index < bytes.count, isLetter(bytes[index]) { index += 1 }
            run.append(bytes[start..<index])
            var letters: [UInt8] = []
            var lengths: [Int] = []
            for word in run.reversed() {
                letters = word.map { $0 | 0x20 } + letters
                lengths.insert(word.count, at: 0)
                guard letters.count <= Self.maximumLetters else { break }
                // 同一串字母有不同寫法時，採用最近的一種。單獨的字母和縮寫的各個字母不是詞。
                if lengths.contains(where: { $0 > 1 }) { phrases[String(decoding: letters, as: UTF8.self)] = lengths }
            }
        }
        self.phrases = phrases
        digest = phrases.hashValue
    }

    /// 前文出現過這串字母時，傳回各詞的長度。只有一個詞時就是整串的長度。
    func wordLengths(of letters: String) -> [Int]? { phrases[letters] }

    func hash(into hasher: inout Hasher) { hasher.combine(digest) }
}
