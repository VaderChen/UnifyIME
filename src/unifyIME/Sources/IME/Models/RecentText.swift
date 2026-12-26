import AppKit
import Carbon

/// 有些應用程式不提供游標前的文字，本機 AI 因此沒有前文可參考。這裡記下輸入法自己送出的文字代替，
/// 每個輸入對象各記一份，只留在記憶體。
struct RecentText {
    private(set) var text = ""
    /// 這個輸入對象曾提供文字，之後的空白可以相信。
    private var isProvided = false

    /// 應用程式提供的前文優先。剛按 Return 送出訊息、欄位清空時，仍參考上一則訊息。
    mutating func context(provided: String) -> String {
        guard provided.isEmpty else {
            isProvided = true
            return provided
        }
        return isProvided && !text.hasSuffix("\n") ? "" : text
    }

    mutating func append(_ addition: String) {
        text = String((text + addition).suffix(CommitModelRequest.leftContextLength))
    }

    mutating func clear() { text = "" }

    /// 輸入法沒有處理、直接交給應用程式的按鍵。看不出游標前會變成什麼時，清除紀錄。
    mutating func passThrough(keyCode: UInt16, characters: String, modifiers: NSEvent.ModifierFlags) {
        guard modifiers.isDisjoint(with: [.command, .control, .option]) else { return clear() }
        switch Int(keyCode) {
        case kVK_Return, kVK_ANSI_KeypadEnter: append("\n")
        case kVK_Delete: text = String(text.dropLast())
        default:
            // 方向鍵等功能鍵的字元位於私用區。
            let isText = !characters.isEmpty && characters.unicodeScalars.allSatisfy {
                !CharacterSet.controlCharacters.contains($0) && !(0xF700...0xF8FF).contains($0.value)
            }
            if isText { append(characters) } else { clear() }
        }
    }
}
