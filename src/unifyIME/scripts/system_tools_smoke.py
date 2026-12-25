#!/usr/bin/env python3
"""確認正式版呼叫的系統工具不需要 Xcode 開發工具。

macOS 的 /usr/bin 內有些工具（例如 lipo、python3）只是轉接程式，沒有安裝開發工具的 Mac 執行時一定失敗。
"""
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
SOURCES = ROOT / "src/unifyIME/Sources"
INSTALLER = ROOT / "scripts/installer/Installer.swift"
TOOL = re.compile(r'"(/(?:usr/)?s?bin/[\w.-]+)"')


def release_lines(text):
    """略過 #if DEBUG 區塊，只傳回正式版會編入的程式。"""
    blocks = []
    for number, line in enumerate(text.splitlines(), 1):
        word = line.strip()
        if word.startswith("#if"):
            blocks.append(word == "#if DEBUG")
        elif word.startswith(("#else", "#elseif")):
            blocks[-1] = False
        elif word.startswith("#endif"):
            blocks.pop()
        elif not any(blocks) and not word.startswith("//"):
            yield number, line


def needs_developer_tools(tool):
    # 轉接程式會連結 libxcselect。複製到其他位置的工具不受影響。
    linked = subprocess.run(["/usr/bin/codesign", "-dv", tool], capture_output=True, text=True).stderr
    return "xcode_select" in linked


class SystemToolsSmoke(unittest.TestCase):
    def test_release_only_uses_builtin_tools(self):
        found = {}
        for path in [*sorted(SOURCES.rglob("*.swift")), INSTALLER]:
            for number, line in release_lines(path.read_text()):
                for tool in TOOL.findall(line):
                    found.setdefault(tool, f"{path.relative_to(ROOT)}:{number}")
        self.assertIn("/usr/bin/codesign", found)
        self.assertTrue(needs_developer_tools("/usr/bin/lipo"), "無法辨識轉接程式，檢查方式需要更新")
        self.assertEqual({}, {tool: place for tool, place in found.items() if needs_developer_tools(tool)})
        for tool in found:
            self.assertTrue(os.access(tool, os.X_OK), tool)

    def test_debug_blocks_are_ignored(self):
        text = 'a\n#if DEBUG\nb\n#if arch(arm64)\nc\n#endif\n#else\nd\n#endif\n#if arch(arm64)\ne\n#endif'
        self.assertEqual(["a", "d", "e"], [line for _, line in release_lines(text)])

    def test_architecture_check_without_developer_tools(self):
        """以更新程式的判斷方式讀取本機程式的架構。"""
        code = '''import Foundation
let bundle = Bundle(url: URL(fileURLWithPath: CommandLine.arguments[1]))!
let known = [NSBundleExecutableArchitectureARM64: "arm64", NSBundleExecutableArchitectureX86_64: "x86_64"]
print((bundle.executableArchitectures ?? []).compactMap { known[$0.intValue] }.sorted().joined(separator: " "))
'''
        with tempfile.TemporaryDirectory(prefix="unifyime-tools-") as folder:
            folder = Path(folder)
            (folder / "main.swift").write_text(code)
            subprocess.run(["swiftc", str(folder / "main.swift"), "-o", str(folder / "check")], check=True)
            for arch in ("arm64", "x86_64"):
                app = folder / f"{arch}.app/Contents"
                (app / "MacOS").mkdir(parents=True)
                (app / "Info.plist").write_text('<plist version="1.0"><dict><key>CFBundleExecutable</key>'
                                                '<string>demo</string><key>CFBundleIdentifier</key>'
                                                f'<string>test.{arch}</string></dict></plist>')
                (folder / "demo.swift").write_text("print(1)\n")
                subprocess.run(["swiftc", "-target", f"{arch}-apple-macos13.0", str(folder / "demo.swift"),
                                "-o", str(app / "MacOS/demo")], check=True)
                answer = subprocess.run([str(folder / "check"), str(app.parent)], capture_output=True, text=True,
                                        check=True, env={**os.environ, "DEVELOPER_DIR": "/var/empty"}).stdout
                self.assertEqual(arch, answer.strip())


if __name__ == "__main__":
    unittest.main(verbosity=2)
