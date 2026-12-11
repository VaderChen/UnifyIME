"""下載或匯入正式模型分件，驗證全部檔案後才讓輸入法看見新資料。"""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import sys
import tarfile
import tempfile
from urllib.request import Request, urlopen


def verify_metadata(entry):
    return (type(entry.get("size")) is int and entry["size"] > 0
            and isinstance(entry.get("sha256"), str) and bool(re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])))


def read_manifest(path):
    manifest = json.loads(path.read_text())
    files = manifest["files"]
    parts = manifest["parts"]
    asset = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    if manifest["schema"] != 1 or asset != manifest["assetID"] or not parts or not files:
        raise ValueError("模型清單格式或摘要不符")
    for name, entry in files.items():
        normalized = PurePosixPath(name)
        if (normalized.is_absolute() or normalized.as_posix() != name or ".." in normalized.parts
                or name in {"", ".", ".verified"} or not verify_metadata(entry)):
            raise ValueError(f"模型檔案資訊無效：{name}")
    for index, entry in enumerate(parts, 1):
        if entry["name"] != f"UnifyIME-CommitModel-arm64.tar.gz.{index:02d}" or not verify_metadata(entry):
            raise ValueError("模型分件資訊無效")
    return manifest


def verified_copy(source, destination, entry):
    digest = hashlib.sha256()
    size = 0
    with destination.open("xb") as target:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            size += len(block)
            if size > entry["size"]:
                raise ValueError(f"{destination.name} 超過清單大小")
            digest.update(block)
            target.write(block)
    if size != entry["size"] or digest.hexdigest() != entry["sha256"]:
        raise ValueError(f"{destination.name} 的大小或 SHA-256 不符")


class ArchiveReader:
    def __init__(self, parts, scratch, source_dir, release_url):
        self.parts = iter(parts)
        self.scratch = scratch
        self.source_dir = source_dir
        self.release_url = release_url
        self.current = None
        self.path = None

    def close(self):
        if self.current is not None:
            self.current.close()
            self.current = None
        if self.path is not None:
            self.path.unlink(missing_ok=True)
            self.path = None

    def next_part(self):
        self.close()
        part = next(self.parts, None)
        if part is None:
            return False
        name = part["name"]
        print(f"正在驗證 {name}（{part['size']:,} 位元組）", flush=True)
        if self.source_dir is not None:
            local = self.source_dir / name
            if local.stat().st_size != part["size"]:
                raise ValueError(f"{name} 大小不符")
            with local.open("rb") as original:
                if hashlib.file_digest(original, "sha256").hexdigest() != part["sha256"]:
                    raise ValueError(f"{name} 的 SHA-256 不符")
            self.current = local.open("rb")
        else:
            self.path = self.scratch / name
            request = Request(self.release_url + name, headers={"User-Agent": "UnifyIME-CommitModel"})
            with urlopen(request, timeout=60) as response:
                verified_copy(response, self.path, part)
            self.current = self.path.open("rb")
        return True

    def read(self, count):
        blocks = []
        while count > 0:
            if self.current is None and not self.next_part():
                break
            block = self.current.read(count)
            if not block:
                self.close()
                continue
            blocks.append(block)
            count -= len(block)
        return b"".join(blocks)


def install(manifest_path, destination, source_dir=None, release_url=None):
    manifest = read_manifest(manifest_path)
    destination.mkdir(parents=True, exist_ok=True)
    active = destination / manifest["assetID"]
    with (destination / ".install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if active.exists():
            if (active / ".verified").read_text() == manifest["assetID"]:
                print("這個版本的正式模型已安裝。")
                return active
            raise ValueError("目標資料夾已存在且無有效驗證標記")
        with tempfile.TemporaryDirectory(prefix=".stage-", dir=destination) as temporary:
            work = Path(temporary)
            payload = work / "assets"
            payload.mkdir()
            reader = ArchiveReader(manifest["parts"], work, source_dir, release_url)
            installed = set()
            try:
                with tarfile.open(fileobj=reader, mode="r|gz") as archive:
                    for entry in archive:
                        name = entry.name
                        expected = manifest["files"].get(name)
                        if not entry.isfile() or not expected or name in installed or entry.size != expected["size"]:
                            raise ValueError(f"模型封包成員不符：{name}")
                        target = payload / name
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with archive.extractfile(entry) as source:
                            verified_copy(source, target, expected)
                        installed.add(name)
                while reader.read(1024 * 1024):
                    pass
            finally:
                reader.close()
            if installed != set(manifest["files"]):
                raise ValueError("模型封包缺少檔案")
            (payload / ".verified").write_text(manifest["assetID"], encoding="utf-8")
            payload.rename(active)
    print("正式模型已啟用。切換至其他輸入法，再切回全一輸入法。")
    return active


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--destination", required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--from-directory", type=Path)
    source.add_argument("--release-url")
    args = parser.parse_args()
    if args.release_url and not re.fullmatch(
            r"https://github\.com/VaderChen/UnifyIME/releases/download/v1\.\d{2}\.\d{4}-build-\d{4}/",
            args.release_url):
        parser.error("模型下載需要正式 GitHub Release 的固定版本網址")
    try:
        install(args.manifest, args.destination, args.from_directory, args.release_url)
    except (OSError, ValueError, tarfile.TarError, KeyError) as error:
        print(f"模型安裝失敗：{error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
