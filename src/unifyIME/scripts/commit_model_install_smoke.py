#!/usr/bin/env python3
"""在隔離目錄驗證模型分件校驗、安裝交易與重跑。"""
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "CommitModel/worker"))
from install_assets import install


def metadata(data):
    return {"size": len(data), "sha256": sha256(data).hexdigest()}


class AssetInstallSmoke(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="UnifyIME-ModelInstallSmoke-")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root / "parts"
        self.source.mkdir()
        self.output = self.root / "installed"
        self.manifest = self.source / "manifest.json"

    def create_archive(self, archived_name="weights/model.bin", listed_bytes=b"weights"):
        buffer = io.BytesIO()
        archived = b"weights"
        name = "weights/model.bin"
        with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
            member = tarfile.TarInfo(archived_name)
            member.size = len(archived)
            archive.addfile(member, io.BytesIO(archived))
        data = buffer.getvalue()
        boundaries = [0, 9, 31, len(data)]
        pieces = []
        for index, (start, end) in enumerate(zip(boundaries, boundaries[1:]), 1):
            name_part = f"UnifyIME-CommitModel-arm64.tar.gz.{index:02d}"
            part = data[start:end]
            (self.source / name_part).write_bytes(part)
            pieces.append({"name": name_part, **metadata(part)})
        files = {name: metadata(listed_bytes)}
        identity = sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
        self.manifest.write_text(json.dumps({"schema": 1, "assetID": identity, "files": files, "parts": pieces}))
        return self.output / identity

    def test_verified_install_and_repeat(self):
        result = self.create_archive()
        self.assertEqual(install(self.manifest, self.output, self.source), result)
        self.assertEqual((result / "weights/model.bin").read_bytes(), b"weights")
        self.assertEqual(install(self.manifest, self.output, self.source), result)

    def test_corrupt_part_then_retry(self):
        result = self.create_archive()
        path = self.source / "UnifyIME-CommitModel-arm64.tar.gz.02"
        backup = path.read_bytes()
        path.write_bytes(b"x" * len(backup))
        with self.assertRaises(ValueError):
            install(self.manifest, self.output, self.source)
        self.assertFalse(result.exists())
        path.write_bytes(backup)
        self.assertEqual(install(self.manifest, self.output, self.source), result)

    def test_mismatched_member_keeps_previous_model(self):
        previous = self.create_archive()
        install(self.manifest, self.output, self.source)
        result = self.create_archive(listed_bytes=b"changed")
        with self.assertRaises(ValueError):
            install(self.manifest, self.output, self.source)
        self.assertFalse(result.exists())
        self.assertEqual((previous / "weights/model.bin").read_bytes(), b"weights")

    def test_archive_cannot_publish_unlisted_member(self):
        result = self.create_archive(archived_name="weights/other.bin")
        with self.assertRaises(ValueError):
            install(self.manifest, self.output, self.source)
        self.assertFalse(result.exists())


if __name__ == "__main__":
    unittest.main()
