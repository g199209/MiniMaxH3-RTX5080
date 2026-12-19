"""A preview server may expose only the directory containing index.html."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from urllib.parse import unquote

from tools.quality import image_url


class ReportImages(unittest.TestCase):
    def test_isolated_report(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "report"
            native = Path(tmp) / "quality" / "detailed.png"
            reference = Path(tmp) / "official" / "detailed.png"
            local = root / "model" / "image #1.png"
            paths = [native, reference, local]
            for path in paths:
                path.parent.mkdir(parents=True)
                path.write_bytes(path.parent.name.encode())

            urls = [image_url(path, root) for path in paths]
            self.assertEqual(urls[-1], "model/image%20%231.png")
            self.assertEqual(len(set(urls)), 3)
            self.assertEqual(image_url(native, root), urls[0])
            native.write_bytes(b"changed")
            self.assertNotEqual(image_url(native, root), urls[0])

            # Moving just the report must preserve all three original views.
            moved = root.rename(Path(tmp) / "offline")
            for url, path in zip(urls, paths):
                file = (moved / unquote(url)).resolve()
                self.assertTrue(file.is_relative_to(moved.resolve()))
                self.assertEqual(file.read_bytes(), path.parent.name.encode())
