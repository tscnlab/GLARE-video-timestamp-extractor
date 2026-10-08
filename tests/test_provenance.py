"""Check release identity and dirty-checkout protection using isolated Git repos."""

import subprocess
import tempfile
import unittest
from pathlib import Path

from glare_video_timestamps import __version__
from glare_video_timestamps.provenance import get_provenance, require_release


class ProvenanceTests(unittest.TestCase):
    """Exercise citable release and development source identity constraints."""

    def test_release_requires_clean_tagged_locked_source(self):
        """A version label alone cannot claim a verified research release."""
        with tempfile.TemporaryDirectory() as value:
            root = Path(value)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            package = root / "glare_video_timestamps"
            package.mkdir()
            (package / "__init__.py").write_text(f'__version__ = "{__version__}"\n')
            (root / "uv.lock").write_text("test lock")
            subprocess.run(["git", "-C", str(root), "add", "."], check=True)
            subprocess.run(["git", "-C", str(root), "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                            "commit", "-qm", "test source"], check=True)
            with self.assertRaises(RuntimeError):
                require_release(get_provenance(root))
            subprocess.run(["git", "-C", str(root), "tag", f"v{__version__}"], check=True)
            clean = get_provenance(root)
            require_release(clean)
            self.assertTrue(clean["is_release"])
            self.assertEqual(clean["release_id"], f"v{__version__}")
            (package / "__init__.py").write_text("changed source\n")
            dirty = get_provenance(root)
            self.assertTrue(dirty["working_tree_dirty"])
            self.assertNotEqual(clean["source_fingerprint"], dirty["source_fingerprint"])
            with self.assertRaises(RuntimeError):
                require_release(dirty)

    def test_archive_reports_version_without_inventing_a_commit(self):
        """Non-Git source keeps its real package version and source fingerprint."""
        with tempfile.TemporaryDirectory() as value:
            identity = get_provenance(Path(value))
            self.assertEqual(identity["version"], __version__)
            self.assertIsNone(identity["git_commit"])
            self.assertFalse(identity["is_release"])


if __name__ == "__main__":
    unittest.main()
