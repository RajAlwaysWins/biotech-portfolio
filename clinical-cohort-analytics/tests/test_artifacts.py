"""Regression checks for empty rendering and safe input caching."""
import csv
import hashlib
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest import TestCase
from unittest.mock import patch
from xml.etree import ElementTree

import build_page
import run


class PageTest(TestCase):
    def render(self, attrition, changing, common):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "results").mkdir()
            (root / "assets").mkdir()
            copyfile(build_page.ROOT / "page_template.html", root / "page_template.html")
            with (root / "results" / "attrition.csv").open("w", newline="", encoding="utf-8") as output:
                writer = csv.writer(output)
                writer.writerow(("stage", "people"))
                writer.writerows(zip(run.STAGES, attrition, strict=True))
            with (root / "results" / "sensitivity.csv").open("w", newline="", encoding="utf-8") as output:
                writer = csv.writer(output)
                writer.writerow(("cohort_basis", "window_days", "eligible_people",
                                 "followed_people", "encounter_count"))
                for basis, counts in (("window_eligible", changing), ("common_180", common)):
                    writer.writerows(
                        (basis, window, *counts_for_window)
                        for window, counts_for_window in zip((30, 90, 180), counts, strict=True)
                    )

            with patch.object(build_page, "ROOT", root):
                build_page.main()

            return (
                (root / "index.html").read_text(encoding="utf-8"),
                ElementTree.parse(root / "assets" / "window-sensitivity.svg"),
            )

    def assert_empty_chart(self, html, svg):
        self.assertIn("No eligible people in the common 180-day cohort.", html)
        labels = [element.text for element in svg.findall(".//{*}text")]
        self.assertEqual(labels.count("No eligible people"), 3)
        self.assertEqual(len(svg.findall(".//{*}rect")), 1)  # background only

    def test_empty_cohort_renders_missing_rate_without_bars(self):
        empty = [(0, 0, 0)] * 3
        html, svg = self.render((0, 0, 0, 0, 0), empty, empty)
        self.assertIn('<p class="result-count">No eligible people</p>', html)
        self.assertNotIn("0.0%", html)
        self.assert_empty_chart(html, svg)

    def test_90_day_result_remains_when_common_180_day_cohort_is_empty(self):
        changing = [(2, 0, 0), (2, 1, 1), (0, 0, 0)]
        html, svg = self.render((2, 2, 2, 2, 1), changing, [(0, 0, 0)] * 3)
        self.assertIn('<p class="result-count">1 of 2</p>', html)
        self.assertIn("on days 1–90 after their first recorded type 2 diabetes diagnosis (50.0%)", html)
        self.assert_empty_chart(html, svg)

    def test_findings_distinguish_people_from_encounters(self):
        fixed = [(2, 1, 1), (2, 2, 3), (2, 2, 4)]
        html, _ = self.render((2, 2, 2, 2, 2), fixed, fixed)
        self.assertIn("1 person had a visit by day 30.", html)
        self.assertIn("1 additional person had a first follow-up visit.", html)
        self.assertIn("From days 91–180, no additional people did.", html)
        self.assertIn("There was 1 distinct encounter by day 30.", html)
        self.assertIn("Later windows added 2 encounters by day 90 and 1 encounter by day 180.", html)


class DownloadCacheTest(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.contents = b"person_id\n1\n"
        digest = hashlib.sha256(self.contents).hexdigest()
        self.enterContext(patch.object(run, "ROOT", self.root))
        self.enterContext(patch.object(run, "FILES", {"person": ("syntheaCDM", digest)}))

    def test_concurrent_first_downloads_use_distinct_temporary_paths(self):
        ready_to_replace = Barrier(2, timeout=10)
        temporary_paths = []
        replace = Path.replace

        def replace_together(temporary, destination):
            temporary_paths.append(temporary)
            ready_to_replace.wait()
            return replace(temporary, destination)

        with patch.object(run, "urlopen", side_effect=lambda *args, **kwargs: BytesIO(self.contents)):
            with patch.object(Path, "replace", replace_together):
                with ThreadPoolExecutor(max_workers=2) as pool:
                    paths = list(pool.map(run.verified_input, ("person", "person")))

        target = self.root / "data" / "person.csv"
        self.assertEqual(len(set(temporary_paths)), 2)
        self.assertEqual(paths, [target, target])
        self.assertEqual(target.read_bytes(), self.contents)
        self.assertEqual(list(target.parent.iterdir()), [target])

    def test_invalid_download_is_rejected_before_cache_write(self):
        with patch.object(run, "urlopen", return_value=BytesIO(b"unexpected")):
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                run.verified_input("person")
        self.assertFalse((self.root / "data" / "person.csv").exists())

    def test_temporary_file_is_removed_if_atomic_replacement_fails(self):
        with patch.object(run, "urlopen", return_value=BytesIO(self.contents)):
            with patch.object(Path, "replace", side_effect=OSError("simulated write error")):
                with self.assertRaisesRegex(OSError, "simulated write error"):
                    run.verified_input("person")
        self.assertEqual(list((self.root / "data").iterdir()), [])
