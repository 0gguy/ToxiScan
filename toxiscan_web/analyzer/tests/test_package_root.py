"""The inference package must use ITS OWN folder as project root, wherever the web server is started.

Background: toxiscan_inference/src/toxiscan/config.py fixes the package root at first import by walking UP from the current
working directory until a folder holds both Banglish.xlsx and Bangla.xlsx. When this repository sits inside the research
workspace (which holds those files), that walk found the workspace, and Model C rejected its own bundle as "untrusted".
analyzer.services.inference.prepare_package() prevents this. These tests rebuild that situation with a throw-away folder
that holds two empty marker files, and run the checks in fresh interpreters (the root is decided once per process).

No real model is loaded here, except in the opt-in class at the end (set TOXISCAN_RUN_INTEGRATION=1).
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from django.conf import settings
from django.test import SimpleTestCase

from analyzer.services import inference

BASE = Path(settings.BASE_DIR).resolve()
INFERENCE = Path(settings.TOXISCAN_INFERENCE_DIR).resolve()
RUN_REAL = os.environ.get("TOXISCAN_RUN_INTEGRATION") == "1"


def _marker_tree():
    """A temporary folder that looks like the research workspace, plus a working folder inside it."""
    tmp = tempfile.TemporaryDirectory()
    root = Path(tmp.name).resolve()
    for name in ("Banglish.xlsx", "Bangla.xlsx"):
        (root / name).write_bytes(b"")
    work = root / "work" / "deeper"
    work.mkdir(parents=True)
    return tmp, root, work


def _run(code, cwd, *args, timeout=240):
    """Run `code` in a fresh interpreter started in `cwd`; it must print one JSON object."""
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8", "DJANGO_SETTINGS_MODULE": "config.settings"}
    env.pop("TOXISCAN_RUN_INTEGRATION", None)
    done = subprocess.run([sys.executable, "-c", code, str(BASE), str(INFERENCE), *map(str, args)], cwd=str(cwd), env=env,
                          capture_output=True, text=True, timeout=timeout)
    if done.returncode != 0:
        raise AssertionError(f"subprocess failed ({done.returncode}):\n{done.stderr[-1500:]}")
    return json.loads(done.stdout.strip().splitlines()[-1])


class NeutralDirectoryTests(SimpleTestCase):
    def test_neutral_directory_has_no_marker_in_it_or_any_parent(self):
        d = inference._neutral_directory()
        self.assertTrue(d.is_dir())
        self.assertFalse(any(inference._has_root_markers(x) for x in (d, *d.parents)))

    def test_candidate_inside_a_workspace_is_skipped(self):
        tmp, root, work = _marker_tree()
        self.addCleanup(tmp.cleanup)
        with mock.patch.object(inference.tempfile, "gettempdir", return_value=str(work)):
            d = inference._neutral_directory()
        self.assertNotEqual(d, work)
        self.assertNotIn(root, (d, *d.parents))

    def test_no_usable_directory_is_an_error_not_a_guess(self):
        with mock.patch.object(inference, "_has_root_markers", return_value=True):
            with self.assertRaises(RuntimeError):
                inference._neutral_directory()

    def test_working_directory_is_restored_even_if_the_import_fails(self):
        inference.reset_for_tests()
        self.addCleanup(inference.reset_for_tests)
        before = os.getcwd()
        with mock.patch.dict(sys.modules):                    # restored on exit
            sys.modules.pop("toxiscan.config", None)
            with mock.patch.object(inference.importlib, "import_module", side_effect=ImportError("boom")):
                with self.assertRaises(ImportError):
                    inference.prepare_package()
        self.assertEqual(os.getcwd(), before)


class RootResolutionTests(SimpleTestCase):
    """Fresh interpreters, started inside a folder tree that holds the marker files (like the research workspace)."""

    def test_the_hazard_exists_without_the_guard(self):
        # Documents why the guard is needed: importing the frozen config directly from such a folder picks that folder.
        tmp, root, work = _marker_tree()
        self.addCleanup(tmp.cleanup)
        out = _run("import os, sys, json\nsys.path.insert(0, os.path.join(sys.argv[2], 'src'))\nimport toxiscan.config as c\n"
                   "print(json.dumps({'root': str(c.ROOT)}))", work)
        self.assertTrue(os.path.samefile(out["root"], root))

    def test_guard_makes_the_package_use_its_own_folder_and_restores_the_directory(self):
        tmp, root, work = _marker_tree()
        self.addCleanup(tmp.cleanup)
        out = _run("import os, sys, json\nsys.path.insert(0, sys.argv[1])\nimport django; django.setup()\n"
                   "from analyzer.services import inference\nstart = os.getcwd()\ninference.prepare_package()\n"
                   "import toxiscan.config as c\nprint(json.dumps({'root': str(c.ROOT), 'cwd_restored': os.path.samefile(os.getcwd(), start)}))", work)
        self.assertEqual(Path(out["root"]).resolve(), INFERENCE)
        self.assertTrue(out["cwd_restored"])

    def test_start_up_hook_prepares_the_package(self):
        tmp, root, work = _marker_tree()
        self.addCleanup(tmp.cleanup)
        out = _run("import os, sys, json\nsys.path.insert(0, sys.argv[1])\nimport django; django.setup()\n"      # ready() runs here
                   "import toxiscan.config as c\nfrom analyzer.services import inference\n"
                   "print(json.dumps({'root': str(c.ROOT), 'ready': inference._package_ready}))", work)
        self.assertEqual(Path(out["root"]).resolve(), INFERENCE)
        self.assertTrue(out["ready"])

    def test_simultaneous_first_use_is_safe(self):
        tmp, root, work = _marker_tree()
        self.addCleanup(tmp.cleanup)
        out = _run("import os, sys, json, threading\nsys.path.insert(0, sys.argv[1])\nfrom django.conf import settings\n"
                   "settings.configure(TOXISCAN_INFERENCE_DIR=sys.argv[2])\nfrom analyzer.services import inference\n"
                   "start = os.getcwd(); errors = []\n"
                   "def go():\n    try:\n        inference.prepare_package()\n    except Exception as e:\n        errors.append(repr(e))\n"
                   "ts = [threading.Thread(target=go) for _ in range(12)]\n[t.start() for t in ts]\n[t.join() for t in ts]\n"
                   "import toxiscan.config as c\nprint(json.dumps({'errors': errors, 'root': str(c.ROOT), 'cwd_restored': os.path.samefile(os.getcwd(), start)}))", work)
        self.assertEqual(out["errors"], [])
        self.assertEqual(Path(out["root"]).resolve(), INFERENCE)
        self.assertTrue(out["cwd_restored"])

    def test_a_package_imported_with_the_wrong_root_is_refused_not_used(self):
        tmp, root, work = _marker_tree()
        self.addCleanup(tmp.cleanup)
        out = _run("import os, sys, json\nsys.path.insert(0, sys.argv[1])\nsys.path.insert(0, os.path.join(sys.argv[2], 'src'))\n"
                   "import toxiscan.config\nfrom django.conf import settings\nsettings.configure(TOXISCAN_INFERENCE_DIR=sys.argv[2])\n"
                   "from analyzer.services import inference\n"
                   "try:\n    inference.prepare_package()\n    r = 'accepted'\nexcept RuntimeError:\n    r = 'refused'\n"
                   "print(json.dumps({'result': r, 'ready': inference._package_ready}))", work)
        self.assertEqual(out["result"], "refused")
        self.assertFalse(out["ready"])


@unittest.skipUnless(RUN_REAL, "set TOXISCAN_RUN_INTEGRATION=1 to run real-model checks")
class RealModelsFromAWorkspaceFolderTests(SimpleTestCase):
    """Real models, started from inside a folder tree that holds the marker files (the failing situation)."""

    def test_models_a_and_c_load_and_score(self):
        tmp, root, work = _marker_tree()
        self.addCleanup(tmp.cleanup)
        out = _run("import os, sys, json\nsys.path.insert(0, sys.argv[1])\nimport django; django.setup()\n"
                   "from analyzer.services import inference\n"
                   "r = {m: inference.analyse('ajke ar kono kaj nai', m) for m in 'AC'}\n"
                   "print(json.dumps({m: [v['status'], v['scored']] for m, v in r.items()}))", work)
        self.assertEqual(out, {"A": ["ok", True], "C": ["ok", True]})

    def test_model_c_still_rejects_bundles_outside_its_trusted_location(self):
        tmp, root, work = _marker_tree()
        self.addCleanup(tmp.cleanup)
        src_bundle = INFERENCE / "artifacts/model_c/phase2/export/modelC_v1/model"
        out = _run("import os, sys, json, shutil\nsys.path.insert(0, sys.argv[1])\nimport django; django.setup()\n"
                   "from pathlib import Path\nfrom analyzer.services import inference\ninference.prepare_package()\n"
                   "from toxiscan.model_c.scoring import load_bundle_scorer\n"
                   "copy = Path(sys.argv[3]) / 'copied_bundle' / 'model'\nshutil.copytree(sys.argv[4], copy)\n"
                   "res = {}\n"
                   "for name, p in (('trusted', sys.argv[4]), ('copy_outside', copy), ('workspace_folder', Path(sys.argv[3]))):\n"
                   "    try:\n        load_bundle_scorer(p, 'cpu', 'fp32'); res[name] = 'accepted'\n"
                   "    except ValueError as e:\n        res[name] = 'rejected' if 'untrusted bundle location' in str(e) else 'other: ' + str(e)[:80]\n"
                   "    except Exception as e:\n        res[name] = 'error: ' + type(e).__name__\n"
                   "print(json.dumps(res))", work, root, src_bundle)
        self.assertEqual(out["trusted"], "accepted")
        self.assertEqual(out["copy_outside"], "rejected")
        self.assertEqual(out["workspace_folder"], "rejected")
