import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tools.lab import execution_plan, main
from tools.registry import load_projects


class ProjectToolsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def project(self, name="sample", status="active", folder="projects"):
        root = self.root / folder / name
        (root / "scripts").mkdir(parents=True)
        (root / "README.md").write_text("# Example\n")
        (root / "scripts/probe.py").write_text(
            "import json,sys\nfrom pathlib import Path\n"
            "Path('observed.json').write_text(json.dumps({'cwd':str(Path.cwd()),'args':sys.argv[1:],'python':sys.executable}))\n"
        )
        metadata = {
            "schema_version": 1, "id": name, "title": name, "kind": "reproduction" if folder == "projects" else "study",
            "status": status, "summary": "Fixture project", "entrypoints": {} if status == "planned" else {"probe": "scripts/probe.py"},
            "tests": [] if status == "planned" else ["-m", "unittest"], "evidence": [], "depends_on": [],
        }
        (root / "project.json").write_text(json.dumps(metadata))
        return root

    def edit(self, root, **changes):
        path = root / "project.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), **changes}))

    def test_projects_and_research_discovered_without_model_dependencies(self):
        self.project()
        root = self.project("study", folder="research")
        self.edit(root, depends_on=["sample"])
        self.assertEqual(set(load_projects(self.root)), {"sample", "study"})

    def test_executes_with_project_cwd_explicit_interpreter_and_exact_arguments(self):
        root = self.project()
        self.assertEqual(main(["--python", sys.executable, "run", "sample", "probe", "--", "path with spaces", "--flag"], self.root), 0)
        observed = json.loads((root / "observed.json").read_text())
        self.assertEqual(observed["cwd"], str(root))
        self.assertEqual(observed["args"], ["path with spaces", "--flag"])
        self.assertEqual(Path(observed["python"]).resolve(), Path(sys.executable).resolve())

    def test_dry_run_never_executes_and_uses_project_environment(self):
        root = self.project()
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(["--dry-run", "run", "sample", "probe"], self.root), 0)
        plan = json.loads(output.getvalue())
        self.assertTrue(Path(plan["argv"][0]).is_relative_to(root / ".venv"))
        self.assertFalse((root / "observed.json").exists())

    def test_missing_project_environment_does_not_fall_back_to_current_python(self):
        root = self.project()
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as result:
            main(["run", "sample", "probe"], self.root)
        self.assertEqual(result.exception.code, 2)
        self.assertFalse((root / "observed.json").exists())

    def test_planned_and_paused_projects_cannot_run_or_test(self):
        for status in ("planned", "paused"):
            self.project(status, status=status)
        for project in load_projects(self.root).values():
            for action in ("run", "test"):
                with self.assertRaisesRegex(ValueError, "not been enabled"):
                    execution_plan(project, action, "probe")

    def test_planned_project_cannot_advertise_results_or_execution(self):
        root = self.project(status="planned")
        self.edit(root, entrypoints={"probe": "scripts/probe.py"})
        with self.assertRaisesRegex(ValueError, "Planned project"):
            load_projects(self.root)

    def test_entrypoint_cannot_escape_project_directory(self):
        root = self.project()
        outside = self.root / "outside.py"
        outside.write_text("raise RuntimeError('must not execute')")
        self.edit(root, entrypoints={"probe": "../../outside.py"})
        with self.assertRaisesRegex(ValueError, "leaves project"):
            load_projects(self.root)

    def test_missing_script_and_unknown_dependency_are_rejected(self):
        root = self.project()
        self.edit(root, entrypoints={"probe": "scripts/missing.py"})
        with self.assertRaisesRegex(ValueError, "Missing project file"):
            load_projects(self.root)
        self.edit(root, entrypoints={"probe": "scripts/probe.py"}, depends_on=["unknown"])
        with self.assertRaisesRegex(ValueError, "Unknown or self dependency"):
            load_projects(self.root)

    def test_unknown_entrypoint_cannot_become_arbitrary_script_execution(self):
        self.project()
        with self.assertRaisesRegex(ValueError, "Unknown entrypoint"):
            execution_plan(load_projects(self.root)["sample"], "run", "scripts/probe.py")

    def test_process_failure_is_returned_to_caller(self):
        root = self.project()
        (root / "scripts/probe.py").write_text("raise SystemExit(7)")
        self.assertEqual(main(["--python", sys.executable, "run", "sample", "probe"], self.root), 7)


if __name__ == "__main__":
    unittest.main()
