"""Discover small, self-contained reproduction and research projects."""
import json
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATUSES = {"planned", "active", "paused", "completed"}


def local_path(root, value):
    if not isinstance(value, str) or not value or Path(value).is_absolute():
        raise ValueError(f"Expected a project-relative path: {value!r}")
    path = (root / value).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Path leaves project directory: {value}")
    return path


@dataclass(frozen=True)
class Project:
    root: Path
    metadata: dict

    @property
    def id(self):
        return self.metadata["id"]


def load_projects(root=ROOT):
    projects = {}
    for folder, kind in (("projects", "reproduction"), ("research", "study")):
        for path in sorted((root / folder).glob("*/project.json")):
            data = json.loads(path.read_text())
            project_root = path.parent
            identifier = data.get("id", "")
            if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", identifier) or identifier != project_root.name:
                raise ValueError(f"Invalid project id at {path}")
            if identifier in projects:
                raise ValueError(f"Duplicate project id: {identifier}")
            if data.get("schema_version") != 1 or data.get("kind") != kind:
                raise ValueError(f"Invalid schema or project kind at {path}")
            if data.get("status") not in STATUSES:
                raise ValueError(f"Invalid status at {path}")
            for key in ("title", "summary"):
                if not isinstance(data.get(key), str) or not data[key].strip():
                    raise ValueError(f"Missing {key} at {path}")
            commands = data.get("entrypoints")
            tests = data.get("tests")
            evidence = data.get("evidence")
            dependencies = data.get("depends_on")
            if not isinstance(commands, dict) or not all(isinstance(k, str) and k for k in commands):
                raise ValueError(f"Invalid entrypoints at {path}")
            for key, value in (("tests", tests), ("evidence", evidence), ("depends_on", dependencies)):
                if not isinstance(value, list) or not all(isinstance(x, str) and x for x in value):
                    raise ValueError(f"Invalid {key} at {path}")
            if data["status"] == "planned" and (commands or tests or evidence):
                raise ValueError(f"Planned project must not advertise executable work or results: {identifier}")
            if not (project_root / "README.md").is_file():
                raise ValueError(f"Missing README: {identifier}")
            for value in [*commands.values(), *evidence]:
                if not local_path(project_root, value).is_file():
                    raise ValueError(f"Missing project file: {identifier}/{value}")
            if "upstream" in data:
                source = data["upstream"]
                local_path(project_root, source["path"])
                if not re.fullmatch(r"[0-9a-f]{40}", source.get("commit", "")):
                    raise ValueError(f"Upstream must pin a full commit: {identifier}")
                if not isinstance(source.get("url"), str) or not source["url"]:
                    raise ValueError(f"Missing upstream URL: {identifier}")
            projects[identifier] = Project(project_root, data)
    for project in projects.values():
        for dependency in project.metadata["depends_on"]:
            if dependency == project.id or dependency not in projects:
                raise ValueError(f"Unknown or self dependency: {project.id} -> {dependency}")
    return projects
