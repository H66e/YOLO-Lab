"""Select a project and run its existing entrypoint in its own environment."""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.registry import ROOT, load_projects, local_path


def execution_plan(project, action, entrypoint=None, arguments=(), python=None):
    if project.metadata["status"] not in {"active", "completed"}:
        raise ValueError(f"{project.id} is {project.metadata['status']}; it has not been enabled for execution.")
    if action == "run":
        commands = project.metadata["entrypoints"]
        if entrypoint not in commands:
            raise ValueError(f"Unknown entrypoint {entrypoint!r}; available: {', '.join(commands)}")
        command = [str(local_path(project.root, commands[entrypoint]))]
    else:
        command = project.metadata["tests"]
        if not command:
            raise ValueError(f"No tests registered for {project.id}")
    executable = python or str(project.root / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python"))
    if arguments and arguments[0] == "--":
        arguments = arguments[1:]
    return {"cwd": str(project.root), "argv": [executable, *command, *arguments]}


def main(argv=None, root=ROOT):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", help="Explicit project interpreter override; otherwise use the project's .venv")
    parser.add_argument("--dry-run", action="store_true", help="Print argv and working directory without running")
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("list")
    commands.add_parser("show").add_argument("project")
    run = commands.add_parser("run")
    run.add_argument("project")
    run.add_argument("entrypoint")
    run.add_argument("arguments", nargs=argparse.REMAINDER)
    test = commands.add_parser("test")
    test.add_argument("project")
    test.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    try:
        projects = load_projects(root)
        if args.action == "list":
            for project in projects.values():
                print(f"{project.id:16} {project.metadata['status']:10} {project.metadata['summary']}")
            return 0
        if args.project not in projects:
            raise ValueError(f"Unknown project: {args.project}")
        project = projects[args.project]
        if args.action == "show":
            print(json.dumps({"directory": str(project.root.relative_to(root)), **project.metadata}, indent=2, ensure_ascii=False))
            return 0
        plan = execution_plan(project, args.action, getattr(args, "entrypoint", None), args.arguments, args.python)
        if args.dry_run:
            print(json.dumps(plan, indent=2, ensure_ascii=False))
            return 0
        if shutil.which(plan["argv"][0]) is None:
            raise ValueError(f"Project interpreter not found: {plan['argv'][0]}. Follow {project.root / 'README.md'} or set --python explicitly.")
        return subprocess.run(plan["argv"], cwd=plan["cwd"]).returncode
    except (ValueError, KeyError, OSError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
