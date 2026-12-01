"""Validate project metadata, submodule pins and maintained Markdown links."""
import configparser
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.registry import ROOT, load_projects


def check(root=ROOT):
    projects = load_projects(root)
    modules = configparser.ConfigParser()
    modules.read(root / ".gitmodules")
    registered = {modules[s]["path"]: modules[s]["url"] for s in modules.sections()}
    pins = {}
    for line in subprocess.check_output(["git", "ls-files", "--stage"], cwd=root, text=True).splitlines():
        metadata, path = line.split("\t", 1)
        mode, digest, stage = metadata.split()
        if mode == "160000" and stage == "0":
            pins[path] = digest
    for project in projects.values():
        if "upstream" in project.metadata:
            source = project.metadata["upstream"]
            path = str((project.root / source["path"]).relative_to(root))
            if registered.get(path) != source["url"] or pins.get(path) != source["commit"]:
                raise ValueError(f"Submodule URL or pin disagrees with manifest: {project.id}")
    documents = [root / "README.md", root / "NOTICE.md"]
    documents += list((root / "docs").glob("*.md")) + list((root / "templates").glob("*.md"))
    documents += list((root / "research").glob("*.md"))
    for project in projects.values():
        documents += [project.root / "README.md", *list((project.root / "docs").glob("*.md"))]
    for path in documents:
        # Only ordinary Markdown file links; anchors and remote links are not filesystem paths.
        for target in re.findall(r"\]\(([^)\s]+)\)", path.read_text()):
            if ":" in target or target.startswith("#"):
                continue
            destination = path.parent / unquote(target.split("#", 1)[0])
            if not destination.exists():
                raise ValueError(f"Broken local link: {path.relative_to(root)} -> {target}")
    print(f"Checked {len(projects)} projects, {len(documents)} documents, and pinned submodules")


if __name__ == "__main__":
    check()
