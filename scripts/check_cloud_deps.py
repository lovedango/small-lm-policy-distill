"""Verify active requirements recursively, ignoring unrelated packages in the GPU image."""

from importlib.metadata import requires, version
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


def check():
    pending = ["torch"]
    for name in ("requirements.txt", "requirements-cloud.txt"):
        for line in Path(name).read_text(encoding="utf-8").splitlines():
            line = line.split("#", 1)[0].strip()
            if line and not line.startswith("-r"):
                pending.append(line)
    checked = set()
    while pending:
        req = Requirement(pending.pop())
        if req.marker and not req.marker.evaluate({"extra": ""}):
            continue
        installed = version(req.name)
        if not req.specifier.contains(installed, prereleases=True):
            raise RuntimeError(f"Expected {req}, installed {installed}")
        name = canonicalize_name(req.name)
        if name not in checked:
            checked.add(name)
            pending.extend(requires(name) or [])
    print("Validated project dependencies:", len(checked))


if __name__ == "__main__":
    check()
