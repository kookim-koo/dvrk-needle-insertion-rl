"""Filter pip check diagnostics for the Session B environment."""

import re
import sys
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

_CONFLICT = re.compile(r"^(\S+) \S+ (?:has requirement|requires) ([\w.-]+)")


def main() -> int:
    """Read pip check output from stdin and report critical dependency conflicts."""
    requirements = Path(__file__).resolve().parents[2] / "requirements/isaac.txt"
    critical = {"skrl", "numpy"}
    for line in requirements.read_text().splitlines():
        requirement = line.partition("#")[0].strip()
        if requirement:
            critical.add(canonicalize_name(Requirement(requirement).name))

    failed = False
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        match = _CONFLICT.match(line)
        names = (canonicalize_name(name) for name in match.groups()) if match else ()
        if any(
            name in critical or name.startswith(("isaacsim", "isaaclab", "torch")) for name in names
        ):
            print(line, file=sys.stderr)
            failed = True
        elif line == "No broken requirements found.":
            print(line)
        else:
            print(f"WARNING: {line}", file=sys.stderr)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
