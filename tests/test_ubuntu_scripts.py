"""Offline script checks; Ubuntu/ROS acceptance remains a human test."""

import ast
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ("setup_ubuntu.sh", "check_env.sh", "run.sh")


def test_dvrk_launch_syntax() -> None:
    source = (ROOT / "scripts/dvrk_psm.launch.py").read_text()
    ast.parse(source)
    assert "arm_state_publishers" not in source


@pytest.mark.parametrize("script", SCRIPTS)
def test_bash_syntax(script: str) -> None:
    subprocess.run(["bash", "-n", str(ROOT / "scripts" / script)], check=True)


@pytest.mark.parametrize("target", ["", "unknown"])
def test_run_usage(target: str) -> None:
    result = subprocess.run(
        ["bash", str(ROOT / "scripts/run.sh"), target], capture_output=True, text=True
    )
    assert result.returncode == 2
    assert "Usage:" in result.stderr


def test_setup_rerun(tmp_path: Path) -> None:
    """Exercise installs/import once, repeated setup, and NumPy-change rejection."""
    repo = tmp_path / "repo"
    scripts = repo / "scripts"
    scripts.mkdir(parents=True)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    workspace = tmp_path / "workspace"
    log = tmp_path / "calls"
    release = tmp_path / "os-release"
    release.write_text("ID=ubuntu\nVERSION_ID=22.04\n")
    ros = tmp_path / "humble"
    ros.mkdir()
    numpy = bin_dir / "system_python"
    numpy.write_text(
        "#!/bin/bash\n"
        'if [[ $* == *pip* ]]; then touch "$PIP_DONE"; fi\n'
        "if [[ $* == *numpy* ]]; then\n"
        "  if [[ -n ${CHANGE_NUMPY:-} && -f $PIP_DONE ]]; then echo 2.0; "
        "else echo 1.21.5; fi\nfi\n"
    )
    numpy.chmod(0o755)
    mock = bin_dir / "mock"
    mock.write_text(
        '#!/bin/bash\nset -eu\nname=${0##*/}\necho "$name $*" >> "$CALLS"\n'
        "case $name in\n"
        'realpath) printf "%s\\n" "${@: -1}" ;;\n'
        "apt-cache) echo ros-humble-joint-state-publisher ;;\n"
        'dpkg-query) [[ -f $APT_DONE ]] && printf "install ok installed" ;;\n'
        'sudo) [[ $1 != apt-get || $2 != install ]] || touch "$APT_DONE" ;;\n'
        "vcs) mkdir -p sawIntuitiveResearchKit ;;\n"
        "nvidia-smi) exit 1 ;;\n"
        "esac\n"
    )
    mock.chmod(0o755)
    for name in ("apt-cache", "dpkg-query", "sudo", "vcs", "env", "uv", "nvidia-smi", "realpath"):
        (bin_dir / name).symlink_to(mock)
    python = repo / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text("#!/bin/bash\nexit 0\n")
    python.chmod(0o755)
    package = repo / "ros2_ws/src/needle_assist_ros"
    package.mkdir(parents=True)
    source = (ROOT / "scripts/setup_ubuntu.sh").read_text()
    source = source.replace("/etc/os-release", str(release))
    source = source.replace("/opt/ros/humble", str(ros))
    source = source.replace("/usr/bin/python3", str(numpy))
    script = scripts / "setup_ubuntu.sh"
    script.write_text(source)
    env = dict(
        os.environ,
        PATH=f"{bin_dir}:{os.environ['PATH']}",
        DVRK_WS=str(workspace),
        CALLS=str(log),
        APT_DONE=str(tmp_path / "apt_done"),
        PIP_DONE=str(tmp_path / "pip_done"),
    )
    for _ in range(2):
        subprocess.run(["bash", str(script)], env=env, check=True, capture_output=True)
    calls = log.read_text()
    assert calls.count("vcs import") == 1
    assert calls.count("sudo -v") == 1
    assert calls.count("sudo apt-get install") == 1
    assert calls.count("uv pip install") == 4
    assert "--index-url https://download.pytorch.org/whl/cpu" in calls
    assert (workspace / "src/needle_assist_ros").resolve() == package
    Path(env["PIP_DONE"]).unlink()
    result = subprocess.run(
        ["bash", str(script)], env=dict(env, CHANGE_NUMPY="1"), capture_output=True, text=True
    )
    assert result.returncode != 0
    assert "NumPy changed" in result.stderr


def test_shellcheck_when_available() -> None:
    shellcheck = shutil.which("shellcheck")
    if shellcheck is None:
        pytest.skip("shellcheck runs in CI")
    subprocess.run([shellcheck, *(str(ROOT / "scripts" / s) for s in SCRIPTS)], check=True)
