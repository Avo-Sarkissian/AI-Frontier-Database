"""scripts/health_issue.sh against a fake `gh`: one issue per failure kind.

The point of the script is the email count. Opening sends one; editing sends
none; closing sends one. So a repeat must EDIT, never create, and a clean run
must close only the issue for its own kind.
"""
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "health_issue.sh"

# A tiny stateful gh: issues live in a JSON file, every call is logged.
FAKE_GH = r'''#!/usr/bin/env python3
import json, os, sys
state_p = os.environ["FAKE_GH_STATE"]
st = json.load(open(state_p))
a = sys.argv[1:]
st["calls"].append(a[:2])
def arg(flag):
    return a[a.index(flag) + 1] if flag in a else None
def save():
    json.dump(st, open(state_p, "w"))
if a[:2] == ["issue", "list"]:
    opened = [i for i in st["issues"] if i["state"] == "open"]
    q = arg("--jq")
    marker = q.split('contains("', 1)[1].split('")', 1)[0]
    hit = [i["number"] for i in opened if marker in i["body"]]
    print(hit[0] if hit else "")
elif a[:2] == ["issue", "view"]:
    print(next(i for i in st["issues"] if i["number"] == int(a[2]))["body"])
elif a[:2] == ["issue", "create"]:
    n = len(st["issues"]) + 1
    st["issues"].append({"number": n, "state": "open", "title": arg("--title"),
                         "body": open(arg("--body-file")).read()})
    print(f"https://github.com/x/y/issues/{n}")
elif a[:2] == ["issue", "edit"]:
    next(i for i in st["issues"] if i["number"] == int(a[2]))["body"] = open(arg("--body-file")).read()
elif a[:2] == ["issue", "close"]:
    next(i for i in st["issues"] if i["number"] == int(a[2]))["state"] = "closed"
else:
    sys.exit(f"unexpected gh call {a}")
save()
'''


@pytest.fixture
def gh(tmp_path):
    if shutil.which("bash") is None:
        pytest.skip("no bash")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "gh"
    fake.write_text(FAKE_GH)
    fake.chmod(0o755)
    state = tmp_path / "state.json"
    state.write_text(json.dumps({"issues": [], "calls": []}))
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}",
           "FAKE_GH_STATE": str(state), "GH_REPO": "x/y", "GITHUB_RUN_ID": "42"}

    def run(*args):
        subprocess.run(["bash", str(SCRIPT), *args], env=env, check=True,
                       capture_output=True, text=True, cwd=tmp_path)
        return json.loads(state.read_text())
    run.tmp = tmp_path
    return run


def test_a_repeat_failure_edits_the_one_issue(gh):
    details = gh.tmp / "d.txt"
    details.write_text("FAILED tests/test_x.py::test_y")
    st = gh("open", "tests", "Tests failing", str(details))
    st = gh("open", "tests", "Tests failing", str(details))
    st = gh("open", "tests", "Tests failing", str(details))
    creates = [c for c in st["calls"] if c == ["issue", "create"]]
    assert len(creates) == 1, "every repeat opened a new issue — one email each"
    assert len(st["issues"]) == 1
    body = st["issues"][0]["body"]
    assert "<!-- health-issue:tests -->" in body
    assert "FAILED tests/test_x.py::test_y" in body
    assert "/actions/runs/42" in body


def test_first_seen_survives_edits(gh):
    st = gh("open", "scrape", "AA scrape failing")
    first = [l for l in st["issues"][0]["body"].splitlines() if l.startswith("**First seen:**")]
    st = gh("open", "scrape", "AA scrape failing")
    again = [l for l in st["issues"][0]["body"].splitlines() if l.startswith("**First seen:**")]
    assert first == again and first


def test_close_touches_only_its_own_kind(gh):
    gh("open", "tests", "Tests failing")
    st = gh("open", "scrape", "AA scrape failing")
    st = gh("close", "tests")
    states = {i["title"]: i["state"] for i in st["issues"]}
    assert states == {"Tests failing": "closed", "AA scrape failing": "open"}


def test_close_with_nothing_open_is_a_quiet_no_op(gh):
    st = gh("close", "econ")
    assert st["issues"] == []
    assert ["issue", "close"] not in st["calls"]


def test_a_new_failure_after_recovery_opens_a_fresh_issue(gh):
    gh("open", "tests", "Tests failing")
    gh("close", "tests")
    st = gh("open", "tests", "Tests failing")
    assert [i["state"] for i in st["issues"]] == ["closed", "open"]
