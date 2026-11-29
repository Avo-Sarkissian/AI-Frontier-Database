import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import pandas as pd
import requests
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
WF = ROOT / ".github" / "workflows" / "refresh.yml"

# Drives a scraper module through its failure path with the network forced to
# fail, then lets its __main__ block decide the process exit status.
_FAIL_DRIVER = """
import runpy, requests
def _boom(*a, **k):
    raise requests.RequestException("forced failure for test")
requests.get = _boom
runpy.run_module({mod!r}, run_name="__main__")
"""

def test_workflow_present_and_wired():
    assert WF.exists(), "refresh.yml not created"
    txt = WF.read_text()
    for needle in [
        "schedule:",
        "workflow_dispatch:",
        "contents: write",
        "pip install --require-hashes -r requirements.lock",
        "python -m data.scraper",
        "python -m data.local_scraper",
        "python -m data.image_scraper",
        "python -m data.video_scraper",
        "git diff --quiet -- data/raw/",
        "git ls-files --others --exclude-standard -- data/raw/",
        "build_static.py --data-only",
        "git pull --rebase --autostash origin main",
        "git push",
    ]:
        assert needle in txt, f"workflow missing: {needle}"


def test_schedule_buys_several_chances_an_hour():
    """GitHub's schedule service has dropped cron runs since 2026-08-26: this
    repo fell from 21-23 scheduled runs a day to 2-8 (community discussions
    #206019 and #207346 report the same onset, unanswered). Every cron
    expression is queued as its own job, so several per hour raise the odds
    that at least one fires; the change guard makes the surplus free. The top
    of the hour is GitHub's documented peak-load minute, so no entry sits on it."""
    txt = WF.read_text()
    crons = re.findall(r'^\s*-\s*cron:\s*"([^"]+)"', txt, flags=re.M)
    assert len(crons) >= 4, f"only {len(crons)} schedule entries: {crons}"
    minutes = [int(c.split()[0]) for c in crons]
    assert all(c.split()[1:] == ["*"] * 4 for c in crons), f"every entry must be hourly: {crons}"
    assert 0 not in minutes, "an entry sits on the top of the hour, GitHub's peak"
    assert len(set(minutes)) == len(minutes), f"duplicate minutes are wasted chances: {minutes}"
    assert max(b - a for a, b in zip(minutes, minutes[1:])) <= 20, (
        f"entries bunch up, leaving a long gap in the hour: {sorted(minutes)}"
    )


def test_external_dispatch_script_is_wired():
    """GitHub's cron drops runs, so the reliable trigger is an external
    scheduler POSTing workflow_dispatch. The script is the smoke test for that
    token, and the README is where the setup steps live."""
    script = ROOT / "scripts" / "dispatch_refresh.sh"
    assert script.exists(), "scripts/dispatch_refresh.sh missing"
    assert os.access(script, os.X_OK), "scripts/dispatch_refresh.sh is not executable"
    txt = script.read_text()
    assert "/actions/workflows/refresh.yml/dispatches" in txt
    assert '\\"ref\\"' in txt, "dispatch body must name the ref"
    assert "dispatch_refresh.sh" in (ROOT / "README.md").read_text(), (
        "README does not point at the smoke-test script"
    )


def test_scrape_failures_are_not_swallowed():
    """`|| echo "::warning::"` kept the job green while the image endpoint
    400'd for 29 days and stale ELOs were republished every hour."""
    txt = WF.read_text()
    steps = "\n".join(l for l in txt.splitlines() if not l.lstrip().startswith("#"))
    assert "::warning::" not in steps, "a scraper failure is being downgraded to a warning"
    assert 'echo "failed=${failed# }" >> "$GITHUB_OUTPUT"' in txt
    # Loud without an hourly red run: a failure opens (or updates) one rolling
    # issue, and only a clean run closes it.
    report = _step_block(txt, "Report scrape failures")
    assert '[ -n "${{ steps.scrape.outputs.failed }}" ]' in report
    assert "scripts/health_issue.sh open scrape" in report, "failed scrapes must be reported"
    assert "scripts/health_issue.sh close scrape" in report.split("else", 1)[1]
    assert "GH_TOKEN: ${{ github.token }}" in report


def test_failure_reporting_never_falls_silent():
    """If filing the issue fails, the step must go red (the old email), not
    pass quietly — that is how the image endpoint stayed dead for 29 days."""
    script = "\n".join(l for l in (ROOT / "scripts" / "health_issue.sh").read_text().splitlines()
                       if not l.lstrip().startswith("#"))
    assert "set -euo pipefail" in script
    assert "|| true" not in script and "::warning::" not in script
    assert "issues: write" in WF.read_text()
    tests_wf = (ROOT / ".github" / "workflows" / "tests.yml").read_text()
    assert "issues: write" in tests_wf
    # Only the bot's runs are softened; a person's push or PR still fails red.
    assert "continue-on-error: ${{ github.event_name == 'workflow_run' }}" in tests_wf
    assert "scripts/health_issue.sh open tests" in tests_wf


def test_a_data_guard_refusal_still_blocks_the_publish():
    txt = WF.read_text()
    sanity = _step_block(txt, "Sanity check")
    assert "id: sanity" in sanity and "continue-on-error: true" in sanity
    assert "set -o pipefail" in sanity, "tee would swallow data_guard's exit code"
    for step in ["Rebuild static site (data-only)", "Commit + push"]:
        assert "steps.sanity.outcome != 'failure'" in _step_block(txt, step), (
            f"{step!r} would publish data the guard refused")
    assert "scripts/health_issue.sh open data-guard" in _step_block(txt, "Report data-guard refusals")


def test_failure_is_reported_after_publishing():
    """Publishing what did succeed must come before the run is failed."""
    txt = WF.read_text()
    assert txt.index("git push") < txt.index("Report scrape failures")


@pytest.mark.parametrize("mod", ["data.scraper", "data.local_scraper", "data.image_scraper",
     "data.video_scraper"])
def test_scraper_exits_nonzero_when_upstream_fails(mod, tmp_path):
    """The workflow records failures with `python -m data.scraper || failed=...`.
    That guard is dead code unless the module actually exits non-zero — which is
    how the image endpoint 400'd for 29 days behind a green run."""
    # Redirect the scrape-status file: this test deliberately fails a scrape,
    # and recording that into data/raw/scrape_status.json would make the live
    # freshness badge warn because the suite had been run.
    env = {**os.environ, "AI_FRONTIER_STATUS_PATH": str(tmp_path / "status.json")}
    proc = subprocess.run(
        [sys.executable, "-c", _FAIL_DRIVER.format(mod=mod)],
        cwd=ROOT, capture_output=True, text=True, env=env,
    )
    assert proc.returncode != 0, (
        f"{mod} exited 0 on a failed scrape, so refresh.yml's `||` guard never "
        f"fires and stale data is published as fresh.\nstdout:\n{proc.stdout}"
    )


def test_row_loss_guard_replaces_the_bare_floor():
    txt = WF.read_text()
    assert "python data_guard.py" in txt
    assert "allow_shrink" in txt
    # the old inline absolute-only check is gone
    assert "refusing to publish'" not in txt


def test_actions_are_pinned_to_commit_shas():
    """This job holds contents:write on the branch GitHub Pages publishes, so
    "whatever v4 points at today" is a write-access dependency on someone
    else's mutable tag."""
    import re as _re
    for ref in _re.findall(r"uses:\s*(\S+)", WF.read_text()):
        _repo, _, rev = ref.partition("@")
        assert _re.fullmatch(r"[0-9a-f]{40}", rev), f"{ref} is not pinned to a SHA"


def test_dependencies_are_installed_by_hash():
    txt = WF.read_text()
    assert "--require-hashes" in txt
    assert 'pip install "plotly==' not in txt, (
        "the ad-hoc plotly override is back — pin it in requirements.txt instead"
    )
    lock = ROOT / "requirements.lock"
    assert lock.exists(), "no lockfile for the hash-pinned install"
    body = lock.read_text()
    assert "--hash=sha256:" in body
    assert "# WARNING" not in body, "the lockfile has unpinned packages"


def test_arch_scraper_exits_nonzero_when_upstream_fails(tmp_path):
    """arch_scraper is in refresh.yml's `|| failed=` chain too, so its exit code
    carries the same contract — but only on a run that actually looks something
    up. Point it at an empty ledger so it has work to do, then kill the network."""
    driver = """
import runpy, sys, requests
def _boom(*a, **k):
    raise requests.RequestException("forced failure for test")
requests.get = _boom
sys.argv = ["arch_scraper", "--limit", "2"]
runpy.run_module("data.arch_scraper", run_name="__main__")
"""
    env = {**os.environ,
           "AI_FRONTIER_STATUS_PATH": str(tmp_path / "status.json"),
           "AI_FRONTIER_ARCH_UNRESOLVED_PATH": str(tmp_path / "unresolved.csv")}
    proc = subprocess.run([sys.executable, "-c", driver], cwd=ROOT,
                          capture_output=True, text=True, env=env)
    assert proc.returncode != 0, (
        "arch_scraper exited 0 with the network down, so refresh.yml's `||` "
        f"guard never fires.\nstdout:\n{proc.stdout}"
    )
    assert not (tmp_path / "unresolved.csv").exists(), (
        "an outage was written into the settled-non-match ledger"
    )


def test_arch_scraper_makes_no_claim_when_it_has_nothing_to_look_up(tmp_path):
    """The other side of that contract, and it is deliberate.

    Once every resolvable name is cached and the rest are resting, a run does no
    network work — so it has no evidence about upstream and must not invent
    any. An HF outage during such an hour makes nothing staler than it already
    was; failing the run would be the false alarm this whole change removes.
    """
    from datetime import date
    from data import arch_scraper as A

    catalogue = pd.read_csv(A._LOCAL_CACHE)
    ledger = {str(r["name"]): {"name": str(r["name"]),
                               "params_b": float(r.get("params_b") or 0),
                               "attempts": 1, "last_tried": date.today().isoformat(),
                               "reason": "test"}
              for _, r in catalogue.iterrows()}

    def _boom(*a, **k):
        raise AssertionError("a rested run must not touch the network")

    with mock.patch.object(A, "_load_unresolved", lambda: ledger), \
         mock.patch.object(A, "_get", _boom), \
         mock.patch.object(A, "_save_unresolved", lambda l: None):
        assert A.scrape_and_save(sleep_s=0) is True


def test_workflow_runs_the_arch_scraper():
    """It is in the `|| failed=` chain, so it is part of the red/green contract."""
    assert "python -m data.arch_scraper" in WF.read_text()


def test_arch_scraper_is_green_when_the_api_answers_but_nothing_qualifies():
    """The inverse of the 29-silent-days bug, and just as bad.

    Forty catalogue rows are product names HuggingFace has no qualifying repo
    for; they fall back to the estimator by design. arch_scraper reported that
    steady state as `resolved 0 -> exit 1`, so refresh.yml failed EVERY hourly
    run with "the upstream endpoint is failing" while the endpoint was fine.
    An alert that fires sixty times a day is not read the sixty-first time.
    """
    from data import arch_scraper as A

    calls = {"search": 0}

    def _fake_get(url, params=None):
        calls["search"] += 1
        if params and params.get("search") == "llama":      # the control
            return [{"id": "meta-llama/Llama-3.1-8B", "safetensors": {"total": 8_030_261_248}}]
        return [{"id": "someone/unrelated-7b", "safetensors": {"total": 7_000_000_000}}]

    with mock.patch.object(A, "_get", _fake_get), \
         mock.patch.object(A, "_load_unresolved", lambda: {}), \
         mock.patch.object(A, "_save_unresolved", lambda ledger: None), \
         mock.patch.object(A, "time"):
        # 400B catalogue row vs a 7B candidate: nothing can clear the guard.
        assert A.scrape_and_save(limit=1, sleep_s=0) is True
    assert calls["search"], "the control query never ran"


def test_arch_scraper_is_red_when_the_control_query_fails():
    """...but a genuinely dead API must still turn the run red."""
    from data import arch_scraper as A

    def _fake_get(url, params=None):
        if params and params.get("search") == "llama":
            raise requests.RequestException("upstream down")
        return [{"id": "someone/unrelated-7b", "safetensors": {"total": 7_000_000_000}}]

    with mock.patch.object(A, "_get", _fake_get), \
         mock.patch.object(A, "_load_unresolved", lambda: {}), \
         mock.patch.object(A, "_save_unresolved", lambda ledger: None), \
         mock.patch.object(A, "time"):
        assert A.scrape_and_save(limit=1, sleep_s=0) is False


def test_a_transport_failure_is_never_recorded_as_a_settled_non_match():
    """A rate-limited lookup must not buy itself a week of silence.

    _RETRY_DAYS exists to stop the bot re-asking about names upstream has never
    published. If a 429 were written into that ledger it would suppress a name
    that was only ever unlucky.
    """
    from data import arch_scraper as A

    saved = {}
    def _boom(url, params=None):
        raise requests.RequestException("429")

    with mock.patch.object(A, "_get", _boom), \
         mock.patch.object(A, "_load_unresolved", lambda: {}), \
         mock.patch.object(A, "_save_unresolved", lambda ledger: saved.update(ledger)), \
         mock.patch.object(A, "time"):
        assert A.scrape_and_save(limit=2, sleep_s=0) is False
    assert saved == {}, f"a transport failure was cached as a non-match: {saved}"


def test_settled_non_matches_rest_between_retries():
    """Otherwise the hourly bot re-searches every permanent non-match forever —
    ~100 anonymous HuggingFace requests an hour to re-learn the same answer,
    which is how a client earns the rate limit that becomes a real outage."""
    from datetime import date, timedelta
    from data import arch_scraper as A

    today = date.today()
    fresh = {"params_b": 550.0, "last_tried": (today - timedelta(days=1)).isoformat()}
    stale = {"params_b": 550.0, "last_tried": (today - timedelta(days=A._RETRY_DAYS)).isoformat()}
    assert A._due(fresh, 550.0, today) is False
    assert A._due(stale, 550.0, today) is True
    assert A._due(None, 550.0, today) is True
    # the catalogue moved the parameter count, so the guard's verdict may change
    assert A._due(fresh, 551.0, today) is True


# ---------------------------------------------------------------------------
# The freshness badge said "Updated 11 hours ago ⚠" while all four scrapers
# were healthy and refreshing the page could not clear it.
#
# scrape_status.record() stamps fetched_at on every SUCCESSFUL scrape, so the
# runner always knew the data had just been verified. But refresh.yml only
# committed when a NUMBER moved -- scrape_status.json is deliberately excluded
# from the change guard so it cannot trigger a commit by itself -- so on a quiet
# upstream the fresh timestamp was written on the runner and thrown away. The
# site kept serving the stamp from the last run where some model's price
# happened to change, the browser aged it past STALE_AFTER_HOURS, and no
# refresh could help because the published manifest genuinely held that stamp.
#
# Observed 2026-08-30: data last moved 06:46; runs at 12:58 and 17:34 both
# scraped all four datasets successfully and skipped the commit; at 17:35 the
# badge read "Updated 11 hours ago" with the warning triangle.
# ---------------------------------------------------------------------------

def test_a_successful_scrape_publishes_freshness_even_when_no_data_moved():
    """The alarm itself, not the YAML that describes it."""
    from datetime import datetime, timedelta, timezone
    from data import scrape_status as S

    now = datetime(2026, 8, 30, 17, 35, tzinfo=timezone.utc)
    published = (now - timedelta(hours=10, minutes=49)).isoformat()   # 06:46
    assert S.heartbeat_due(published, now) is True, (
        "a run that verified the data 10h after the last published stamp must "
        "publish, or the badge warns about a pipeline that is working"
    )
    # ...but a stamp published minutes ago is not worth a commit. The guard
    # exists to stop the bot committing on every run; the heartbeat must not
    # quietly undo it.
    fresh = (now - timedelta(minutes=20)).isoformat()
    assert S.heartbeat_due(fresh, now) is False
    # Nothing published at all is the strongest possible case for publishing.
    assert S.heartbeat_due(None, now) is True


def test_heartbeat_publishes_a_failing_scrape_too():
    """ok=false has the same publication problem, and it is the worse one.

    If every scraper started failing on a quiet upstream, nothing would move, so
    nothing would be committed, and the site would keep showing the last happy
    status until the timestamps aged out. The heartbeat is what carries the bad
    news to the badge."""
    from datetime import datetime, timedelta, timezone
    from data import scrape_status as S

    now = datetime(2026, 8, 30, 17, 35, tzinfo=timezone.utc)
    stale = (now - timedelta(hours=6)).isoformat()
    assert S.heartbeat_due(stale, now) is True


def test_workflow_publishes_the_heartbeat_when_no_data_changed():
    txt = WF.read_text()
    assert "--heartbeat-due" in txt, "the workflow never asks whether to publish"
    assert "steps.heartbeat.outputs.due" in txt, "the heartbeat decision is unused"
    # Every step that publishes must run on the heartbeat path too, or the
    # timestamp is recomputed and still never reaches the site.
    for step in ["Rebuild static site (data-only)", "Commit + push"]:
        i = txt.index(step)
        window = txt[i:i + 400]
        assert "heartbeat.outputs.due" in window, (
            f"{step!r} still runs only when a number moved, so a verified-but-"
            f"unchanged scrape is never published"
        )


def test_stale_threshold_has_one_source():
    """Palettes, labels and price semantics each drifted from a second copy.
    A threshold in both Python and JS is the same bug waiting to happen."""
    from data import scrape_status as S

    js = (ROOT / "docs" / "app.js").read_text()
    assert "stale_after_hours" in js, "app.js does not read the threshold from the manifest"
    assert "STALE_AFTER_HOURS = 3" not in js, "app.js still hardcodes a rival threshold"
    assert "stale_after_hours" in (ROOT / "build_static.py").read_text(), (
        "build_static.py does not ship the threshold, so app.js has nothing to read"
    )
    assert S.STALE_AFTER_HOURS == S.stale_datasets.__defaults__[1]


def test_stale_threshold_survives_githubs_dropped_cron_runs():
    """The cron says hourly. GitHub does not honour it: across 59 successful
    runs (2026-08-24..31) the median gap was 1.3h but p90 was 6.9h and the
    largest was 19.7h. A 3h threshold therefore warned on a healthy pipeline
    roughly a tenth of the time, which is how a badge stops being read.

    A scraper that actually FAILS still flags instantly via ok=false, so buying
    quiet here costs nothing that matters."""
    from data import scrape_status as S
    assert S.STALE_AFTER_HOURS >= 7.0, (
        "threshold is back under the observed p90 gap between bot runs; it will "
        "warn about GitHub's scheduling, not about the data"
    )


# ---------------------------------------------------------------------------
# Economics archives (data/econ_archive.py). A second publisher in the same job
# must never cost the AA refresh, and must never fail silently either.
# ---------------------------------------------------------------------------

def _step_block(txt: str, name: str) -> str:
    i = txt.index(f"- name: {name}")
    j = txt.find("\n      - ", i + 1)
    return txt[i:j if j != -1 else len(txt)]


def test_econ_archive_step_is_wired_and_cannot_block_publish():
    txt = WF.read_text()
    assert "python -m data.econ_archive" in txt
    i = txt.index("python -m data.econ_archive")
    assert txt.index("python -m data.video_scraper") < i < txt.index("Change guard"), (
        "the archive step must run after the scrapers and before the change guard, "
        "so its files go through the guard, data_guard, the rebuild and the commit"
    )
    block = _step_block(txt, "Archive economics sources")
    assert "id: econ" in block
    assert "continue-on-error: true" in block, "a crash here would skip the AA publish"
    assert "timeout-minutes:" in block, "a hang here would skip the AA publish"
    assert '|| echo "failed=true" >> "$GITHUB_OUTPUT"' in block
    # The archive refuses a pruned upstream before data_guard sees it, so the
    # workflow's only remedy must reach the module too.
    assert "inputs.allow_shrink && '--allow-shrink'" in block
    # A dispatch can force every source once (proves the bot path without
    # waiting out the cadence); off by default, so the hourly runs never force.
    assert "inputs.force_econ && '--force'" in block
    head = txt[:txt.index("permissions:")]
    assert "force_econ:" in head and "default: false" in head.split("force_econ:")[1]
    report = _step_block(txt, "Report archive failures")
    assert txt.index("git push") < txt.index("- name: Report archive failures")
    assert txt.index("- name: Report scrape failures") < txt.index("- name: Report archive failures")
    assert "!cancelled()" in report, "a red AA report would hide a dead archive source"
    assert '"${{ steps.econ.outputs.failed }}" = "true"' in report
    assert '"${{ steps.econ.outcome }}" = "failure"' in report
    assert "scripts/health_issue.sh open econ" in report
    assert "scripts/health_issue.sh close econ" in report.split("else", 1)[1]


def _econ_env(tmp_path, failing_hours: float) -> dict:
    from datetime import datetime, timedelta, timezone
    from data import econ_archive as E

    now = datetime.now(timezone.utc)
    since = E._iso(now - timedelta(hours=failing_hours))
    ok = E._iso(now - timedelta(minutes=5))
    state = {name: {"checked_at": ok, "ok": True, "failing_since": None, "error": ""}
             for name in E.SOURCES}
    state["sofr"] = {"checked_at": since, "ok": False, "failing_since": since,
                     "error": "ConnectionError: earlier"}
    econ = tmp_path / "econ"
    econ.mkdir(parents=True)
    (econ / "fetch_state.json").write_text(json.dumps(state))
    return {**os.environ,
            "AI_FRONTIER_CARRIED_DIR": str(tmp_path),
            "AI_FRONTIER_EPOCH_DIR": str(tmp_path / "epoch"),
            "AI_FRONTIER_RAW_ECON_DIR": str(tmp_path / "raw_econ"),
            "AI_FRONTIER_STATUS_PATH": str(tmp_path / "status.json")}


def test_econ_archive_exits_nonzero_only_when_escalated(tmp_path):
    """A source failing for 24h+ fails the module (so the run goes red); one
    inside the grace period is a warning and exits 0. The network is forced
    down, and every file is redirected into tmp_path."""
    red = subprocess.run([sys.executable, "-c", _FAIL_DRIVER.format(mod="data.econ_archive")],
                         cwd=ROOT, capture_output=True, text=True,
                         env=_econ_env(tmp_path / "red", 25))
    assert red.returncode == 1, red.stdout + red.stderr
    assert "sofr: failing for 25h" in red.stdout
    green = subprocess.run([sys.executable, "-c", _FAIL_DRIVER.format(mod="data.econ_archive")],
                           cwd=ROOT, capture_output=True, text=True,
                           env=_econ_env(tmp_path / "green", 1))
    assert green.returncode == 0, green.stdout + green.stderr
    # the forced outage was recorded in the redirected state, not the real one
    st = json.loads((tmp_path / "red" / "econ" / "fetch_state.json").read_text())
    assert st["sofr"]["ok"] is False and "forced failure" in st["sofr"]["error"]
