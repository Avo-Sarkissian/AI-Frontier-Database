#!/usr/bin/env bash
# One rolling GitHub issue per kind of automated failure, instead of a red run.
#
# WHY THIS EXISTS
# ---------------
# GitHub emails the owner for every failed workflow run. The hourly bot
# (refresh.yml, and tests.yml after each refresh) went red once an hour for as
# long as an upstream AA change stayed unfixed: ~70 failed Tests runs and ~26
# failed refreshes between 2026-11-20 and 2026-11-29, one email each. Some of
# that red was on purpose (a 12h shrink confirmation keeps the scrape failing
# by design), so the inbox filled with mail that asked for nothing.
#
# A failure must still be LOUD — `|| echo ::warning::` once hid a dead image
# endpoint for 29 days. An open issue is loud: opening it sends one email, it
# sits in the repo's issue count until fixed, and it carries the detail. Every
# later failure of the same kind edits the body (edits send no email), and the
# first clean run closes it (one email: "recovered").
#
#   health_issue.sh open  <key> <title> [details-file]
#   health_issue.sh close <key>
#
# <key> names the failure kind (tests, scrape, econ, data-guard); the issue is
# found by a hidden marker in its body, not by title, so a person may retitle
# it. Needs GH_TOKEN with issues:write and GH_REPO. If gh itself fails, this
# exits non-zero and the step goes red — the fallback is the old email, never
# silence.
set -euo pipefail

action="${1:?usage: health_issue.sh open|close <key> [title] [details-file]}"
key="${2:?missing key}"
marker="<!-- health-issue:${key} -->"
run_url="${GITHUB_SERVER_URL:-https://github.com}/${GH_REPO:-${GITHUB_REPOSITORY:-}}/actions/runs/${GITHUB_RUN_ID:-0}"
now="$(date -u +%Y-%m-%dT%H:%MZ)"

existing="$(gh issue list --state open --limit 100 --json number,body \
  --jq "map(select(.body | contains(\"${marker}\"))) | .[0].number // empty")"

case "$action" in
  open)
    title="${3:?missing title}"
    details="${4:-}"
    first_seen="$now"
    if [ -n "$existing" ]; then
      prev="$(gh issue view "$existing" --json body --jq .body)"
      first_seen="$(printf '%s\n' "$prev" | sed -n 's/^\*\*First seen:\*\* \(.*\)$/\1/p' | head -1)"
      first_seen="${first_seen:-$now}"
    fi
    body_file="$(mktemp)"
    {
      echo "$marker"
      echo "Opened by the hourly automation in place of a failed run, so this sends"
      echo "one email instead of one an hour. Edited on every repeat; closed by the"
      echo "first clean run."
      echo
      echo "**First seen:** ${first_seen}"
      echo "**Last seen:** ${now} — ${run_url}"
      if [ -n "$details" ] && [ -s "$details" ]; then
        echo
        echo '```'
        head -c 60000 "$details"
        echo
        echo '```'
      fi
    } > "$body_file"
    if [ -n "$existing" ]; then
      gh issue edit "$existing" --body-file "$body_file" >/dev/null
      echo "Updated health issue #${existing} (${key})"
    else
      gh issue create --title "$title" --body-file "$body_file"
    fi
    ;;
  close)
    if [ -n "$existing" ]; then
      gh issue close "$existing" --comment "Recovered: ${now} — ${run_url}"
    else
      echo "No open health issue for ${key}"
    fi
    ;;
  *)
    echo "unknown action: $action" >&2
    exit 2
    ;;
esac
