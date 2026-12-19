#!/usr/bin/env python3
#
# Copyright (c) 2026 vLLM Ascend contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""CODEOWNERS merge gate.

Two subcommands used by the CODEOWNERS gate steps of the ``ci-gate`` job in
``.github/workflows/pr_test.yaml``:

``check-approvals --pr N``
    Every file changed by the PR must have at least one CODEOWNERS owner whose
    latest review is APPROVED. Any GitHub user counts as a valid approver for
    an owner name (owners without write permission or without org membership
    are accepted on purpose; this is why the native
    ``require_code_owner_review`` is not used). The PR author never counts as
    an approver, even when listed as an owner. A ``/ignore-owner`` command
    comment from a user with write+ permission waives files from this check
    (see ``get_ignore_spec``); waived files are reported as warnings, and the
    ``check-coverage`` health gate below is never waived.

``check-coverage``
    CODEOWNERS health check (strict). Fails when:
    - a tracked file resolves to no owner at all - no matching entry, or only
      ownerless TODO entries - unless it is explicitly marked as deliberately
      unowned with a ``SKIP(owner)`` comment;
    - a non-comment entry matches no tracked file (stale entry: deleted file,
      removed directory, glob with zero hits). Files deleted or renamed away
      by the PR itself (``--pr`` / ``--deleted-json``) count as gone, and
      files it adds count as present; the PR head's own CODEOWNERS is what
      is judged. So a PR that removes a file is
      asked to remove its CODEOWNERS entry in the same PR, and a PR that
      does both is not flagged for an entry it already cleaned up;
    - an active entry has no owners (GitHub ignores it silently).

Comments carry two markers parsed from comment lines:
- ``TODO(owner): <pattern>`` followed by ``# <pattern> [@owner ...]``: pending
  entry, inactive but counts toward coverage.
- ``SKIP(owner): <pattern>``: deliberately unowned path, excluded from
  coverage requirements.
"""

import argparse
import base64
import fnmatch
import json
import os
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any

CODEOWNERS_PATH = ".github/CODEOWNERS"

# /ignore-owner: a maintainer escape hatch for the approval gate. The command
# lives in a PR comment; the gate re-reads comments and re-validates the
# commenter's permission on every run, so the bot's confirmation reply is UX
# only, never authority. Requires write+ (the /run command accepts triage+,
# but overriding ownership is a maintainer decision, not a triage one).
IGNORE_COMMAND = "/ci ignore-owner"
IGNORE_CLEAR_COMMAND = "/ci ignore-owner clear"
LEGACY_IGNORE_COMMAND = "/ignore-owner"
LEGACY_IGNORE_CLEAR_COMMAND = "/ignore-owner-clear"
# role_name values that grant write+. Overriding ownership is a maintainer
# decision, so triage is NOT accepted (unlike /run).
IGNORE_ALLOWED_ROLES = ("write", "maintain", "admin")
# Legacy `permission` field values that also grant write+. `permission` maps
# `maintain` -> "write" and `triage` -> "read", and a custom repository role
# that grants push also reports "write", so accepting this field catches
# maintainers whose access comes from a custom role (their `role_name` is the
# custom role's name, not one of IGNORE_ALLOWED_ROLES).
IGNORE_ALLOWED_PERMISSIONS = ("write", "admin")


@dataclass
class Rule:
    """One CODEOWNERS entry (active, TODO, or SKIP)."""

    pattern: str  # without leading '/', trailing '/' stripped
    owners: list[str] = field(default_factory=list)
    status: str = "active"  # active | todo | skip
    line: int = 0


def parse_codeowners(text: str) -> list[Rule]:
    """Parse CODEOWNERS content into rules, honoring TODO/SKIP comment markers."""
    rules: list[Rule] = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        stripped = lines[i].strip()
        # Comment lines carry the TODO/SKIP markers: "# TODO(owner): ..." etc.
        comment_body = stripped[1:].strip() if stripped.startswith("#") else ""
        if comment_body.startswith("TODO(owner):"):
            todo_parts = comment_body[len("TODO(owner):") :].split()
            pattern = _normalize_pattern(todo_parts[0])
            owners: list[str] = []
            # Optional rule line follows: "# /path @owner1 @owner2"
            if i + 1 < len(lines):
                nxt = lines[i + 1].strip()
                if nxt.startswith("# /"):
                    parts = nxt[2:].split()
                    owners = [p for p in parts[1:] if p.startswith("@")]
            rules.append(Rule(pattern, owners, "todo", i + 1))
            i += 2
            continue
        if comment_body.startswith("SKIP(owner):"):
            pattern = _normalize_pattern(comment_body[len("SKIP(owner):") :].strip())
            rules.append(Rule(pattern, [], "skip", i + 1))
            i += 1
            continue
        if not stripped or stripped.startswith("#"):
            i += 1
            continue
        parts = stripped.split()
        owners = [p for p in parts[1:] if p.startswith("@")]
        rules.append(Rule(_normalize_pattern(parts[0]), owners, "active", i + 1))
        i += 1
    return rules


def _normalize_pattern(raw: str) -> str:
    pattern = raw.lstrip("/")
    return pattern.rstrip("/")


def pattern_matches(pattern: str, path: str) -> bool:
    """CODEOWNERS matching: gitignore-style prefix for dirs, fnmatch for globs.

    A ``*`` never crosses a path separator (gitignore semantics), so
    ``ops/*.py`` matches ``ops/foo.py`` but not ``ops/sub/foo.py``.
    """
    if "*" in pattern:
        pat_parts = pattern.split("/")
        path_parts = path.split("/")
        if len(pat_parts) != len(path_parts):
            return False
        return all(fnmatch.fnmatch(p, g) for p, g in zip(path_parts, pat_parts))
    return path == pattern or path.startswith(pattern + "/")


def match_rule(rules: list[Rule], path: str) -> Rule | None:
    """Last matching rule wins (CODEOWNERS semantics)."""
    result = None
    for rule in rules:
        if pattern_matches(rule.pattern, path):
            result = rule
    return result


def resolve_owners(rules: list[Rule], path: str) -> tuple[list[str], bool]:
    """Owners responsible for ``path``.

    Returns ``(owners, skipped)``. Owners of EVERY matching active rule are
    unioned: a parent module owner also covers its submodules, so a more
    specific rule adds owners rather than replacing them.

    - one approval from any owner satisfies the approval gate;
    - a pending "changes requested" from any owner blocks the file;
    - a matching ``SKIP(owner)`` rule is the last word on its subtree -
      deliberately unowned, neither approval nor veto applies.
      ``TODO(owner)`` fills owners only when no active rule with owners
      matched and no SKIP overrode the subtree.
    """
    owners: list[str] = []
    skipped = False
    for rule in rules:
        if not pattern_matches(rule.pattern, path):
            continue
        if rule.status == "skip":
            owners = []
            skipped = True
        elif rule.status == "active" and rule.owners:
            # Union across all matching active rules (parent owner covers
            # submodules; a more specific rule adds owners).
            for o in rule.owners:
                if o not in owners:
                    owners.append(o)
            skipped = False
        elif rule.status == "todo" and not owners and not skipped:
            # IMPORTANT: copy, never alias `rule.owners`. Binding the rule's
            # list directly made a later `append()` (from an active rule)
            # mutate the TODO rule in place, polluting every subsequent
            # path resolution.
            owners = list(rule.owners)
    return owners, skipped


def _token() -> str:
    for name in ("GH_TOKEN", "GITHUB_TOKEN"):
        value = os.environ.get(name)
        if value:
            return value
    raise SystemExit("GH_TOKEN or GITHUB_TOKEN must be set for GitHub API access")


def gh_api(endpoint: str, *, ref: str | None = None, **params: object) -> Any:
    """Paginated GitHub REST call using urllib (no gh CLI dependency).

    Self-hosted runners do not ship the gh CLI, so requests go through the
    stdlib instead. All pages are fetched and concatenated: for array
    endpoints items are flattened into one list, for object endpoints the
    last page wins.
    """
    repo = os.environ["GITHUB_REPOSITORY"]
    path = endpoint.format(owner=repo.split("/")[0], repo=repo.split("/")[1], **params)
    items: list[object] = []
    is_array = False
    query = {"per_page": "100"}
    if ref is not None:
        query["ref"] = ref
    url: str | None = f"https://api.github.com/{path}?{urllib.parse.urlencode(query)}"
    while url:
        request = urllib.request.Request(
            url,
            headers={
                "Authorization": f"Bearer {_token()}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
        with urllib.request.urlopen(request) as response:
            body = json.load(response)
        is_array = isinstance(body, list)
        items.extend(body if is_array else [body])
        url = _next_link(response.headers.get("Link", ""))
    return items if is_array else (items[-1] if items else {})


def _next_link(link_header: str) -> str | None:
    """Extract the rel="next" URL from a GitHub Link header."""
    for part in link_header.split(","):
        segment = part.strip()
        if segment.endswith('rel="next"'):
            return segment[segment.index("<") + 1 : segment.index(">")]
    return None


def get_pr_file_entries(pr_number: int) -> list[dict]:
    return gh_api("repos/{owner}/{repo}/pulls/{pr}/files", pr=pr_number)


def get_pr_files(pr_number: int) -> list[str]:
    return sorted({item["filename"] for item in get_pr_file_entries(pr_number)})


def get_pr_deleted_files(pr_number: int) -> tuple[list[str], list[str]]:
    """Paths this PR deletes/renames away, and paths it adds/renames in.

    ``check-coverage`` judges staleness against the base branch tree, where
    a file deleted by the PR still exists - so a PR that removes a tracked
    file without removing its CODEOWNERS entry passed CI and only broke the
    gate for every later PR after merging. Deleted paths are subtracted
    from, and added paths unioned into, the tracked set so the gate judges
    the PR's resulting tree and flags a stale entry on the PR itself.
    """
    deleted = []
    added = []
    for item in get_pr_file_entries(pr_number):
        if item["status"] == "removed":
            deleted.append(item["filename"])
        elif item["status"] == "renamed":
            deleted.append(item["previous_filename"])
            added.append(item["filename"])
        elif item["status"] == "added":
            added.append(item["filename"])
    return sorted(set(deleted)), sorted(set(added))


def fetch_codeowners_at(ref: str) -> str:
    """CODEOWNERS content at ``ref`` (a PR head SHA) via the contents API."""
    data = gh_api("repos/{owner}/{repo}/contents/.github/CODEOWNERS", ref=ref)
    return base64.b64decode(data["content"]).decode()


def coverage_rules_for_pr(pr_number: int, base_rules: list[Rule]) -> list[Rule]:
    """Rules the coverage check judges: the PR head's CODEOWNERS.

    Coverage judges the PR's resulting tree, and the head CODEOWNERS is
    exactly the resulting CODEOWNERS, so it is fetched unconditionally.
    Deciding from the PR file list whether the PR edits CODEOWNERS is
    unsafe: GitHub computes that list lazily, and a stale list missing
    ``.github/CODEOWNERS`` made the gate judge the base rules and flag
    an entry the PR had already removed as stale (issue #26903). When
    the PR does not touch CODEOWNERS the head content equals the base
    content, so behavior is unchanged; the base rules are only a
    fallback for a failed fetch. The approval gate keeps parsing the
    base CODEOWNERS on purpose - approvals authorize against what is
    live on the base branch, not against the PR's proposal.
    """
    try:
        pr_data = gh_api("repos/{owner}/{repo}/pulls/{pr}", pr=pr_number)
        return parse_codeowners(fetch_codeowners_at(pr_data["head"]["sha"]))
    except (OSError, KeyError, ValueError) as error:
        print(
            f"::warning::could not fetch the PR head CODEOWNERS ({error}); "
            "judging coverage against the base branch CODEOWNERS instead",
            file=sys.stderr,
        )
        return base_rules


def get_pr_reviews(pr_number: int) -> dict[str, str]:
    """Latest review state per user, treating dismissals as approvals.

    The repo ruleset auto-dismisses reviews on every push, and GitHub
    overwrites the review's state to DISMISSED in the API - the original
    APPROVED state is unrecoverable. Per repo policy, approvals survive
    pushes, so a DISMISSED review is counted as an approval: owners approve
    once and stay approved while they leave the review in place. To withdraw
    an approval, an owner submits a new review that requests changes (which
    blocks the gate) instead of dismissing.
    """
    data = gh_api("repos/{owner}/{repo}/pulls/{pr}/reviews", pr=pr_number)
    latest: dict[str, str] = {}
    for review in data:
        # `user` is null for reviews by deleted/ghost accounts; skip them.
        user = (review.get("user") or {}).get("login")
        if not user:
            continue
        state = review["state"]
        if state == "DISMISSED":
            state = "APPROVED"
        if state in ("APPROVED", "CHANGES_REQUESTED"):
            latest[user] = state
    return latest


def is_write_plus(user: str) -> bool:
    """Whether ``user`` currently has write, maintain, or admin on the repo.

    Reads ``GET /repos/{owner}/{repo}/collaborators/{user}/permission`` and
    accepts write+ when EITHER field indicates it:

    - ``role_name``: the assigned role (admin/maintain/write/triage/read/none,
      or a custom role name);
    - ``permission``: the legacy base role (admin/write/read/none), where
      ``maintain`` maps to "write" and a custom role granting push also maps
      to "write".

    This endpoint requires read access to repository metadata, so the ci-gate
    job's ``GITHUB_TOKEN`` needs ``contents: read`` (set in ``pr_test.yaml``);
    the token of a fork PR is read-only but still requests that scope. Anyone
    can comment on a public repo, so a non-collaborator is a 404, not an error:
    an unknown role means "not write+", never a gate crash.

    A 403 means the permission could not be read at all (missing scope or a
    token without push access), which would silently turn a legitimate
    ``/ignore-owner`` into a no-op. It is reported as a workflow warning so the
    failure is diagnosable instead of looking like a plain missing permission.
    """
    try:
        data = gh_api("repos/{owner}/{repo}/collaborators/{user}/permission", user=user)
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return False
        if error.code == 403:
            print(
                f"::warning::cannot read the permission of {user} (HTTP 403); "
                f"treating /ignore-owner from this user as unauthorized",
                file=sys.stderr,
            )
            return False
        raise
    return data.get("role_name") in IGNORE_ALLOWED_ROLES or data.get("permission") in IGNORE_ALLOWED_PERMISSIONS


def _parse_ignore_line(first_line: str) -> tuple[str, list[str]] | None:
    """Parse a new or legacy ignore-owner command line into (kind, paths), or None."""
    if first_line in (IGNORE_CLEAR_COMMAND, LEGACY_IGNORE_CLEAR_COMMAND):
        return "clear", []
    for prefix in (IGNORE_COMMAND, LEGACY_IGNORE_COMMAND):
        if first_line == prefix:
            return "all", []
        if first_line.startswith(prefix + " "):
            paths = first_line[len(prefix) :].split()
            if prefix == IGNORE_COMMAND and len(paths) == 1 and paths[0].lower() == "clear":
                return "clear", []
            return ("paths", paths) if paths else ("all", [])
    return None


def get_ignore_spec(pr_number: int) -> tuple[str, list[str], str]:
    """The effective ``/ci ignore-owner`` state of the PR, from its comments.

    Scans issue comments oldest-first for the latest command from a human
    account with write+ permission, then returns ``(kind, paths, by)``:

    - ``("paths", [...], user)``: ignore only the listed paths;
    - ``("all", [], user)``: ignore every file of the PR;
    - ``("clear", [], "")``: ignores were explicitly revoked;
    - ``("none", [], "")``: no valid command at all.

    Replacement semantics: the newest *valid* command wins outright. A command
    from a bot, a deleted account, or a user without write+ is skipped rather
    than revoking an earlier valid waiver, so a drive-by commenter can neither
    grant nor revoke an ignore. Permission is re-validated against the
    commenter's CURRENT role on every run, so a waiver never outlives its
    author's access. Comments arrive oldest-first from the API, so the last
    valid match is the newest. The ignore persists for the lifetime of the PR:
    later commits keep it until it is replaced or cleared.
    """
    comments = gh_api("repos/{owner}/{repo}/issues/{pr}/comments", pr=pr_number)
    roles: dict[str, bool] = {}
    latest_parsed: tuple[str, list[str], str] | None = None
    for comment in comments:
        if (comment.get("user") or {}).get("type") == "Bot":
            continue
        body = (comment.get("body") or "").strip()
        first_line = body.splitlines()[0].strip() if body else ""
        parsed = _parse_ignore_line(first_line)
        if parsed is None:
            continue
        user = (comment.get("user") or {}).get("login") or ""
        # A deleted account (empty login) or a non-write+ commenter must never
        # grant an ignore; skip it instead of revoking a prior valid waiver.
        if not user:
            continue
        if user not in roles:
            roles[user] = is_write_plus(user)
        if not roles[user]:
            continue
        kind, paths = parsed
        latest_parsed = (kind, paths, "" if kind == "clear" else user)
    if latest_parsed is None:
        return "none", [], ""
    return latest_parsed


def path_is_ignored(path: str, kind: str, patterns: list[str]) -> bool:
    """Whether ``path`` is covered by the effective ignore spec."""
    if kind == "all":
        return True
    if kind == "paths":
        return any(pattern_matches(_normalize_pattern(p), path) for p in patterns)
    return False


def check_approvals(
    pr_number: int,
    pr_author: str,
    rules: list[Rule],
    files: list[str],
    reviews: dict[str, str],
    ignore_spec: tuple[str, list[str], str] = ("none", [], ""),
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Gate on owner approvals.

    Returns ``(failures, unclaimed, self_owned, ignored)``. Three categories
    are NOT gate failures by policy, and are surfaced as notices instead:

    - ``unclaimed``: files with no CODEOWNERS owner at all - nobody can
      approve them, maintainers handle claiming at their own pace;
    - ``self_owned``: files whose only owner is the PR author - a sole
      owner cannot self-approve, and requiring a second owner before any
      progress would block the module indefinitely. Consider adding a
      co-owner to CODEOWNERS;
    - ``ignored``: files waived by a valid ``/ignore-owner`` command (see
      ``get_ignore_spec``) - a maintainer with write+ accepted the change
      without owner review. Reported for transparency; this never affects
      ``check_coverage``, which keeps enforcing CODEOWNERS health.
    """
    failures = []
    unclaimed = []
    self_owned = []
    ignored = []
    ignore_kind, ignore_patterns, _ignore_by = ignore_spec
    for path in files:
        if path_is_ignored(path, ignore_kind, ignore_patterns):
            ignored.append(path)
            continue
        owners, skipped = resolve_owners(rules, path)
        if skipped:
            # Deliberately unowned path (SKIP(owner)): no approval required.
            continue
        if not owners:
            unclaimed.append(path)
            continue
        eligible = [o for o in owners if o.lstrip("@") != pr_author]
        if not eligible:
            # The sole owner is the PR author: self-approval is impossible,
            # and blocking the module on a second owner that does not exist
            # yet would stall it indefinitely. Notice instead.
            self_owned.append(path)
            continue
        # A pending "changes requested" from any owner of the file (excluding
        # the PR author) blocks it even when another owner approved; the
        # author must address the feedback and get the owner to re-review.
        blocking = [o.lstrip("@") for o in eligible if reviews.get(o.lstrip("@")) == "CHANGES_REQUESTED"]
        if blocking:
            failures.append(
                f"{path}: changes requested by {', '.join('@' + b for b in blocking)}; "
                "address the feedback, then ask them to re-review (approve or dismiss)"
            )
            continue
        approved = [o.lstrip("@") for o in eligible if reviews.get(o.lstrip("@")) == "APPROVED"]
        if not approved:
            failures.append(f"{path}: waiting for approval from one of: {', '.join(eligible)}")
    return failures, unclaimed, self_owned, ignored


def list_tracked_files(repo_root: str) -> list[str]:
    out = subprocess.run(["git", "ls-files"], capture_output=True, text=True, check=True, cwd=repo_root)
    return out.stdout.splitlines()


def is_contentless_file(path: str) -> bool:
    """True for zero-byte files (empty ``__init__.py``, ``.gitkeep``, ...).

    Contentless files carry no behavior to own, so they are exempt from the
    ownership requirement. Files missing from the working tree are NOT
    exempt: CI always checks out full trees, so a missing file only happens
    in partial local checkouts and must still be reported as unowned.
    """
    try:
        return os.path.getsize(path) == 0 and not os.path.islink(path)
    except OSError:
        return False


def check_coverage(
    rules: list[Rule],
    tracked: list[str],
    deleted: list[str] | None = None,
    added: list[str] | None = None,
) -> tuple[list[str], list[str]]:
    """CODEOWNERS health: ownership of tracked files + stale entries.

    ``deleted`` names files the PR removes (or renames away); ``added``
    names files it adds (or renames in). The tracked list comes from the
    base branch checkout, so the deleted ones still exist there and the
    added ones are missing: subtract the former and union the latter to
    judge the PR's resulting tree - a stale entry then lands on the PR
    that caused it, and an entry for a newly added file is not stale.

    Returns ``(errors, warnings)``:

    - **warning**: a file resolves to no owner (unclaimed module). These do
      not block CI - maintainers handle them at their own pace.
    - **error** (blocking): a stale entry (rule points at a deleted/renamed
      path, glob with zero hits) or an active entry without owners (GitHub
      ignores those silently, so they hide real gaps).

    ``SKIP(owner)`` paths and contentless (zero-byte) files such as empty
    ``__init__.py`` are exempt from both.
    """
    errors: list[str] = []
    warnings: list[str] = []

    for path in tracked + (added or []):
        if path == CODEOWNERS_PATH or is_contentless_file(path):
            continue
        owners, skipped = resolve_owners(rules, path)
        if skipped or owners:
            continue
        warnings.append(f"file has no CODEOWNERS owner: {path}")

    tracked_set = (set(tracked) | set(added or [])) - set(deleted or [])
    deleted_set = set(deleted or [])
    for rule in rules:
        if rule.status != "active":
            continue
        if not rule.owners:
            errors.append(f"CODEOWNERS entry has no owner and is ignored by GitHub (line {rule.line}): /{rule.pattern}")
            continue
        hit = any(pattern_matches(rule.pattern, path) for path in tracked_set)
        if not hit:
            note = ""
            if any(pattern_matches(rule.pattern, path) for path in deleted_set):
                # The entry only became stale because this PR deleted its
                # file: tell the author to fix CODEOWNERS in the same PR.
                note = " - its file is deleted by this PR; remove or update this entry in the same PR"
            errors.append(f"stale CODEOWNERS entry (line {rule.line}): /{rule.pattern} matches no tracked file{note}")
    return errors, warnings


def load_reviews_from_file(path: str) -> dict[str, str]:
    with open(path) as f:
        return json.load(f)


def load_files_from_file(path: str) -> list[str]:
    with open(path) as f:
        return json.load(f)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_approvals = sub.add_parser("check-approvals", help="gate on owner approvals")
    p_approvals.add_argument("--pr", type=int, help="PR number (uses gh api)")
    p_approvals.add_argument("--author", default="", help="PR author login")
    p_approvals.add_argument("--files-json", help="local fixture: changed files JSON")
    p_approvals.add_argument("--reviews-json", help="local fixture: reviews JSON")
    p_approvals.add_argument("--ignore-json", help="local fixture: ignore spec [kind, paths] JSON")

    p_cov = sub.add_parser("check-coverage", help="CODEOWNERS health check")
    p_cov.add_argument("--pr", type=int, help="PR number: also treat files it deletes/renames as gone")
    p_cov.add_argument("--deleted-json", help="local fixture: JSON list of paths deleted by the PR")
    p_cov.add_argument("--files-json", help="local fixture: tracked files JSON")
    p_cov.add_argument("--repo-root", default=".")

    args = parser.parse_args()
    with open(CODEOWNERS_PATH) as f:
        rules = parse_codeowners(f.read())

    if args.command == "check-approvals":
        if args.files_json and args.reviews_json:
            files = load_files_from_file(args.files_json)
            reviews = load_reviews_from_file(args.reviews_json)
        else:
            if not args.pr:
                parser.error("check-approvals requires --pr or fixtures")
            files = get_pr_files(args.pr)
            reviews = get_pr_reviews(args.pr)
            if not args.author:
                pr_data = gh_api("repos/{owner}/{repo}/pulls/{pr}", pr=args.pr)
                args.author = pr_data["user"]["login"]
        if args.ignore_json:
            with open(args.ignore_json) as f:
                loaded = json.load(f)
            ignore_spec = tuple(loaded) if len(loaded) == 3 else (loaded[0], loaded[1], "")
        elif args.pr:
            ignore_spec = get_ignore_spec(args.pr)
        else:
            ignore_spec = ("none", [], "")
        failures, unclaimed, self_owned, ignored = check_approvals(
            args.pr or 0, args.author, rules, files, reviews, ignore_spec
        )
        out = os.environ.get("UNCLAIMED_OUT")
        if out is not None:
            with open(out, "w") as f:
                f.write("\n".join(unclaimed))
        self_out = os.environ.get("SELF_OWNED_OUT")
        if self_out is not None:
            with open(self_out, "w") as f:
                f.write("\n".join(self_owned))
        detail_out = os.environ.get("APPROVAL_FAILURES_OUT")
        if detail_out is not None:
            with open(detail_out, "w") as f:
                f.write("\n".join(failures))
        ignored_out = os.environ.get("IGNORED_OUT")
        if ignored_out is not None:
            with open(ignored_out, "w") as f:
                f.write("\n".join(ignored))
        for path in unclaimed:
            print(f"  ::warning::{path}: no CODEOWNERS owner yet; no approval required")
        for path in self_owned:
            print(f"  ::warning::{path}: sole owner is the PR author; no additional approval required")
        ignore_by = ignore_spec[2] if len(ignore_spec) > 2 else ""
        for path in ignored:
            who = f" by @{ignore_by}" if ignore_by else ""
            print(f"  ::warning::{path}: codeowner approval ignored{who} (/ignore-owner)")
        if failures:
            print("codeowner approval check FAILED:")
            for failure in failures:
                print(f"  ::error::{failure}")
            return 1
        print("codeowner approval check PASSED")
        return 0

    if args.command == "check-coverage":
        if args.files_json:
            tracked = load_files_from_file(args.files_json)
        else:
            tracked = list_tracked_files(args.repo_root)
        added: list[str] = []
        if args.deleted_json:
            deleted = load_files_from_file(args.deleted_json)
        elif args.pr:
            deleted, added = get_pr_deleted_files(args.pr)
            # Judge the PR head's CODEOWNERS, so a PR that deletes a file
            # and removes its entry is not flagged for the entry it just
            # cleaned up.
            rules = coverage_rules_for_pr(args.pr, rules)
        else:
            deleted = []
        errors, warnings = check_coverage(rules, tracked, deleted, added)
        cov_out = os.environ.get("COVERAGE_ERRORS_OUT")
        if cov_out is not None:
            with open(cov_out, "w") as f:
                f.write("\n".join(errors))
        for warning in warnings:
            # Unclaimed files do not block CI (::warning shows in the job
            # summary); maintainers claim them at their own pace.
            print(f"  ::warning::{warning}")
        if errors:
            print("codeowner coverage check FAILED:")
            for failure in errors:
                print(f"  ::error::{failure}")
            return 1
        print(f"codeowner coverage check PASSED ({len(tracked)} files, {len(warnings)} unclaimed-file warnings)")
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
