# SPDX-License-Identifier: Apache-2.0
"""Maintain the contributor table in docs/source/community/contributors.md.

Run from the repository root with python tools/collect_contributors.py [command].
Omitting the command runs update. Add --dry-run to preview changes.

  update [--clean]                   Scan new commits. With --clean, also refresh all accounts.
  full                               Rebuild the table from the complete commit history.
  clean                              Refresh usernames and account visibility.
  add --commit SHA [--user LOGIN]    Add or restore a contributor using a commit.
  remove --user LOGIN                Remove a contributor by login, or use --user-id ID.

Install Git and the GitHub CLI (gh). For GitHub lookups, run 'gh auth login'
or set GH_TOKEN or GITHUB_TOKEN.

Commit history comes from the official vllm-project/vllm-ascend
main, releases/* and v*-dev branches via a separate Git cache.

You can run the script on any local branch with uncommitted changes.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timezone
from pathlib import Path

REPO = "vllm-project/vllm-ascend"
DOCUMENT = Path(__file__).resolve().parents[1] / "docs/source/community/contributors.md"
CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "vllm-ascend/contributors/repository.git"
START = "<!-- CONTRIBUTORS:START -->"
END = "<!-- CONTRIBUTORS:END -->"
HEADER = ["| Number | Contributor | Date | Commit ID |", "|:------:|:-----------:|:-----:|:---------:|"]
BATCH_SIZE = 100
ACCOUNT_WORKERS = 4
API_TIMEOUT_SECONDS = 60
SHA = r"[0-9a-f]{40}"
ROW = re.compile(
    r"\| \d+ \| \[@(.+?)\]\((\S+)\) <!-- id:(\d+) --> \| (\d{4}/\d{2}/\d{2}) \| "
    rf"\[[0-9a-f]+\]\(https://github\.com/{REPO}/commit/({SHA})\) \|"
)


@dataclass
class Contributor:
    login: str
    url: str
    day: date
    sha: str


@dataclass
class State:
    updated: str = ""
    heads: dict[str, str] = field(default_factory=dict)
    people: dict[int, Contributor] = field(default_factory=dict)
    unavailable: set[int] = field(default_factory=set)

    def visible(self):
        return {uid: p for uid, p in self.people.items() if uid not in self.unavailable}


# --- Official Git history -------------------------------------------------


def git(*args):
    return subprocess.check_output(["git", "-C", CACHE, *args], text=True).strip()


def fetch_heads():
    if not (CACHE / "config").exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        git("init", "--bare", "--quiet")

    url = f"https://github.com/{REPO}.git"
    # Only commit objects are needed for dates, author lookup and ancestry.
    git("config", "remote.origin.url", url)
    git("config", "remote.origin.promisor", "true")
    git("config", "remote.origin.partialclonefilter", "tree:0")
    git(
        "fetch",
        "--quiet",
        "--atomic",
        "--no-tags",
        "--filter=tree:0",
        "origin",
        "+refs/heads/main:refs/heads/main",
        "+refs/heads/releases/*:refs/heads/releases/*",
        "+refs/heads/v*-dev:refs/heads/v*-dev",
    )
    refs = git(
        "for-each-ref",
        "--format=%(refname:lstrip=2) %(objectname)",
        "refs/heads/main",
        "refs/heads/releases/",
        "refs/heads/v*-dev",
    )
    return dict(line.split() for line in refs.splitlines())


def scan_range(heads, previous):
    # Exclude commits already covered by any saved branch tip.
    args = ["--not", *previous.values()] if previous else []
    lines = git("log", "--format=%H %cI", *heads.values(), *args)
    return {sha: datetime.fromisoformat(when) for sha, when in (line.split() for line in lines.splitlines())}


# --- GitHub author and account lookup -------------------------------------


def api(endpoint, *args, allow_404=False):
    for attempt in range(3):
        try:
            result = subprocess.run(
                ["gh", "api", "--hostname", "github.com", endpoint, *args],
                text=True,
                capture_output=True,
                timeout=API_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired:
            error = f"Timed out after {API_TIMEOUT_SECONDS}s"
        else:
            if not result.returncode:
                return json.loads(result.stdout)
            error = result.stderr.strip()

        if allow_404 and "(HTTP 404)" in error:
            return None
        limited = "rate limit" in error.lower() or "HTTP 429" in error
        transient = re.search(r"HTTP 5\d\d|timed? ?out|connection reset|\bEOF\b", error, re.I)
        if not (limited or transient):
            raise ValueError(f"{endpoint}: {error}")
        if attempt == 2:
            if limited:
                raise ValueError(f"{endpoint}: {error}")
            raise ConnectionError(f"{endpoint}: {error}")
        print(f"Retrying {endpoint}: {error}", file=sys.stderr)
        time.sleep(60 if limited else 5 * (attempt + 1))


def merged_pr_author(sha):
    pages = api(f"repos/{REPO}/commits/{sha}/pulls", "--paginate", "--slurp")
    # Credit the PR creator only for the merge result. Other commits in the PR may have different authors.
    matches = [
        pr
        for page in pages
        for pr in page
        if pr["merged_at"]
        and pr["merge_commit_sha"] == sha
        and re.fullmatch(r"main|releases/.+|v[^/]*-dev", pr["base"]["ref"])
    ]
    if len(matches) == 1:
        return matches[0]["user"]
    return None


def authors(shas):
    """Credit the linked commit author, falling back to the creator of the associated merged PR."""
    shas = list(shas)
    author_field = 'c%d: object(oid: "%s") { ... on Commit { author { user { databaseId login } } } }'
    unlinked = []
    for start in range(0, len(shas), BATCH_SIZE):
        batch = shas[start : start + BATCH_SIZE]
        fields = " ".join(author_field % (i, sha) for i, sha in enumerate(batch))
        query = '{ repository(owner: "vllm-project", name: "vllm-ascend") { ' + fields + " } }"
        # gh exits nonzero for GraphQL errors, including partial responses.
        results = api("graphql", "-f", f"query={query}")["data"]["repository"]
        for i, sha in enumerate(batch):
            commit = results[f"c{i}"]
            user = commit["author"]["user"] if commit and commit["author"] else None
            if user and user["databaseId"] is not None:
                yield sha, user["databaseId"], user["login"]
            else:
                unlinked.append(sha)
        print(f"Resolved batch {start + len(batch)}/{len(shas)}.", flush=True)

    if unlinked:
        print(f"Checking {len(unlinked)} unlinked commits with REST.", flush=True)
    for index, sha in enumerate(unlinked, 1):
        user = api(f"repos/{REPO}/commits/{sha}")["author"]
        if user is None:
            user = merged_pr_author(sha)
        if user:
            yield sha, user["id"], user["login"]
        else:
            yield sha, None, None
        if index % BATCH_SIZE == 0:
            print(f"Checked {index}/{len(unlinked)} unlinked commits.", flush=True)


def account(uid):
    return api(f"user/{uid}", allow_404=True)


def check_accounts(state, ids, *, preserve_on_404=()):
    ids = sorted(ids)
    print(f"Checking {len(ids)} accounts.", flush=True)
    profiles = {}
    with ThreadPoolExecutor(max_workers=ACCOUNT_WORKERS) as pool:
        for start in range(0, len(ids), ACCOUNT_WORKERS):
            batch = ids[start : start + ACCOUNT_WORKERS]
            requests = {uid: pool.submit(account, uid) for uid in batch}
            for uid, request in requests.items():
                try:
                    profiles[uid] = request.result()
                except ConnectionError as exc:
                    print(f"Will retry after checking the other accounts: {exc}", file=sys.stderr)
            checked = start + len(batch)
            if checked % BATCH_SIZE == 0:
                print(f"Checked {checked}/{len(ids)} accounts.", flush=True)

    for uid in ids:
        user = profiles[uid] if uid in profiles else account(uid)
        if user is not None:
            state.unavailable.discard(uid)
            state.people[uid] = replace(state.people[uid], login=user["login"], url=user["html_url"])
        elif uid not in preserve_on_404:
            state.unavailable.add(uid)


# --- Full and incremental scans -------------------------------------------


def collect(state, heads, full, clean):
    if not full and heads == state.heads:
        if clean:
            check_accounts(state, state.people)
        return

    previous = {} if full else state.heads
    commits = scan_range(heads, previous)
    print(f"Scanning {len(commits)} commits.", flush=True)
    old_people = state.people.copy()
    if full:
        state.people.clear()
        state.unavailable.clear()

    accounts_to_check = set()
    unlinked = set()
    candidates = []
    for sha, uid, login in authors(commits):
        if uid is None:
            unlinked.add(sha)
            continue
        if uid not in state.people:
            candidates.append((sha, uid, login))
            accounts_to_check.add(uid)
        elif uid in state.unavailable or login != state.people[uid].login:
            accounts_to_check.add(uid)

    if full:
        # A saved row can still identify a commit when GitHub returns no account for it.
        resolved = {sha: uid for sha, uid, _ in candidates}
        for uid, person in old_people.items():
            if person.sha in unlinked:
                candidates.append((person.sha, uid, person.login))
            elif person.sha in resolved and resolved[person.sha] != uid:
                print(f"Attribution changed for {person.sha}: {uid} -> {resolved[person.sha]}", file=sys.stderr)

    # Register each new account at its earliest commit, regardless of lookup order.
    for sha, uid, login in sorted(candidates, key=lambda item: (commits[item[0]], item[0])):
        if uid not in state.people:
            day = commits[sha].astimezone(timezone.utc).date()
            state.people[uid] = Contributor(login, "-", day, sha)

    known = {person.sha for person in state.people.values()}
    for sha in sorted(unlinked - known):
        print(f"Unlinked author: {sha}", file=sys.stderr)

    if full or clean:
        check_accounts(state, state.people)
    else:
        # A 404 during an incremental rename check leaves an existing contributor visible until clean.
        check_accounts(state, accounts_to_check, preserve_on_404=old_people)
    state.heads = heads


# --- Contributor table and Markdown metadata ------------------------------


def read_state(body):
    state = State()
    if not body.strip():
        return state

    updated, metadata, table = body.strip().split("\n\n", 2)
    state.updated = datetime.strptime(updated, "Updated on %Y/%m/%d:").strftime("%Y/%m/%d")
    lines = metadata.splitlines()
    if lines[:2] != ["<!--", "version: 1"] or lines[-1] != "-->":
        raise ValueError("Invalid contributor metadata header.")
    for line in lines[2:-1]:
        key, values = line.split(": ", 1)
        if key == "head":
            branch, sha = values.split()
            if branch in state.heads or not re.fullmatch(SHA, sha):
                raise ValueError(f"Invalid branch snapshot: {line}")
            state.heads[branch] = sha
        elif key == "unavailable":
            raw_uid, login, day, sha = values.split()
            uid = int(raw_uid)
            if not re.fullmatch(SHA, sha) or uid in state.people:
                raise ValueError(f"Invalid hidden contributor: {line}")
            state.people[uid] = Contributor(login, "-", datetime.strptime(day, "%Y/%m/%d").date(), sha)
            state.unavailable.add(uid)
        else:
            raise ValueError(f"Unknown contributor metadata: {line}")

    rows = table.splitlines()
    if "main" not in state.heads or rows[:2] != HEADER:
        raise ValueError("Missing main snapshot or contributor table header.")
    for line in rows[2:]:
        match = ROW.fullmatch(line)
        if not match:
            raise ValueError(f"Invalid contributor row: {line}")
        login, url, uid, day, sha = match.groups()
        if int(uid) in state.people:
            raise ValueError(f"Duplicate contributor ID: {uid}")
        state.people[int(uid)] = Contributor(login, url, datetime.strptime(day, "%Y/%m/%d").date(), sha)
    return state


def render(state):
    lines = [f"Updated on {state.updated}:", "", "<!--", "version: 1"]
    lines.extend(f"head: {branch} {sha}" for branch, sha in sorted(state.heads.items()))
    for uid in sorted(state.unavailable):
        person = state.people[uid]
        lines.append(f"unavailable: {uid} {person.login} {person.day:%Y/%m/%d} {person.sha}")

    lines.extend(["-->", "", *HEADER])
    visible = sorted(state.visible().items(), key=lambda item: (-item[1].day.toordinal(), item[1].sha, item[0]))
    for index, (uid, person) in enumerate(visible):
        lines.append(
            f"| {len(visible) - index} | [@{person.login}]({person.url}) <!-- id:{uid} -->"
            f" | {person.day:%Y/%m/%d} | [{person.sha[:7]}](https://github.com/{REPO}/commit/{person.sha}) |"
        )
    return "\n\n" + "\n".join(lines) + "\n\n"


# --- Manual roster changes ------------------------------------------------


def add(state, heads, commit, login):
    if not re.fullmatch(r"[0-9a-fA-F]{4,40}", commit):
        raise ValueError("Expected a full or abbreviated commit SHA.")
    sha = git("rev-parse", "--verify", f"{commit}^{{commit}}")
    if not git(
        "for-each-ref",
        f"--contains={sha}",
        "--count=1",
        "--format=%(refname)",
        *(f"refs/heads/{name}" for name in heads),
    ):
        raise ValueError(f"Commit outside the official branches: {sha}")

    if login:
        user = api(f"users/{login}")
    else:
        _, uid, _ = next(authors([sha]))
        if uid is None:
            raise ValueError("No account identified from the commit or its PR. Supply --user to credit a login.")
        user = account(uid)
        if user is None:
            raise ValueError(f"Account {uid} is currently unavailable.")

    uid = user["id"]
    state.unavailable.discard(uid)
    if uid in state.people:
        state.people[uid] = replace(state.people[uid], login=user["login"], url=user["html_url"])
    else:
        day = datetime.fromisoformat(git("show", "-s", "--format=%cI", sha)).astimezone(timezone.utc).date()
        state.people[uid] = Contributor(user["login"], user["html_url"], day, sha)


def remove(state, uid, login):
    if login:
        matches = [uid for uid, p in state.people.items() if p.login.casefold() == login.casefold()]
        if len(matches) != 1:
            raise ValueError(
                f"Expected one local match for {login}, found {len(matches)}. Check the table or use --user-id."
            )
        uid = matches[0]
    elif uid not in state.people:
        raise ValueError(f"Unknown contributor ID: {uid}")
    del state.people[uid]
    state.unavailable.discard(uid)


# --- Command-line interface -----------------------------------------------


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="preview without writing the document")
    commands = parser.add_subparsers(dest="command")
    for name, help_text in [
        ("full", "rebuild from all official commits"),
        ("update", "process new commits (default)"),
        ("clean", "refresh visible and unavailable accounts"),
        ("add", "add or restore a contributor from a commit"),
        ("remove", "delete a contributor by local login or ID"),
    ]:
        cmd = commands.add_parser(name, help=help_text)
        cmd.add_argument("--dry-run", action="store_true", default=argparse.SUPPRESS, help="preview without writing")
        if name == "update":
            cmd.add_argument("--clean", action="store_true", help="also refresh all accounts")
        elif name == "add":
            cmd.add_argument("--commit", required=True)
            cmd.add_argument("--user", help="explicitly credit this GitHub login (including a co-author)")
        elif name == "remove":
            group = cmd.add_mutually_exclusive_group(required=True)
            group.add_argument("--user")
            group.add_argument("--user-id", type=int)
    parser.set_defaults(command="update", clean=False)
    return parser.parse_args()


def main():
    args = parse_args()
    command = args.command
    original = DOCUMENT.read_text(encoding="utf-8")
    if original.count(START) != 1 or original.count(END) != 1:
        raise ValueError("Expected one CONTRIBUTORS:START/END block.")
    prefix, rest = original.split(START)
    body, suffix = rest.split(END)
    state = read_state(body)

    before = state.visible()
    old_hidden = state.unavailable.copy()
    old_heads = state.heads

    if command in ("full", "update"):
        collect(state, fetch_heads(), full=command == "full" or not state.heads, clean=args.clean)
    elif not state.heads:
        raise ValueError("Run full to initialize the contributor table first.")
    elif command == "clean":
        check_accounts(state, state.people)
    elif command == "add":
        add(state, fetch_heads(), args.commit, args.user)
    elif command == "remove":
        remove(state, args.user_id, args.user)

    after = state.visible()
    for uid in sorted(before.keys() | after.keys()):
        if uid not in before:
            print(f"+ {after[uid].login} ({uid}) {after[uid].sha[:7]}")
        elif uid not in after:
            print(f"- {before[uid].login} ({uid})")
        elif before[uid] != after[uid]:
            print(f"~ {before[uid].login} {before[uid].sha[:7]} -> {after[uid].login} {after[uid].sha[:7]} ({uid})")
    for uid in sorted(state.unavailable - old_hidden):
        print(f"Currently unavailable: {state.people[uid].login} ({uid})")
    lost_hidden = old_hidden - state.people.keys()
    for uid in sorted(lost_hidden):
        print(f"Removed unavailable contributor: {uid}")
    if old_heads != state.heads:
        changed = [name for name, sha in state.heads.items() if old_heads.get(name) != sha]
        print("Updated scan checkpoint for " + ", ".join(sorted(changed)))

    # Updating only the branch tips leaves the table's displayed date unchanged.
    if before != after or not state.updated:
        state.updated = datetime.now(timezone.utc).strftime("%Y/%m/%d")
    content = prefix + START + render(state) + END + suffix
    if original == content:
        print("No changes.")
        return
    print(f"{len(before)} -> {len(after)} visible contributors.")
    if args.dry_run:
        print("Dry run. Document not written.")
        return

    if before.keys() - after.keys() or lost_hidden:
        if input("Apply removals? [y/N] ").strip().lower() != "y":
            print("Cancelled.")
            return

    temp = DOCUMENT.with_suffix(f".{os.getpid()}.tmp")
    try:
        temp.write_text(content, encoding="utf-8")
        temp.chmod(DOCUMENT.stat().st_mode)
        if DOCUMENT.read_text(encoding="utf-8") != original:
            raise ValueError("contributors.md changed during this run. Run the command again.")
        temp.replace(DOCUMENT)
    finally:
        temp.unlink(missing_ok=True)
    print(f"Updated {DOCUMENT.name}.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError, EOFError) as exc:
        sys.exit(str(exc))
