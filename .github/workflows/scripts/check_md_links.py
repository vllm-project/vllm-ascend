#!/usr/bin/env python3
"""Extract rendered Markdown links, prepare Lychee input, and reconcile results."""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
from contextlib import suppress
from dataclasses import asdict, dataclass
from html import escape
from html.parser import HTMLParser
from itertools import zip_longest
from pathlib import Path
from urllib.parse import unquote, urlsplit

import httpx
import markdown
import regex as re

MARKDOWN_EXTENSIONS = (
    "admonition",
    "attr_list",
    "def_list",
    "footnotes",
    "md_in_html",
    "tables",
    "pymdownx.details",
    "pymdownx.superfences",
    "pymdownx.tabbed",
)
UNREACHABLE_EXAMPLE_IP = "192.0.0.1"
TEMPLATE_RE = re.compile(r"\$\{|\{\{|[<>]")
USER_AGENT = "Mozilla/5.0 (compatible; vllm-ascend-linkcheck; +https://github.com/vllm-project/vllm-ascend)"

# Exact hostnames only; subdomains must be listed separately.
SKIP_DOMAINS = {
    "deepwiki.com": "Vercel browser challenge blocks automated HTTP checks; verify the page manually.",
}


# Exact URLs only; other pages on these sites are still checked.
SKIP_URLS = {
    "https://www.image-net.org/download.php": "ImageNet service is unstable (HTTP 503/504); verify manually.",
}


@dataclass(frozen=True)
class Settings:
    excludes: tuple[str, ...] = ("docs/source/zh",)


class LinkParser(HTMLParser):
    """Read only clickable/rendered targets; code and comments are not links."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.urls: set[str] = set()
        self.code_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"pre", "code", "script", "style"}:
            self.code_depth += 1
        if self.code_depth:
            return
        key = {"a": "href", "img": "src"}.get(tag)
        value = dict(attrs).get(key)
        if value and value.lower().startswith(("http:", "https:")):
            # Keep malformed targets for an explicit broken-link result.
            with suppress(httpx.InvalidURL, ValueError):
                value = str(httpx.URL(value).copy_with(fragment=None))
            self.urls.add(value)

    def handle_endtag(self, tag):
        if tag in {"pre", "code", "script", "style"} and self.code_depth:
            self.code_depth -= 1

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        self.handle_endtag(tag)


def extract_urls(content: str) -> set[str]:
    parser = LinkParser()
    # These syntax extensions mirror the block/link syntax in mkdocs.yml.
    # Do not execute MkDocs hooks, macros, or custom fence renderers.
    parser.feed(markdown.markdown(content, extensions=MARKDOWN_EXTENSIONS))
    return parser.urls


def collect_links(paths: list[str], settings: Settings) -> dict[str, list[str]]:
    files: set[Path] = set()
    for name in paths:
        path = Path(name)
        if not path.exists():
            raise ValueError(f"input does not exist: {name}")
        files.update(path.rglob("*.md") if path.is_dir() else [path])
    links: dict[str, list[str]] = {}
    for path in sorted(files):
        source = path.as_posix()
        if path.suffix != ".md" or any(f"/{exclude.strip('/')}/" in f"/{source}/" for exclude in settings.excludes):
            continue
        for url in sorted(extract_urls(path.read_text(encoding="utf-8"))):
            links.setdefault(url, []).append(source)
    return dict(sorted(links.items()))


def example_reason(url: str) -> str:
    decoded = unquote(url)
    if TEMPLATE_RE.search(decoded):
        return "template/example URL"
    host = urlsplit(url).hostname
    if host and (host.lower() == "localhost" or host.lower().endswith(".localhost")):
        return "local service example"
    try:
        address = ipaddress.ip_address(host or "")
    except ValueError:
        return ""
    if address.is_private or address.is_loopback or address.is_unspecified or str(address) == UNREACHABLE_EXAMPLE_IP:
        return "local service example"
    return ""


def is_contributor_profile(url: str, sources: list[str]) -> bool:
    # Historical attribution tolerates account renames/deletions, but a reference
    # from any other document must still be checked.
    return bool(re.fullmatch(r"https://github\.com/[^/?#]+/?", url)) and all(
        f"/{source}".endswith("/docs/source/community/contributors.md") for source in sources
    )


REFERENCE_RE = re.compile(r"https://github\.com/vllm-project/vllm-ascend/(?:pull|issues)/([0-9]+)/?")
API_URL = "https://api.github.com/repos/vllm-project/vllm-ascend/issues"
ACCEPTED = frozenset({"passed", "trusted_reference", "skipped", "warning"})


@dataclass
class Link:
    url: str
    sources: list[str]
    status: str = "pending"
    message: str = ""
    verify_reference: bool = False
    code: int | None = None


def reference_number(url: str) -> int | None:
    match = REFERENCE_RE.fullmatch(url)
    return int(match[1]) if match else None


def reference_baseline() -> int:
    headers = {"Accept": "application/vnd.github+json", "User-Agent": USER_AGENT}
    if token := os.environ.get("GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"
    response = httpx.get(
        API_URL,
        params={"state": "all", "sort": "created", "direction": "desc", "per_page": 1},
        headers=headers,
        timeout=20,
    )
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, list) or len(data) != 1 or not isinstance(data[0], dict):
        raise ValueError("GitHub returned no reference baseline")
    number = data[0].get("number")
    if type(number) is not int or number < 1:
        raise ValueError("GitHub returned an invalid reference baseline")
    return number


def classify(urls: dict[str, list[str]]) -> list[Link]:
    links = []
    for url, sources in urls.items():
        link = Link(url, sources)
        links.append(link)
        try:
            reason = SKIP_URLS.get(url) or example_reason(url)
            if not reason:
                reason = SKIP_DOMAINS.get(httpx.URL(url).host.rstrip("."), "")
            if not reason and is_contributor_profile(url, sources):
                reason = "Historical contributor attribution; account renames/deletions are allowed."
            if reason:
                link.status, link.message = "skipped", reason
                continue
            parsed = httpx.URL(url)
            if parsed.scheme not in {"http", "https"} or not parsed.host or parsed.username or parsed.password:
                raise ValueError("expected public HTTP(S) URL without credentials")
            number = reference_number(url)
            if number == 0:
                link.status, link.message = "invalid_reference", "Reference number must be positive"
            elif number is not None:
                link.verify_reference = True
        except (httpx.InvalidURL, ValueError) as exc:
            link.status, link.message = "broken", str(exc)
    return links


def write_json(path: Path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_report(directory: Path, links: list[Link], errors: list[str], baseline: int | None = None) -> int:
    directory.mkdir(parents=True, exist_ok=True)
    write_json(
        directory / "output.json",
        {
            "links": [asdict(link) for link in links],
            "errors": errors,
            "reference_baseline": baseline,
        },
    )
    return int(bool(errors) or any(link.status not in ACCEPTED for link in links))


def input_paths(paths: list[str], files_from: Path | None) -> list[str]:
    if files_from:
        paths = paths + [path for path in json.loads(files_from.read_text()) if Path(path).is_file()]
    elif not paths:
        raise ValueError("provide Markdown paths or --files-from")
    return paths


def interleave_links(links: list[Link]) -> list[str]:
    """Send Lychee one pending URL per host per round, preserving the report order."""
    groups: dict[str, list[str]] = {}
    for link in links:
        if link.status == "pending":
            groups.setdefault(httpx.URL(link.url).host, []).append(link.url)
    return [url for batch in zip_longest(*groups.values()) for url in batch if url is not None]


def prepare(paths: list[str], files_from: Path | None, directory: Path) -> int:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "lychee.json").unlink(missing_ok=True)
    links, errors, baseline = [], [], None
    try:
        links = classify(collect_links(input_paths(paths, files_from), Settings()))
        if any(link.verify_reference for link in links):
            baseline = reference_baseline()
            for link in links:
                if link.verify_reference and reference_number(link.url) <= baseline:
                    link.status = "trusted_reference"
                    link.message = f"Number within baseline {baseline}; existence/type not verified"
                    link.verify_reference = False
    except (OSError, ValueError, httpx.HTTPError) as exc:
        errors.append(str(exc))
    targets = interleave_links(links) if not errors else []
    (directory / "targets.html").write_text(
        "<!doctype html><html><body>\n"
        + "\n".join(f'<a href="{escape(url, quote=True)}">link</a>' for url in targets)
        + "\n</body></html>\n",
        encoding="utf-8",
    )
    write_report(directory, links, errors, baseline)
    if output := os.environ.get("GITHUB_OUTPUT"):
        with open(output, "a", encoding="utf-8") as stream:
            stream.write(f"target_count={len(targets)}\n")
    return int(bool(errors))


def normalized(url: str) -> str:
    parsed = httpx.URL(url)
    # Match Lychee's trailing slash for bare hosts without decoding path separators.
    return str(parsed.copy_with(fragment=None, raw_path=parsed.raw_path))


def merge_results(links: list[Link], report: dict) -> None:
    # Detailed results are necessary: absence from error_map does not mean success.
    if not report["detailed_stats"]:
        raise ValueError("Lychee requires verbose output for per-URL results")
    results = {
        normalized(record["url"]): (category, record["status"])
        for category in ("success_map", "error_map", "timeout_map", "excluded_map")
        for records in report[category].values()
        for record in records
    }
    redirects = {
        normalized(record["origin"]): record["redirects"]
        for records in report["redirect_map"].values()
        for record in records
    }
    for link in links:
        if link.status != "pending":
            continue
        category, status = results.get(normalized(link.url), ("", {"text": "No result in Lychee report"}))
        link.code, link.message = status.get("code"), status["text"]
        link.status = "unverified"
        if category == "success_map" and link.code is not None and 200 <= link.code < 300:
            link.status = "passed"
        elif category == "error_map" and link.code in {404, 410}:
            link.status = "invalid_reference" if link.verify_reference else "broken"
        elif not link.verify_reference and (
            category == "timeout_map" or (category == "error_map" and link.code in {429, 500, 502, 503, 504})
        ):
            link.status = "warning"
        for redirect in redirects.get(normalized(link.url), []):
            parsed = httpx.URL(redirect["url"])
            if (
                parsed.scheme not in {"http", "https"}
                or not parsed.host
                or parsed.username
                or example_reason(str(parsed))
            ):
                link.status, link.message = "broken", "Redirect is not a public HTTP(S) target"
                break
            if reason := SKIP_DOMAINS.get(parsed.host.rstrip(".")):
                if category and not link.verify_reference:
                    link.status, link.message = "skipped", f"Redirect to excluded host: {reason}"
                break


def check_results(directory: Path, exit_code: str, outcome: str) -> int:
    links, errors, baseline = [], [], None
    try:
        prepared = json.loads((directory / "output.json").read_text())
        links = [Link(**value) for value in prepared["links"]]
        errors, baseline = prepared["errors"], prepared["reference_baseline"]
        if not errors and any(link.status == "pending" for link in links):
            # Lychee 0.24.2: 0 = success; 2 = completed with link failures.
            if outcome != "success" or exit_code not in {"0", "2"}:
                errors.append(f"Lychee failed: outcome={outcome}, exit_code={exit_code}")
            merge_results(links, json.loads((directory / "lychee.json").read_text()))
    except (OSError, ValueError, KeyError, TypeError, httpx.InvalidURL) as exc:
        errors.append(str(exc))
    for link in links:
        if link.status == "pending":
            link.status, link.message = "unverified", "Check did not complete"
        if link.status == "warning" or link.status not in ACCEPTED:
            print(f"[{link.status}] {link.url} - {link.message} ({', '.join(link.sources)})")
    for error in errors:
        print(f"[error] {error}")
    return write_report(directory, links, errors, baseline)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*")
    parser.add_argument("--files-from", type=Path)
    parser.add_argument("--report-dir", type=Path, default=Path("docs/_build/linkcheck"))
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--check-results", action="store_true")
    modes.add_argument("--extract-only", action="store_true")
    parser.add_argument("--lychee-exit-code", default="")
    parser.add_argument("--lychee-outcome", default="")
    args = parser.parse_args()
    if args.check_results:
        return check_results(args.report_dir, args.lychee_exit_code, args.lychee_outcome)
    if args.extract_only:
        urls = collect_links(input_paths(args.paths, args.files_from), Settings())
        print(json.dumps(urls, indent=2, ensure_ascii=False))
        return 0
    return prepare(args.paths, args.files_from, args.report_dir)


if __name__ == "__main__":
    raise SystemExit(main())
