# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the 1Cat-LLM project
"""Update the 1Cat-LLM real community contributor wall in README files.

Queries merged pull requests opened directly against ``1CatAI/1Cat-vLLM`` via
the GitHub GraphQL API so upstream ``vllm-project/vllm`` git history is
excluded automatically.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

START_MARKER = "<!-- 1CAT-CONTRIBUTORS:START -->"
END_MARKER = "<!-- 1CAT-CONTRIBUTORS:END -->"
GRAPHQL_URL = "https://api.github.com/graphql"

DEFAULT_EXCLUDED_LOGINS = frozenset(
    {
        "dependabot",
        "dependabot-preview",
        "github-actions",
        "renovate",
        "mergify",
        "pre-commit-ci",
    }
)

MERGED_PRS_QUERY = """
query($owner: String!, $name: String!, $cursor: String) {
  repository(owner: $owner, name: $name) {
    pullRequests(
      states: MERGED
      first: 100
      after: $cursor
      orderBy: {field: CREATED_AT, direction: ASC}
    ) {
      pageInfo {
        hasNextPage
        endCursor
      }
      nodes {
        author {
          __typename
          login
          avatarUrl
          url
        }
      }
    }
  }
}
"""


@dataclass(frozen=True)
class Contributor:
    login: str
    avatar_url: str
    profile_url: str
    merged_prs: int


def _sized_avatar_url(avatar_url: str, size: int = 96) -> str:
    parsed = urllib.parse.urlsplit(avatar_url)
    query = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
    query["s"] = [str(size)]
    new_query = urllib.parse.urlencode(query, doseq=True)
    return urllib.parse.urlunsplit(
        (parsed.scheme, parsed.netloc, parsed.path, new_query, parsed.fragment)
    )


def _graphql_request(
    token: str,
    query: str,
    variables: dict[str, object],
) -> dict[str, object]:
    payload = json.dumps({"query": query, "variables": variables}).encode("utf-8")
    req = urllib.request.Request(
        GRAPHQL_URL,
        data=payload,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "User-Agent": "1Cat-LLM-Contributors-Updater",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"GitHub GraphQL HTTP {exc.code}: {body[:500]}") from exc
    if data.get("errors"):
        raise RuntimeError(f"GitHub GraphQL errors: {data['errors']}")
    return data


def fetch_contributors(
    owner: str,
    repo: str,
    token: str,
    excluded: frozenset[str],
) -> tuple[list[Contributor], int]:
    counts: dict[str, int] = {}
    meta: dict[str, tuple[str, str]] = {}
    total_merged_prs = 0
    cursor: str | None = None

    while True:
        variables: dict[str, object] = {"owner": owner, "name": repo}
        if cursor is not None:
            variables["cursor"] = cursor
        resp = _graphql_request(token, MERGED_PRS_QUERY, variables)
        pr_conn = resp["data"]["repository"]["pullRequests"]  # type: ignore[index]
        for node in pr_conn["nodes"]:
            total_merged_prs += 1
            author = node.get("author")
            if not author:
                continue
            if author.get("__typename") == "Bot":
                continue
            login = author["login"]
            login_lower = login.lower()
            if login_lower.endswith("[bot]") or login_lower in excluded:
                continue
            counts[login] = counts.get(login, 0) + 1
            meta[login] = (author["avatarUrl"], author["url"])
        page_info = pr_conn["pageInfo"]
        if not page_info["hasNextPage"]:
            break
        cursor = page_info["endCursor"]

    contributors = [
        Contributor(
            login=login,
            avatar_url=_sized_avatar_url(meta[login][0], size=96),
            profile_url=meta[login][1],
            merged_prs=count,
        )
        for login, count in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0].lower()))
    ]
    return contributors, total_merged_prs


def render_wall(
    contributors: list[Contributor],
    total_merged_prs: int,
    owner: str,
    repo: str,
    lang: str,
) -> str:
    n = len(contributors)
    repo_slug = f"{owner}/{repo}"
    if lang == "zh":
        summary = (
            f"<b>{n} 位真实社区贡献者</b>（共 <b>{total_merged_prs:,}</b> 个直接合入 "
            f"<code>{repo_slug}</code> 的 PR，已自动排除上游 <code>vLLM</code> 历史提交，"
            "每日自动同步）。"
        )
        details_title = f"查看全部 {n} 位贡献者与合入 PR 统计"
        col_user = "贡献者"
        col_prs = "合入 PR"
    else:
        summary = (
            f"<b>{n} community contributors</b> across <b>{total_merged_prs:,}</b> merged "
            f"PRs directly in <code>{repo_slug}</code> (excluding upstream "
            "<code>vLLM</code> git history; auto-updated daily)."
        )
        details_title = f"View all {n} contributors and merged PR counts"
        col_user = "Contributor"
        col_prs = "Merged PRs"

    avatar_lines: list[str] = []
    for c in contributors:
        esc_login = html.escape(c.login, quote=True)
        esc_avatar = html.escape(c.avatar_url, quote=True)
        esc_url = html.escape(c.profile_url, quote=True)
        if lang == "zh":
            title = f"@{esc_login}（{c.merged_prs} 个合入 PR）"
        else:
            unit = "PR" if c.merged_prs == 1 else "PRs"
            title = f"@{esc_login} ({c.merged_prs} merged {unit})"
        avatar_lines.append(
            f'  <a href="{esc_url}" title="{title}">'
            f'<img src="{esc_avatar}" width="48" height="48" alt="@{esc_login}"></a>'
        )

    # Compact 2-pair (4-column) table inside collapsible <details>.
    table_rows: list[str] = [
        f"| {col_user} | {col_prs} | {col_user} | {col_prs} |",
        "| --- | ---: | --- | ---: |",
    ]
    half = (n + 1) // 2
    for idx in range(half):
        left = contributors[idx]
        left_pr_url = (
            f"https://github.com/{repo_slug}/pulls"
            f"?q=is%3Apr+is%3Amerged+author%3A{urllib.parse.quote(left.login)}"
        )
        left_cell = f"[@{left.login}]({left.profile_url}) | [{left.merged_prs}]({left_pr_url})"
        right_idx = idx + half
        if right_idx < n:
            right = contributors[right_idx]
            right_pr_url = (
                f"https://github.com/{repo_slug}/pulls"
                f"?q=is%3Apr+is%3Amerged+author%3A{urllib.parse.quote(right.login)}"
            )
            right_cell = (
                f"[@{right.login}]({right.profile_url}) | [{right.merged_prs}]({right_pr_url})"
            )
        else:
            right_cell = " | "
        table_rows.append(f"| {left_cell} | {right_cell} |")

    parts = [
        START_MARKER,
        f"<p align=\"center\">{summary}</p>",
        "",
        '<p align="center">',
        *avatar_lines,
        "</p>",
        "",
        "<details>",
        f"<summary><b>{details_title}</b></summary>",
        "",
        *table_rows,
        "",
        "</details>",
        END_MARKER,
    ]
    return "\n".join(parts)


def replace_section(path: Path, rendered: str) -> tuple[bool, str]:
    content = path.read_text(encoding="utf-8")
    start_idx = content.find(START_MARKER)
    end_idx = content.find(END_MARKER)
    if start_idx == -1 or end_idx == -1 or end_idx < start_idx:
        raise ValueError(
            f"Missing {START_MARKER} / {END_MARKER} markers in {path}"
        )
    end_idx += len(END_MARKER)
    updated = content[:start_idx] + rendered + content[end_idx:]
    return updated != content, updated


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Update the 1Cat-LLM real contributor avatar wall in READMEs."
    )
    parser.add_argument(
        "--repo",
        default=os.environ.get("GITHUB_REPOSITORY", "1CatAI/1Cat-vLLM"),
        help="GitHub repository in owner/name format (default: 1CatAI/1Cat-vLLM).",
    )
    parser.add_argument(
        "--readme",
        type=Path,
        default=Path("README.md"),
        help="Path to English README.md.",
    )
    parser.add_argument(
        "--readme-zh",
        type=Path,
        default=Path("README.zh-CN.md"),
        help="Path to Simplified Chinese README.zh-CN.md.",
    )
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        help="Additional GitHub login to exclude (repeatable).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit non-zero if any README would be modified, without writing.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if not token:
        print(
            "Error: set GITHUB_TOKEN or GH_TOKEN to query the GitHub GraphQL API.",
            file=sys.stderr,
        )
        return 2

    if "/" not in args.repo:
        print(f"Error: invalid --repo '{args.repo}', expected owner/name.", file=sys.stderr)
        return 2
    owner, repo = args.repo.split("/", 1)
    excluded = DEFAULT_EXCLUDED_LOGINS | frozenset(x.lower() for x in args.exclude)

    contributors, total_merged_prs = fetch_contributors(owner, repo, token, excluded)
    if not contributors:
        print("Error: no contributors returned from GitHub API.", file=sys.stderr)
        return 1

    targets: list[tuple[Path, str]] = []
    if args.readme.exists():
        targets.append((args.readme, "en"))
    if args.readme_zh.exists():
        targets.append((args.readme_zh, "zh"))
    if not targets:
        print("Error: no README files found to update.", file=sys.stderr)
        return 1

    any_changed = False
    for path, lang in targets:
        rendered = render_wall(contributors, total_merged_prs, owner, repo, lang)
        changed, updated = replace_section(path, rendered)
        if changed:
            any_changed = True
            if not args.check:
                path.write_text(updated, encoding="utf-8")
                print(f"Updated {path} ({len(contributors)} contributors, {total_merged_prs} PRs)")
            else:
                print(f"Out of date: {path}")
        else:
            print(f"Up to date: {path}")

    if args.check and any_changed:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
