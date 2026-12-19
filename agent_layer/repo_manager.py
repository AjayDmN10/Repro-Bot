"""
agent_layer/repo_manager.py
Manages dynamic target repositories for ReproBot live demos:
1. Built-in demo_app/
2. Any local folder path on disk
3. Public GitHub repository URLs (shallow clone + live issue fetching)
4. Instant custom Python module playground for live viva challenges
"""

import os
import re
import subprocess
from typing import Dict, Any, List, Optional, Tuple
import requests

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DEMO_DIR = os.path.join(BASE_DIR, "demo_app")
WORKSPACES_DIR = os.path.join(BASE_DIR, "workspaces")


def parse_github_url(url: str) -> Optional[Tuple[str, str]]:
    """Extracts (owner, repo) from a GitHub HTTPS URL."""
    match = re.match(
        r"^https?://github\.com/([a-zA-Z0-9_.\-]+)/([a-zA-Z0-9_.\-]+?)(?:\.git|/.*)?$",
        url.strip()
    )
    if not match:
        return None
    return match.group(1), match.group(2)


def connect_local_repo(path: str) -> Dict[str, Any]:
    """Validates and returns metadata for any local Python directory."""
    expanded = os.path.abspath(os.path.expanduser(path.strip()))
    if not os.path.isdir(expanded):
        raise ValueError(f"Directory does not exist: {expanded}")
    is_default = (expanded == os.path.abspath(DEFAULT_DEMO_DIR))
    return {
        "mode": "default" if is_default else "local",
        "label": "demo_app/ (Built-in)" if is_default else f"Local: {os.path.basename(expanded)}/",
        "repo_root": expanded,
        "github_owner": None,
        "github_repo": None,
        "is_custom": not is_default,
    }


def connect_github_repo(url: str) -> Dict[str, Any]:
    """Clones (shallow --depth 1) or updates a public GitHub repository into workspaces/."""
    parsed = parse_github_url(url)
    if not parsed:
        raise ValueError("Please enter a valid GitHub URL like https://github.com/owner/repo")

    owner, repo = parsed
    os.makedirs(WORKSPACES_DIR, exist_ok=True)
    target_dir = os.path.join(WORKSPACES_DIR, f"{owner}__{repo}")
    clone_url = f"https://github.com/{owner}/{repo}.git"

    if os.path.isdir(os.path.join(target_dir, ".git")):
        proc = subprocess.run(
            ["git", "-C", target_dir, "pull", "--ff-only"],
            capture_output=True, text=True, timeout=20
        )
    else:
        proc = subprocess.run(
            ["git", "clone", "--depth", "1", clone_url, target_dir],
            capture_output=True, text=True, timeout=30
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Could not clone repository ({proc.stderr.strip() or 'network/git error'}).")

    return {
        "mode": "github",
        "label": f"GitHub: {owner}/{repo}",
        "repo_root": target_dir,
        "github_owner": owner,
        "github_repo": repo,
        "is_custom": True,
    }


def fetch_github_issues(owner: str, repo: str, limit: int = 6) -> List[Dict[str, Any]]:
    """Fetches recent open issues (excluding pull requests) from GitHub REST API."""
    api_url = f"https://api.github.com/repos/{owner}/{repo}/issues"
    resp = requests.get(
        api_url,
        params={"state": "open", "per_page": limit * 2},
        headers={"Accept": "application/vnd.github+json"},
        timeout=10
    )
    if resp.status_code != 200:
        raise RuntimeError(f"GitHub API returned HTTP {resp.status_code}: {resp.text[:200]}")

    issues = []
    for item in resp.json():
        if "pull_request" in item:
            continue
        issues.append({
            "number": item.get("number"),
            "title": item.get("title", ""),
            "body": item.get("body") or "",
            "user": (item.get("user") or {}).get("login", "unknown"),
            "html_url": item.get("html_url", ""),
        })
        if len(issues) >= limit:
            break
    return issues


def create_custom_live_module(filename: str, code: str) -> Dict[str, Any]:
    """
    Saves a custom Python module into workspaces/live_playground/ so an evaluator
    can write or paste brand-new buggy code on the spot during a live viva demo!
    """
    safe_name = os.path.basename(filename.strip())
    if not safe_name.endswith(".py"):
        safe_name += ".py"
    if not re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*\.py$", safe_name):
        raise ValueError("Filename must be a valid Python identifier (e.g., my_module.py).")

    playground_dir = os.path.join(WORKSPACES_DIR, "live_playground")
    os.makedirs(playground_dir, exist_ok=True)
    init_file = os.path.join(playground_dir, "__init__.py")
    if not os.path.exists(init_file):
        with open(init_file, "w", encoding="utf-8") as f:
            f.write("")

    file_path = os.path.join(playground_dir, safe_name)
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(code)

    return {
        "mode": "playground",
        "label": f"Live Playground ({safe_name})",
        "repo_root": playground_dir,
        "github_owner": None,
        "github_repo": None,
        "is_custom": True,
    }
