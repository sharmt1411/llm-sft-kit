"""On-demand Google Drive sync helper powered by rclone.

Reads `project.rclone_remote` from `configs/base.yaml` (or `--remote` / `RCLONE_REMOTE` env)
and enforces safe one-way `rclone copy` rules:
- `push`: uploads code, configs, and processed/eval datasets while excluding `.git/`, `runs/`,
  `data/raw/`, `.env*`, `.agents/`, and caches; records local git commit into `.git_commit`.
- `pull`: downloads lightweight run artifacts (`config.yaml`, `meta.json`, `logs/`,
  `eval_results.json`, `evidence/`, `NOTES.md`) while strictly excluding checkpoints/weights.
- `push-notes`: syncs local post-run `NOTES.md` (and `evidence/`, `experiments.md`, `lessons.md`)
  back to Drive so cloud records stay in sync without touching `runs/` bulk exclusions.
- `pull-best`: explicitly downloads `checkpoints/best` for a single run when needed for delivery.
- `ls-runs` / `log`: inspect remote runs and read `train.log` without Colab running.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

PUSH_EXCLUDES = [
    ".git/**",
    "runs/**",
    "data/raw/**",
    "final_adapter/**",
    "**/__pycache__/**",
    ".venv/**",
    "venv/**",
    ".agents/**",
    "unsloth_compiled_cache/**",
    "node_modules/**",
    ".ipynb_checkpoints/**",
    ".env",
    ".env.*",
    "*.safetensors",
    "*.bin",
    "*.pt",
    "*.pth",
    "*.ckpt",
    "*.pyc",
    "*.pyo",
    "*.log",
    ".DS_Store",
    "Thumbs.db",
    "desktop.ini",
]

PULL_EXCLUDES = [
    "**/checkpoints/**",
    "*.safetensors",
    "*.bin",
    "*.pt",
    "*.pth",
    "*.ckpt",
]


def _load_remote_from_config(config_path: Path) -> str:
    if not config_path.exists():
        return ""
    text = config_path.read_text(encoding="utf-8")
    try:
        import yaml

        data = yaml.safe_load(text) or {}
        return str((data.get("project") or {}).get("rclone_remote") or "").strip()
    except Exception:
        match = re.search(r'^\s*rclone_remote:\s*["\']?([^"\'#\r\n]+)["\']?', text, flags=re.MULTILINE)
        return match.group(1).strip() if match else ""


def _resolve_config_path(project_root: Path, config_arg: str) -> Path:
    cfg = Path(config_arg)
    return cfg if cfg.is_absolute() else (project_root / cfg)


def _resolve_remote(cli_remote: str | None, config_path: Path) -> str:
    remote = (cli_remote or "").strip() or os.environ.get("RCLONE_REMOTE", "").strip() or _load_remote_from_config(config_path)
    remote = remote.rstrip("/")
    if not remote:
        raise SystemExit(
            "Error: `rclone_remote` is not configured. Set `project.rclone_remote` in configs/base.yaml "
            "(e.g. `gdrive:ColabWork/<project_name>`), set RCLONE_REMOTE, or pass --remote."
        )
    if ":" not in remote:
        raise SystemExit(f"Error: invalid rclone remote `{remote}`. Expected format like `gdrive:ColabWork/<project_name>`.")
    remote_name, _, remote_subpath = remote.partition(":")
    if not remote_name.strip() or not remote_subpath.strip("/"):
        raise SystemExit(
            f"Error: refusing bare remote root `{remote}`. A project subfolder is required "
            "(e.g. `gdrive:ColabWork/<project_name>`)."
        )
    return remote


def _require_rclone() -> str:
    binary = shutil.which("rclone")
    if not binary:
        raise SystemExit(
            "Error: `rclone` not found in PATH.\n"
            "Install it first:\n"
            "  - Windows: winget install Rclone.Rclone\n"
            "  - macOS:   brew install rclone\n"
            "  - Linux:   curl https://rclone.org/install.sh | sudo bash\n"
            "Then run `rclone config` to authorize your Google Drive remote."
        )
    return binary


def _normalize_run_dir(run_dir: str) -> str:
    cleaned = run_dir.strip().replace("\\", "/").strip("/")
    if cleaned.startswith("runs/"):
        cleaned = cleaned[len("runs/"):]
    if not cleaned or ".." in cleaned.split("/"):
        raise SystemExit(f"Error: invalid run directory name: `{run_dir}`")
    return cleaned


def _write_git_commit_stamp(project_root: Path) -> None:
    """Persist local git commit into `.git_commit` so Colab meta.json retains traceability without `.git/`."""
    try:
        commit = (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(project_root), stderr=subprocess.DEVNULL)
            .decode("utf-8")
            .strip()
        )
        status = (
            subprocess.check_output(["git", "status", "--porcelain"], cwd=str(project_root), stderr=subprocess.DEVNULL)
            .decode("utf-8")
            .strip()
        )
        stamp = f"{commit}-dirty" if status else commit
        (project_root / ".git_commit").write_text(stamp + "\n", encoding="utf-8")
    except Exception:
        pass


def _run_rclone(cmd: list[str], cwd: Path) -> int:
    print("[rclone]", " ".join(cmd))
    completed = subprocess.run(cmd, cwd=str(cwd))
    return completed.returncode


def cmd_check(args: argparse.Namespace, project_root: Path) -> int:
    rclone = _require_rclone()
    rc = _run_rclone([rclone, "--version"], project_root)
    if rc != 0:
        return rc
    rc = _run_rclone([rclone, "listremotes"], project_root)
    if rc != 0:
        return rc
    cfg_path = _resolve_config_path(project_root, args.config)
    remote = (args.remote or "").strip() or os.environ.get("RCLONE_REMOTE", "").strip() or _load_remote_from_config(cfg_path)
    if remote:
        remote = _resolve_remote(args.remote, cfg_path)
        remote_root = remote.split(":", 1)[0] + ":"
        print(f"Configured remote target: {remote}")
        return _run_rclone([rclone, "about", remote_root], project_root)
    print("Note: project.rclone_remote is currently blank in configs/base.yaml.")
    return 0


def cmd_push(args: argparse.Namespace, project_root: Path) -> int:
    rclone = _require_rclone()
    remote = _resolve_remote(args.remote, _resolve_config_path(project_root, args.config))
    if not args.dry_run:
        _write_git_commit_stamp(project_root)

    cmd = [rclone, "copy", ".", remote, "--transfers", str(args.transfers), "--fast-list"]
    for pattern in PUSH_EXCLUDES:
        cmd.extend(["--exclude", pattern])
    if args.dry_run:
        cmd.append("--dry-run")
    if args.verbose:
        cmd.append("-v")
    return _run_rclone(cmd, project_root)


def cmd_pull(args: argparse.Namespace, project_root: Path) -> int:
    rclone = _require_rclone()
    remote = _resolve_remote(args.remote, _resolve_config_path(project_root, args.config))

    if args.run:
        run_name = _normalize_run_dir(args.run)
        src = f"{remote}/runs/{run_name}"
        dst = str(Path("runs") / run_name)
    else:
        src = f"{remote}/runs"
        dst = "runs"

    cmd = [
        rclone,
        "copy",
        src,
        dst,
        "--max-size",
        args.max_size,
        "--transfers",
        str(args.transfers),
        "--fast-list",
    ]
    if not args.no_update:
        cmd.append("--update")
    for pattern in PULL_EXCLUDES:
        cmd.extend(["--exclude", pattern])
    if args.dry_run:
        cmd.append("--dry-run")
    if args.verbose:
        cmd.append("-v")
    return _run_rclone(cmd, project_root)


def cmd_push_notes(args: argparse.Namespace, project_root: Path) -> int:
    rclone = _require_rclone()
    remote = _resolve_remote(args.remote, _resolve_config_path(project_root, args.config))
    run_name = _normalize_run_dir(args.run)

    notes_path = project_root / "runs" / run_name / "NOTES.md"
    if not notes_path.exists():
        raise SystemExit(f"Error: local NOTES.md not found: {notes_path}")

    rc = 0
    copy_pairs = [
        (notes_path, f"{remote}/runs/{run_name}/NOTES.md"),
    ]
    for root_doc in ("experiments.md", "lessons.md"):
        doc_path = project_root / root_doc
        if doc_path.exists():
            copy_pairs.append((doc_path, f"{remote}/{root_doc}"))

    for local_file, remote_file in copy_pairs:
        cmd = [rclone, "copyto", str(local_file), remote_file]
        if args.dry_run:
            cmd.append("--dry-run")
        if args.verbose:
            cmd.append("-v")
        rc = _run_rclone(cmd, project_root)
        if rc != 0:
            return rc

    evidence_dir = project_root / "runs" / run_name / "evidence"
    if evidence_dir.exists() and any(evidence_dir.iterdir()):
        cmd = [
            rclone,
            "copy",
            str(evidence_dir),
            f"{remote}/runs/{run_name}/evidence",
            "--transfers",
            str(args.transfers),
            "--fast-list",
        ]
        if args.dry_run:
            cmd.append("--dry-run")
        if args.verbose:
            cmd.append("-v")
        rc = _run_rclone(cmd, project_root)
    return rc


def cmd_pull_best(args: argparse.Namespace, project_root: Path) -> int:
    rclone = _require_rclone()
    remote = _resolve_remote(args.remote, _resolve_config_path(project_root, args.config))
    run_name = _normalize_run_dir(args.run)

    src = f"{remote}/runs/{run_name}/checkpoints/best"
    cmd = [rclone, "copy", src, args.dest, "--transfers", str(args.transfers), "--fast-list"]
    if args.dry_run:
        cmd.append("--dry-run")
    if args.verbose:
        cmd.append("-v")
    return _run_rclone(cmd, project_root)


def cmd_ls_runs(args: argparse.Namespace, project_root: Path) -> int:
    rclone = _require_rclone()
    remote = _resolve_remote(args.remote, _resolve_config_path(project_root, args.config))
    return _run_rclone([rclone, "lsd", f"{remote}/runs"], project_root)


def cmd_log(args: argparse.Namespace, project_root: Path) -> int:
    rclone = _require_rclone()
    remote = _resolve_remote(args.remote, _resolve_config_path(project_root, args.config))
    run_name = _normalize_run_dir(args.run)
    remote_log = f"{remote}/runs/{run_name}/logs/train.log"

    if not args.tail:
        return _run_rclone([rclone, "cat", remote_log], project_root)

    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(errors="replace")
        except Exception:
            pass
    proc = subprocess.run(
        [rclone, "cat", remote_log],
        cwd=str(project_root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        return proc.returncode
    lines = proc.stdout.splitlines()
    for line in lines[-args.tail:]:
        print(line)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="On-demand Google Drive sync via rclone for LLM SFT projects.")
    parser.add_argument("--config", type=str, default="configs/base.yaml", help="Path to base.yaml")
    parser.add_argument("--remote", type=str, default=None, help="Override rclone remote (e.g. gdrive:ColabWork/proj)")

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("check", help="Check rclone installation, configured remotes, and connectivity")

    p_push = sub.add_parser("push", help="Push code, configs, and processed/eval datasets to Drive")
    p_push.add_argument("--dry-run", action="store_true", help="Preview files to be uploaded without transferring")
    p_push.add_argument("--transfers", type=int, default=4, help="Parallel transfers (default 4 to avoid Drive 403 limits)")
    p_push.add_argument("-v", "--verbose", action="store_true", help="Verbose rclone output")

    p_pull = sub.add_parser("pull", help="Pull lightweight run artifacts from Drive (excludes checkpoints/weights)")
    p_pull.add_argument("--run", type=str, default=None, help="Optional single run directory name under runs/")
    p_pull.add_argument("--max-size", type=str, default="20M", help="Skip files larger than this size (default 20M)")
    p_pull.add_argument("--no-update", action="store_true", help="Allow overwriting newer local files")
    p_pull.add_argument("--dry-run", action="store_true", help="Preview files to be downloaded without transferring")
    p_pull.add_argument("--transfers", type=int, default=4, help="Parallel transfers (default 4)")
    p_pull.add_argument("-v", "--verbose", action="store_true", help="Verbose rclone output")

    p_notes = sub.add_parser("push-notes", help="Push updated NOTES.md (plus experiments.md/lessons.md/evidence) to Drive")
    p_notes.add_argument("run", type=str, help="Run directory name under runs/ (e.g. YYYY-MM-DD_exp0002_baseline)")
    p_notes.add_argument("--dry-run", action="store_true", help="Preview upload without transferring")
    p_notes.add_argument("--transfers", type=int, default=4, help="Parallel transfers (default 4)")
    p_notes.add_argument("-v", "--verbose", action="store_true", help="Verbose rclone output")

    p_best = sub.add_parser("pull-best", help="Download checkpoints/best for a single run (for final delivery)")
    p_best.add_argument("run", type=str, help="Run directory name under runs/")
    p_best.add_argument("--dest", type=str, default="./final_adapter", help="Local destination folder (default ./final_adapter)")
    p_best.add_argument("--dry-run", action="store_true", help="Preview download without transferring")
    p_best.add_argument("--transfers", type=int, default=4, help="Parallel transfers (default 4)")
    p_best.add_argument("-v", "--verbose", action="store_true", help="Verbose rclone output")

    sub.add_parser("ls-runs", help="List run directories on Drive without Colab running")

    p_log = sub.add_parser("log", help="Read remote logs/train.log directly via rclone cat")
    p_log.add_argument("run", type=str, help="Run directory name under runs/")
    p_log.add_argument("--tail", type=int, default=0, help="Show only the last N lines (0 prints full log)")

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    project_root = Path(__file__).resolve().parent.parent

    dispatch = {
        "check": cmd_check,
        "push": cmd_push,
        "pull": cmd_pull,
        "push-notes": cmd_push_notes,
        "pull-best": cmd_pull_best,
        "ls-runs": cmd_ls_runs,
        "log": cmd_log,
    }
    return dispatch[args.command](args, project_root)


if __name__ == "__main__":
    raise SystemExit(main())
