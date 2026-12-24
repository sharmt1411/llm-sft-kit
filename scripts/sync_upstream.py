"""Sync upstream sanitized skills (e.g. eval-platform) and package a clean distributable plugin bundle."""

import argparse
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

PLUGIN_ROOT = Path(__file__).resolve().parent.parent

ALLOWED_PLUGIN_KEYS = {
    "name",
    "displayName",
    "version",
    "description",
    "author",
    "homepage",
    "repository",
    "logo",
    "suggestedPrompts",
    "disabled",
}
KEBAB_CASE_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
MD_LINK_RE = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
SKILL_WARN_MAX_LINES = 150
SKILL_WARN_MAX_BYTES = 10 * 1024


def sync_eval_platform_from_file(src_skill: Path, dest_dir: Path) -> None:
    if not src_skill.exists():
        raise FileNotFoundError(f"Source SKILL.md not found: {src_skill}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    # Copy SKILL.md verbatim to preserve byte-for-byte parity with upstream.
    shutil.copy2(src_skill, dest_dir / "SKILL.md")

    # Sync optional sibling directories (references/, scripts/) and prune stale ones
    for sub in ("references", "scripts", "examples", "resources"):
        src_sub = src_skill.parent / sub
        dst_sub = dest_dir / sub
        if src_sub.exists() and src_sub.is_dir():
            if dst_sub.exists():
                shutil.rmtree(dst_sub)
            shutil.copytree(src_sub, dst_sub)
        elif dst_sub.exists():
            shutil.rmtree(dst_sub)
            print(f"[prune] Removed stale {dst_sub} (absent in upstream)")


def sync_eval_platform_from_git(repo_url: str, subpath: str, branch: str | None, dest_dir: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        cmd = ["git", "clone", "--depth", "1"]
        if branch:
            cmd.extend(["--branch", branch])
        cmd.extend([repo_url, tmp])
        subprocess.run(cmd, check=True)
        src_skill = Path(tmp) / subpath
        sync_eval_platform_from_file(src_skill, dest_dir)


def _strip_fenced_code_blocks(text: str) -> str:
    return re.sub(r"```[\s\S]*?```", "", text)


def validate_plugin_bundle(root: Path) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []

    for json_file in ("plugin.json", "mcp_config.json", "hooks.json"):
        p = root / json_file
        if p.exists():
            try:
                parsed = json.loads(p.read_text(encoding="utf-8"))
            except Exception as exc:
                errors.append(f"Invalid JSON in {p}: {exc}")
                continue
            if json_file == "plugin.json":
                if not isinstance(parsed, dict):
                    errors.append("plugin.json root must be a JSON object")
                else:
                    unknown = sorted(set(parsed.keys()) - ALLOWED_PLUGIN_KEYS)
                    if unknown:
                        errors.append(f"Unknown top-level keys in plugin.json: {unknown}")
                    logo_rel = parsed.get("logo")
                    if logo_rel:
                        if not (root / str(logo_rel)).exists():
                            errors.append(f"plugin.json logo target not found: {logo_rel}")
        elif json_file == "plugin.json":
            errors.append("Missing required plugin.json")

    skills_dir = root / "skills"
    if skills_dir.exists():
        for skill_folder in sorted(d for d in skills_dir.iterdir() if d.is_dir()):
            skill_md = skill_folder / "SKILL.md"
            if not skill_md.exists():
                errors.append(f"Missing SKILL.md in {skill_folder}")
                continue
            raw_bytes = skill_md.read_bytes()
            text = raw_bytes.decode("utf-8")
            line_count = len(text.splitlines())
            if line_count > SKILL_WARN_MAX_LINES or len(raw_bytes) > SKILL_WARN_MAX_BYTES:
                warnings.append(
                    f"{skill_md.relative_to(root)} is large ({line_count} lines, {len(raw_bytes)} bytes); "
                    "consider moving details into references/"
                )

            m = re.match(r"^---\r?\n([\s\S]*?)\r?\n---", text)
            if not m:
                errors.append(f"Missing YAML frontmatter in {skill_md}")
                continue
            fm = m.group(1)
            name_m = re.search(r"^name\s*:\s*(.+)$", fm, flags=re.MULTILINE)
            if not name_m or not name_m.group(1).strip().strip("\"'"):
                errors.append(f"Missing `name` in {skill_md}")
            else:
                skill_name = name_m.group(1).strip().strip("\"'")
                if not KEBAB_CASE_RE.match(skill_name):
                    errors.append(f"Skill `name` must be lowercase kebab-case in {skill_md}: `{skill_name}`")
                if skill_name != skill_folder.name:
                    errors.append(
                        f"Skill `name` (`{skill_name}`) does not match folder name (`{skill_folder.name}`) in {skill_md}"
                    )
            if not re.search(r"^description\s*:", fm, flags=re.MULTILINE):
                errors.append(f"Missing `description` in {skill_md}")

            body = _strip_fenced_code_blocks(text[m.end():])
            for raw_target in MD_LINK_RE.findall(body):
                target = raw_target.strip().strip("<>")
                if not target or target.startswith(("http://", "https://", "mailto:", "#", "file://")):
                    continue
                target_path = target.split("#", 1)[0].strip()
                if not target_path:
                    continue
                resolved = (skill_folder / target_path).resolve()
                if not resolved.exists():
                    errors.append(f"Broken relative link `{raw_target}` in {skill_md.relative_to(root)}")

    return errors, warnings


def export_dist(src_root: Path, dist_dir: Path) -> None:
    ignore_names = {".git", "__pycache__", ".pytest_cache", "dist", ".venv"}
    dist_dir.mkdir(parents=True, exist_ok=True)
    expected_rel_paths: set[Path] = set()

    for item in src_root.rglob("*"):
        rel = item.relative_to(src_root)
        if any(part in ignore_names for part in rel.parts) or item.suffix == ".pyc":
            continue
        expected_rel_paths.add(rel)
        target = dist_dir / rel
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, target)

    # Prune stale files no longer in src_root
    for existing in sorted(dist_dir.rglob("*"), reverse=True):
        rel = existing.relative_to(dist_dir)
        if rel not in expected_rel_paths:
            try:
                if existing.is_dir():
                    existing.rmdir()
                else:
                    existing.unlink()
            except OSError:
                pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync upstream skills and package llm-sft-kit.")
    parser.add_argument("--eval-skill-path", type=str, default=None, help="Local path to upstream eval-platform SKILL.md")
    parser.add_argument("--eval-repo-url", type=str, default=None, help="Git URL of upstream eval-platform repository")
    parser.add_argument(
        "--eval-skill-subpath",
        type=str,
        default=".agents/skills/eval-platform/SKILL.md",
        help="Path to SKILL.md inside --eval-repo-url",
    )
    parser.add_argument("--branch", type=str, default=None, help="Optional Git branch or tag")
    parser.add_argument("--dist-dir", type=str, default=None, help="Optional output directory for clean distributable copy")
    args = parser.parse_args()

    eval_dest = PLUGIN_ROOT / "skills" / "eval-platform"
    if args.eval_skill_path:
        sync_eval_platform_from_file(Path(args.eval_skill_path), eval_dest)
        print(f"Synced eval-platform skill from local file: {args.eval_skill_path}")
    elif args.eval_repo_url:
        sync_eval_platform_from_git(args.eval_repo_url, args.eval_skill_subpath, args.branch, eval_dest)
        print(f"Synced eval-platform skill from git: {args.eval_repo_url}")

    errors, warnings = validate_plugin_bundle(PLUGIN_ROOT)
    for warn in warnings:
        print(f"WARNING: {warn}")
    if errors:
        for err in errors:
            print(f"ERROR: {err}")
        return 1

    print("Plugin validation passed.")
    if args.dist_dir:
        dist_path = Path(args.dist_dir)
        export_dist(PLUGIN_ROOT, dist_path)
        print(f"Exported clean distributable plugin to: {dist_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
