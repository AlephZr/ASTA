#!/usr/bin/env python3
"""Validate integrity, anonymity, language, and required artifact structure."""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path


REQUIRED = (
    "README.md",
    "DATA.md",
    "LICENSE",
    "requirements.txt",
    "environment.yml",
    "workflow/run_stage.sh",
    "code/collect_proxy_grad.py",
    "code/comp_score_proxy.py",
    "code/filter_data_dual_score.py",
)

TEXT_SUFFIXES = {".py", ".sh", ".md", ".txt", ".yml", ".yaml", ".env", ".json"}
DATA_TEXT_PREFIXES = ("data/",)
ABSOLUTE_PATH_PATTERNS = ("/workspace/", "/home/", "/root/")
CREDENTIAL_PATTERN = re.compile(
    r"(?:api[_-]?key|token|password|secret)\s*[=:]\s*['\"]?[A-Za-z0-9_\-]{12,}",
    flags=re.IGNORECASE,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def has_cjk(text: str) -> bool:
    return any("\u4e00" <= char <= "\u9fff" for char in text)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, nargs="?", default=Path("."))
    args = parser.parse_args()
    root = args.root.resolve()
    errors: list[str] = []

    for relative in REQUIRED:
        if not (root / relative).exists():
            errors.append(f"Missing required file: {relative}")

    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name in {"SHA256SUMS", "SOURCE_ARTIFACTS.json"}:
            continue
        relative = path.relative_to(root).as_posix()
        if relative == "tools/verify_artifact.py":
            continue
        if path.suffix.lower() not in TEXT_SUFFIXES and path.name != "LICENSE":
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        if any(pattern in text for pattern in ABSOLUTE_PATH_PATTERNS):
            errors.append(f"Machine-specific absolute path in {relative}")
        if CREDENTIAL_PATTERN.search(text):
            errors.append(f"Possible credential in {relative}")
        is_data = any(relative.startswith(prefix) for prefix in DATA_TEXT_PREFIXES)
        if has_cjk(text) and not is_data:
            errors.append(f"Non-English CJK text outside data files: {relative}")

    checksum_file = root / "SHA256SUMS"
    if checksum_file.exists():
        for line in checksum_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            expected, relative = line.split("  ", 1)
            target = root / relative
            if not target.exists() or sha256(target) != expected:
                errors.append(f"Checksum mismatch: {relative}")

    if errors:
        raise SystemExit("Artifact validation failed:\n- " + "\n- ".join(errors))
    print("Artifact validation passed.")


if __name__ == "__main__":
    main()
