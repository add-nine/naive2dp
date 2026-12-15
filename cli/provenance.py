"""Identify the generator used for a submission and describe the caller's source."""

import hashlib
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "https://github.com/add-nine/naive2dp"


def fingerprint(root, launcher):
    """Compare installed generator files with a checkout, excluding editable examples."""
    files = {"n2dp": launcher, ".clang-format": root / ".clang-format"}
    for directory in ("cli", "include", "third_party/ac-library/atcoder"):
        for path in (root / directory).rglob("*"):
            if path.is_file() and (
                directory.startswith("third_party") or path.suffix in (".py", ".hpp", ".in")
            ):
                files[path.relative_to(root).as_posix()] = path
    result = hashlib.sha256()
    for name, path in sorted(files.items()):
        result.update(name.encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    return result.hexdigest()


def generator_revision():
    if not (ROOT / ".git").exists():
        stamp = ROOT / "revision.txt"
        if not stamp.is_file():
            return None, False
        parts = stamp.read_text().split()
        if len(parts) != 2 or not re.fullmatch("[a-f0-9]{40}", parts[0]):
            return None, False
        return parts[0], parts[1] == fingerprint(ROOT, ROOT.parents[1] / "bin/n2dp")

    git = ["git", "-C", str(ROOT)]
    head = subprocess.run(
        [*git, "rev-parse", "--verify", "HEAD"], check=False, capture_output=True, text=True
    )
    revision = head.stdout.strip()
    if head.returncode or not re.fullmatch("[a-f0-9]{40}", revision):
        return None, False
    dirty = subprocess.run(
        [
            *git,
            "status",
            "--porcelain",
            "--untracked-files=all",
            "--ignore-submodules=none",
            "--",
            "cli",
            "include",
            "n2dp",
            "third_party",
            ".clang-format",
        ],
        check=False,
        capture_output=True,
    )
    return revision, not dirty.returncode and not dirty.stdout


def record_install(destination):
    # Read HEAD at install time. A checkout may have changed since CMake configuration.
    stamp = destination / "revision.txt"
    stamp.unlink(missing_ok=True)
    revision, clean = generator_revision()
    if clean:
        expected = fingerprint(ROOT, ROOT / "n2dp")
        if expected == fingerprint(destination, destination.parents[1] / "bin/n2dp"):
            stamp.write_text(f"{revision} {expected}\n")


def version_comment(revision):
    return f"// 使用した版 {REPOSITORY}/tree/{revision}"


def annotate(cpp, source, method, revision, *, embedded, function):
    # The native adapter prefixes its output with its own result status. The
    # CLI validates the final translation unit independently and reports it locally.
    if cpp.startswith("// naive2dp:"):
        cpp = cpp.partition("\n")[2]
    lines = cpp.splitlines(keepends=True)
    pos = 0
    while pos < len(lines) and (lines[pos].startswith(("#include", "//")) or not lines[pos].strip()):
        pos += 1
    comments = [f"// 生成元 {REPOSITORY}"]
    if revision:
        comments.append(version_comment(revision))
    comments.append(
        "// naive2dp は、ルールベースのアルゴリズムを用いて DP を導出し、C++ のコードを出力します。"
    )
    if method:
        comments.append(f"// 計算方法 {method}")
    spec = "コメントによる入出力形式と制約の指定、" if embedded else ""
    oracle = "1 回の操作を記述した step 関数" if function == "step" else f"愚直解を記述した {function} 関数"
    comments.append(f"// 導出に用いたコード（{spec}{oracle}）")
    # Show the original file, without the adapter or generated type checks.
    comments.extend(("// " + line).rstrip() for line in source.splitlines())
    comments.append("//")
    return "".join(lines[:pos]).rstrip() + "\n\n" + "\n".join(comments) + "\n\n" + "".join(lines[pos:])


if __name__ == "__main__":
    record_install(Path(sys.argv[1]))
