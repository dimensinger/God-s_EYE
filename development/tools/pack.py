"""公开候选源码只从允许列表收集，输出可重复的 ZIP 和逐文件 SHA-256。"""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

root = Path(__file__).resolve().parents[1]
dest = root / "dist"
top = [
    ".gitignore", "README.md", "CONTRIBUTING.md", "THIRD_PARTY_NOTICES.txt",
    "package.json", "package-lock.json", "assets.lock.json", "compile.py",
]
suffixes = {".md", ".js", ".ts", ".mjs", ".json", ".h", ".hpp", ".cpp", ".css", ".py"}
items = set(top)
for folder in ["src", "tools", "examples", "test", "docs"]:
    for path in (root / folder).rglob("*"):
        rel = path.relative_to(root)
        if path.is_symlink():
            raise ValueError(f"发现符号链接，已停止 · {rel}")
        if not path.is_file() or rel.parts[:2] == ("src", "generated"):
            continue
        if any(p.startswith(".") or p == "__pycache__" for p in rel.parts):
            continue
        if path.suffix not in suffixes and rel.as_posix() not in {"src/shell.html", "src/logo.png"}:
            raise ValueError(f"未列入公开清单的文件类型 · {rel}")
        items.add(rel.as_posix())

def checked_bytes(key):
    binary = (root / key).read_bytes()
    if key == "src/logo.png":
        if len(binary) > 1_000_000 or not binary.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("项目标志应为 1 MB 以内的 PNG")
        return binary
    source = binary.decode("utf8")
    if len(binary) > 1_000_000 or any(token in source for token in (
        "/" + "Users/", "/" + "Volumes/", "/private" + "/tmp/", "-----BEGIN " + "PRIVATE KEY-----",
        "-----BEGIN " + "OPENSSH PRIVATE KEY-----", "file:" + "///C:/",
    )):
        raise ValueError(f"有待复核的源码或本机路径 · {key}")
    return binary

def add(archive, key, data):
    item = ZipInfo("GodsEYE/" + key, (2026, 12, 14, 0, 0, 0))
    item.create_system = 3
    item.external_attr = 0o100644 << 16
    archive.writestr(item, data, compress_type=ZIP_DEFLATED, compresslevel=9)

dest.mkdir(exist_ok=True)
out = dest / "GodsEYE-source.zip"
tmp = out.with_suffix(".tmp")
lines = []
with ZipFile(tmp, "w") as archive:
    for key in sorted(items):
        data = checked_bytes(key)
        add(archive, key, data)
        lines.append(sha256(data).hexdigest() + "  " + key)
    add(archive, "SOURCE_SHA256.txt", ("\n".join(lines) + "\n").encode())
with ZipFile(tmp) as archive:
    if archive.testzip() is not None:
        raise ValueError("ZIP 完整性检查未通过")
tmp.replace(out)
print(out.name, len(items), "files", out.stat().st_size, sha256(out.read_bytes()).hexdigest())
