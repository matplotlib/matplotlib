#!/usr/bin/env python3
import argparse
import json
import os
import shutil
import stat

PREFIX = "/opt/homebrew"
MARKER = ".brew-delta"
MANIFEST = "/tmp/brew-manifest.json"


def scan(root):
    entries = {}
    for dirpath, dirnames, filenames in os.walk(root):
        for name in dirnames + filenames:
            path = os.path.join(dirpath, name)
            try:
                st = os.lstat(path)
                if stat.S_ISLNK(st.st_mode):
                    entry = ["l", os.readlink(path)]
                elif stat.S_ISDIR(st.st_mode):
                    entry = ["d", st.st_mode]
                else:
                    entry = ["f", st.st_mode, st.st_size, st.st_mtime_ns]
            except FileNotFoundError:
                # File removed while scanning
                continue
            entries[os.path.relpath(path, root)] = entry
    return entries


def copy_entry(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.islink(dst) or os.path.isfile(dst):
        os.remove(dst)
    st = os.lstat(src)
    if stat.S_ISLNK(st.st_mode):
        os.symlink(os.readlink(src), dst)
    elif stat.S_ISDIR(st.st_mode):
        os.makedirs(dst, exist_ok=True)
        shutil.copystat(src, dst, follow_symlinks=False)
    else:
        shutil.copy2(src, dst, follow_symlinks=False)


def stage(rel, out):
    parent = os.path.dirname(rel)
    if parent and not os.path.lexists(os.path.join(out, parent)):
        stage(parent, out)
    copy_entry(os.path.join(PREFIX, rel), os.path.join(out, rel))


def cmd_snapshot(args):
    with open(MANIFEST, "w") as f:
        json.dump(scan(PREFIX), f)


def cmd_diff(args):
    with open(MANIFEST) as f:
        before = json.load(f)
    after = scan(PREFIX)
    changed = sorted(p for p in after if before.get(p) != after[p])
    shutil.rmtree(args.out, ignore_errors=True)
    os.makedirs(os.path.join(args.out, MARKER))
    for rel in changed:
        stage(rel, args.out)
    shutil.copystat(PREFIX, args.out)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("snapshot")
    sub.add_parser("diff").add_argument("out")
    args = parser.parse_args()
    handlers = {
        "snapshot": cmd_snapshot,
        "diff": cmd_diff,
    }
    handlers[args.command](args)


if __name__ == "__main__":
    main()
