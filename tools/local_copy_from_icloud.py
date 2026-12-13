#!/usr/bin/env python3
"""
One-off rescue (13 Dec 2026): a working copy of the project OUTSIDE iCloud.

    python tools/local_copy_from_icloud.py          # report only, copies nothing
    python tools/local_copy_from_icloud.py --go     # make / update the copy

1. Copies ~/Desktop/Research -> ~/Research, skipping the large folders the
   ablation never reads (downloaded-test-data/, data/, brca_features.tgz) and
   every file iCloud has EVICTED (0 bytes on disk): reading one of those is
   what timed out the 13 Dec run.
2. Fills each evicted file from ~/Downloads (where icloud.com saves them),
   but only if its size matches the original exactly.
3. Checks every restored *_features.pt loads with torch and has the shape the
   feature manifest records.

The original folder is only read, never changed. Safe to re-run: files already
copied with the right size are skipped.
"""
import argparse
import json
import os
import shutil
import stat
import sys
from pathlib import Path

EXCLUDE_TOP = {"downloaded-test-data", "data", "brca_features.tgz"}
SF_DATALESS = getattr(stat, "SF_DATALESS", 0x40000000)


def evicted(st) -> bool:
    """True when the file's data is only in iCloud."""
    return (st.st_size > 0 and st.st_blocks == 0) or bool(getattr(st, "st_flags", 0) & SF_DATALESS)


def main():
    home = Path.home()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=str(home / "Desktop" / "Research"))
    ap.add_argument("--dst", default=str(home / "Research"))
    ap.add_argument("--downloads", default=str(home / "Downloads"))
    ap.add_argument("--go", action="store_true", help="actually copy (default: report only)")
    a = ap.parse_args()
    src, dst, dl = Path(a.src), Path(a.dst), Path(a.downloads)
    if not (src / "scripts" / "08_evaluate_ablation.py").exists():
        sys.exit(f"{src} does not look like the project folder")
    if dst.resolve() == src.resolve() or src.resolve() in dst.resolve().parents:
        sys.exit("destination must be outside the source folder")

    to_copy, gone, need = [], [], 0          # gone: (relpath, size) evicted to iCloud
    for root, dirs, files in os.walk(src):
        rel_root = Path(root).relative_to(src)
        if rel_root == Path("."):
            dirs[:] = [d for d in dirs if d not in EXCLUDE_TOP]
            files = [f for f in files if f not in EXCLUDE_TOP]
        for f in files:
            p = Path(root) / f
            st = os.lstat(p)
            rel = rel_root / f
            if stat.S_ISLNK(st.st_mode):
                to_copy.append((rel, 0, True)); continue
            if evicted(st):
                gone.append((rel, st.st_size)); continue
            q = dst / rel
            if q.exists() and q.stat().st_size == st.st_size:
                continue                     # already copied
            to_copy.append((rel, st.st_size, False)); need += st.st_size

    done = lambda r, s: (dst / r).exists() and (dst / r).stat().st_size == s   # restored earlier
    in_dl = [(r, s) for r, s in gone if not done(r, s)
             and (dl / r.name).exists() and (dl / r.name).stat().st_size == s]
    bad_dl = [(r, s) for r, s in gone if (dl / r.name).exists() and (dl / r.name).stat().st_size != s]
    need += sum(s for _, s in in_dl)
    free = shutil.disk_usage(home).free

    print(f"source      : {src}")
    print(f"destination : {dst}")
    print(f"to copy     : {len(to_copy)} files, {need / 1e9:.2f} GB   (disk free {free / 1e9:.1f} GB)")
    print(f"in iCloud only: {len(gone)} files ({sum(s for _, s in gone) / 1e9:.2f} GB) — "
          f"{sum(done(r, s) for r, s in gone)} already restored, {len(in_dl)} found in {dl} with the "
          f"right size, {len(bad_dl)} found with the WRONG size")
    if not a.go:
        print("\nReport only. Re-run with --go to copy.")
        return
    if need > free - 5e9:
        sys.exit("not enough free disk space (keeping a 5 GB margin)")

    for i, (rel, size, link) in enumerate(to_copy, 1):
        q = dst / rel
        q.parent.mkdir(parents=True, exist_ok=True)
        if link:
            if q.is_symlink() or q.exists():
                q.unlink()
            os.symlink(os.readlink(src / rel), q)
        else:
            shutil.copy2(src / rel, q)
        if i % 200 == 0:
            print(f"  copied {i}/{len(to_copy)}", flush=True)
    for rel, size in in_dl:
        q = dst / rel
        q.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(dl / rel.name, q)

    # verify the restored feature files
    man = json.loads((dst / "output" / "features" / "feature_manifest.json").read_text())
    shape_of = {Path(e["feature_path"]).name: e.get("shape") for e in man.values()}
    restored = [r for r, _ in in_dl if r.name.endswith("_features.pt")]
    try:
        import torch
        bad = []
        for r in restored:
            t = torch.load(dst / r, map_location="cpu", weights_only=True)
            want = shape_of.get(r.name)
            if want is not None and list(t.shape) != list(want):
                bad.append(f"{r.name}: shape {list(t.shape)} != manifest {want}")
        print(f"\nverified {len(restored) - len(bad)}/{len(restored)} restored feature files load "
              f"with the manifest's shape")
        for b in bad:
            print("  BAD", b)
    except ImportError:
        print("\n(torch not available here: restored files were size-checked only)")

    still = [(r, s) for r, s in gone if not done(r, s)]
    lst = dst / "icloud_still_missing.txt"
    lst.write_text("".join(f"{r}\t{s}\n" for r, s in still))
    feats_missing = [r for r, _ in still if r.name.endswith("_features.pt")]
    print(f"\nstill missing: {len(still)} files ({len(feats_missing)} feature files) -> {lst}")
    print("READY: run the experiment from", dst) if not feats_missing else \
        print("NOT READY: download the files listed above from icloud.com into", dl, "and re-run with --go")


if __name__ == "__main__":
    main()
