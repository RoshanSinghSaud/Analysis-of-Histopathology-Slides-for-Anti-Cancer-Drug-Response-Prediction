#!/usr/bin/env python3
"""
Check, then place, the features rebuilt on RunPod for the 165 slides whose
original feature files were lost from iCloud (pre-registration §10, 2026-12-13).

    python tools/place_rebuilt_features.py           # check only, writes the report
    python tools/place_rebuilt_features.py --go      # check, and place if every check passes

Reads the pod's output from output/features_rebuild/ (its own feature_manifest.json
plus the .pt files). Acceptance criteria, fixed in §10 before the rebuild runs:

  A. all 179 slides of cohort/gdc_manifest_rebuild_2026-12-13.txt came back,
     each feature tensor with EXACTLY the shape the original manifest records
     (same tile count => same tissue mask and the same seeded tile sample);
  B. the pod's provenance equals the original: device cuda, fp16, 4,000-tile
     cap, seed 42, no stain normalisation;
  C. on the 14 control slides (originals still on disk) the mean per-tile
     cosine similarity, rebuilt vs original, is at least 0.999.

Nothing is placed unless A, B and C all pass. An original file is never
overwritten. The report goes to output/eval/feature_rebuild_2026-12-13.json.
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
MIN_MEAN_COS = 0.999


def local_ok(p: Path) -> bool:
    if not p.exists():
        return False
    st = os.stat(p)
    return not (st.st_size > 0 and st.st_blocks == 0)      # not an iCloud placeholder


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--staging", default=str(ROOT / "output" / "features_rebuild"))
    ap.add_argument("--go", action="store_true")
    a = ap.parse_args()
    stg = Path(a.staging)
    out = ROOT / "output" / "eval" / "feature_rebuild_2026-12-13.json"
    if out.exists():
        prev = json.loads(out.read_text())
        if prev.get("passed") and prev.get("placed"):
            print(f"Already placed on {prev['date']} ({len(prev['placed'])} files). "
                  f"Report kept unchanged: {out.relative_to(ROOT)}")
            return

    orig = json.loads((ROOT / "output" / "features" / "feature_manifest.json").read_text())
    pod = json.loads((stg / "feature_manifest.json").read_text())
    rows = (ROOT / "cohort" / "gdc_manifest_rebuild_2026-12-13.txt").read_text().splitlines()[1:]
    slides = [r.split("\t")[1][:-4] for r in rows if r.strip()]
    assert len(slides) == 179, len(slides)

    rep = {"date": time.strftime("%Y-%m-%d %H:%M"), "torch": torch.__version__,
           "staging": str(stg), "criteria": {"min_mean_cosine_controls": MIN_MEAN_COS},
           "missing_rebuilt": [], "controls": {}, "failures": []}
    fail = rep["failures"].append
    to_place = []

    for sid in slides:
        o = orig.get(sid)
        if o is None:
            fail(f"{sid}: not in the original manifest"); continue
        p = pod.get(sid)
        if p is None or p.get("status") != "done":
            fail(f"{sid}: not done on the pod"); continue
        prov_o = (o["device"], o["fp16"], o["max_tiles"], o["seed"], o.get("stain_norm"))
        prov_p = (p["device"], p["fp16"], p["max_tiles"], p["seed"], p.get("stain_norm"))
        if prov_p != prov_o:
            fail(f"{sid}: provenance {prov_p} != original {prov_o}")       # criterion B
        f_name = Path(o["feature_path"]).name
        c_name = Path(o["coords_path"]).name
        f_new, c_new = stg / f_name, stg / c_name
        if not f_new.exists() or not c_new.exists():
            fail(f"{sid}: rebuilt file missing in staging"); continue
        t_new = torch.load(f_new, map_location="cpu", weights_only=True)
        if list(t_new.shape) != list(o["shape"]):
            fail(f"{sid}: shape {list(t_new.shape)} != original {o['shape']}")   # criterion A
            continue
        f_loc, c_loc = ROOT / o["feature_path"], ROOT / o["coords_path"]
        if local_ok(f_loc):                                    # a CONTROL: compare
            t_old = torch.load(f_loc, map_location="cpu", weights_only=True).float()
            t = t_new.float()
            cos = torch.nn.functional.cosine_similarity(t, t_old, dim=1)
            rep["controls"][sid] = {
                "n_tiles": int(t.shape[0]),
                "mean_cosine": float(cos.mean()), "min_cosine": float(cos.min()),
                "frac_tiles_cosine_ge_0.999": float((cos >= 0.999).float().mean()),
                "max_abs_diff": float((t - t_old).abs().max()),
                "mean_abs_diff": float((t - t_old).abs().mean()),
                "bit_identical": bool(torch.equal(t_new, torch.load(f_loc, map_location="cpu", weights_only=True)))}
            if not local_ok(c_loc):
                to_place.append((c_new, c_loc))               # restores its coords
        else:                                                  # one of the 165
            rep["missing_rebuilt"].append(sid)
            to_place += [(f_new, f_loc)] + ([] if local_ok(c_loc) else [(c_new, c_loc)])

    ctrl = rep["controls"]
    if len(ctrl) != 14:
        fail(f"expected 14 control slides, compared {len(ctrl)}")
    if len(rep["missing_rebuilt"]) != 165:
        fail(f"expected 165 rebuilt missing slides, got {len(rep['missing_rebuilt'])}")
    for sid, c in ctrl.items():
        if c["mean_cosine"] < MIN_MEAN_COS:
            fail(f"{sid}: control mean cosine {c['mean_cosine']:.5f} < {MIN_MEAN_COS}")   # criterion C

    if ctrl:
        mc = [c["mean_cosine"] for c in ctrl.values()]
        rep["control_summary"] = {"n": len(mc), "mean_cosine_min": min(mc), "mean_cosine_mean": sum(mc) / len(mc),
                                  "n_bit_identical": sum(c["bit_identical"] for c in ctrl.values()),
                                  "max_abs_diff_max": max(c["max_abs_diff"] for c in ctrl.values())}
    rep["passed"] = not rep["failures"]

    placed = []
    if a.go and rep["passed"]:
        for src, dst in to_place:
            if dst.exists() and local_ok(dst):
                sys.exit(f"refusing to overwrite an existing original: {dst}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            placed.append(str(dst.relative_to(ROOT)))
        # every feature file the manifest names must now be on disk
        absent = [e["feature_path"] for e in orig.values() if not local_ok(ROOT / e["feature_path"])]
        rep["after_placement_missing_features"] = len(absent)
    rep["placed"] = placed

    out.write_text(json.dumps(rep, indent=1))
    print(f"rebuilt missing slides : {len(rep['missing_rebuilt'])} / 165")
    if ctrl:
        s = rep["control_summary"]
        print(f"controls               : {s['n']} / 14, mean cosine min {s['mean_cosine_min']:.6f}, "
              f"bit-identical {s['n_bit_identical']}, max |diff| {s['max_abs_diff_max']:.4g}")
    for f in rep["failures"][:20]:
        print("  FAIL", f)
    print("ALL CHECKS PASSED" if rep["passed"] else f"{len(rep['failures'])} CHECK(S) FAILED — nothing placed")
    if a.go and rep["passed"]:
        print(f"placed {len(placed)} files; feature files still missing: {rep['after_placement_missing_features']}")
    elif rep["passed"]:
        print("Check only. Re-run with --go to place the files.")
    print(f"report -> {out.relative_to(ROOT)}")
    sys.exit(0 if rep["passed"] else 1)


if __name__ == "__main__":
    main()
