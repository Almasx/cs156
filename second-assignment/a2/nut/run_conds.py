"""Label the cutout, background and warped versions with Gemini.

Sends the versions of the photos with a usable cutout to Gemini 3 Flash and Gemini 3.1 Flash Lite through harness.py.
Answers are saved in the disk cache, so rerunning the script makes no new calls.
"""
import sys, os, pandas as pd; sys.path.insert(0, "a2/nut"); import harness as h
c = pd.read_csv("a2/nut/data/conditions.csv")
ids = c[c.warp_status != "seg_fail"].id.tolist()
warp = c[c.warp_status.isin(["ok", "ok_partial"])].id.tolist()
jobs = []
for m, reps in [("gemini-3-flash-preview", (0,)), ("gemini-3.1-flash-lite", (0, 1))]:
    for r in reps:
        jobs += [(m, f"a2/nut/img_cut/{k}.jpg", "default", r) for k in ids]
        jobs += [(m, f"a2/nut/img_bg/{k}.jpg", "background", r) for k in ids]
        jobs += [(m, f"a2/nut/img_warp/{k}.jpg", "default", r) for k in warp]
jobs += [("gemini-3-flash-preview", f"a2/nut/img_cut/{k}.jpg", "default", 1) for k in ids]
print(len(jobs), flush=True)
res = h.run_jobs(jobs, workers=12)
print("errors", sum("error" in r for r in res), [r for r in res if "error" in r][:3])
