"""Label every full photo with Gemini.

Sends each kept photo twice to Gemini 3 Flash and twice to Gemini 3.1 Flash Lite through harness.py.
Answers are saved in the disk cache, so rerunning the script makes no new calls.
"""
import sys, json, pandas as pd; sys.path.insert(0, "a2/nut"); import harness as h
inv = pd.read_csv("a2/nut/data/inventory.csv"); ids = inv[inv.excl.isna()].id.tolist()
jobs = [("gemini-3-flash-preview", f"a2/nut/img/{k}.jpg", "default", r) for k in ids for r in (0, 1)]
jobs += [("gemini-3.1-flash-lite", f"a2/nut/img/{k}.jpg", "default", r) for k in ids for r in (0, 1)]
res = h.run_jobs(jobs, workers=12)
print("errors", sum("error" in r for r in res), [r for r in res if "error" in r][:3])
