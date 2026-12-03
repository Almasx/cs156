"""Prepare the meal photos.

Reads the phone exports listed in work/meta.csv, rotates and resizes them to 1024 px on the long side and re-saves them as JPEG,
which drops EXIF and GPS. Writes the images to a2/nut/img and the photo table with sharpness and brightness to a2/nut/data/inventory.csv.
"""
import csv, os, numpy as np, cv2
from PIL import Image, ImageOps
import pillow_heif
pillow_heif.register_heif_opener()
RAW = "raw/extracted/Almas"
OUT = "a2/nut/img"
meta = {r["file"]: r for r in csv.DictReader(open("work/meta.csv"))}
lab = {r["file"]: r for r in csv.DictReader(open("work/labels_v2.csv"))}
rows = []
for f in sorted(meta):
    if not os.path.exists(os.path.join(RAW, f)): continue  # removed from the input folder
    m = meta[f]
    rec = dict(id=m["id"], file=f, group=m["group"], source=m["source"], is_dup=m["is_dup"],
               time=m["time"], setting=lab.get(f, {}).get("setting", ""), container=lab.get(f, {}).get("container", ""),
               oak_tray=lab.get(f, {}).get("oak_tray", ""), desc=lab.get(f, {}).get("short_description", ""),
               screenshot=lab.get(f, {}).get("is_screenshot_or_download", ""))
    im = ImageOps.exif_transpose(Image.open(os.path.join(RAW, f))).convert("RGB")
    s = 1024 / max(im.size)
    if s < 1: im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    im.save(os.path.join(OUT, m["id"] + ".jpg"), quality=92)  # re-encode drops EXIF incl. GPS
    g = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2GRAY)
    rec.update(w=im.width, h=im.height, lapvar=float(cv2.Laplacian(g, cv2.CV_64F).var()),
               lum=float(g.mean()), excl="")
    rows.append(rec)
keys = sorted({k for r in rows for k in r})
w = csv.DictWriter(open("a2/nut/data/inventory.csv", "w"), fieldnames=keys); w.writeheader(); w.writerows(rows)
print(len(rows), sum(r["excl"] == "" for r in rows))
