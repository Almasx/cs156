"""Build the cutout, background and warped versions of every photo.

Reads the food and container masks, fits the plate ellipse and writes the images to a2/nut/img_cut, img_bg and img_warp
and the table of plate checks to a2/nut/data/conditions.csv.
"""
import json, os, numpy as np, cv2, pandas as pd
GREY = 128

def clean(m, k=7):
    """Close small holes and drop specks under 0.3% of the image."""
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    keep = np.zeros_like(m)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] > 0.003 * m.size: keep[lab == i] = 255
    return keep

def ellipse_warp(cont):
    """Fit an ellipse to the container and return the affine that maps it to a circle."""
    cs, _ = cv2.findContours(cont, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs: return None, {"warp_status": "no_container"}
    c = max(cs, key=cv2.contourArea)
    if len(c) < 20: return None, {"warp_status": "no_container"}
    H, W = cont.shape
    pts = c[:, 0, :]
    border = np.mean((pts[:, 0] <= 2) | (pts[:, 1] <= 2) | (pts[:, 0] >= W - 3) | (pts[:, 1] >= H - 3))
    onb = (pts[:, 0] <= 2) | (pts[:, 1] <= 2) | (pts[:, 0] >= W - 3) | (pts[:, 1] >= H - 3)
    partial = 0.15 < border < 0.5 and (~onb).sum() > 50
    # when the plate runs off the frame, fit only the arc that is inside the image
    fit_pts = pts[~onb] if partial else pts
    (cx, cy), (d1, d2), ang = cv2.fitEllipse(fit_pts.reshape(-1, 1, 2).astype(np.int32))
    a, b = max(d1, d2) / 2, min(d1, d2) / 2
    # direction of the minor axis
    t = np.deg2rad(ang) if d1 < d2 else np.deg2rad(ang + 90)
    u = np.array([np.cos(t), np.sin(t)])
    S = np.eye(2) + (a / b - 1) * np.outer(u, u)
    em = np.zeros_like(cont)
    cv2.ellipse(em, ((cx, cy), (d1, d2), ang), 255, -1)
    # how elliptic the container is: IoU between its mask and the fitted ellipse
    fill = ((em > 0) & (cont > 0)).sum() / max(1, ((em > 0) | (cont > 0)).sum())
    info = {"ratio": b / a, "tilt_deg": float(np.degrees(np.arccos(b / a))), "border_frac": float(border), "ellipse_fill": float(fill)}
    if border >= 0.5 or (border > 0.15 and not partial): info["warp_status"] = "cut_off"
    elif fill < 0.9: info["warp_status"] = "not_elliptic"
    elif b / a < 0.4: info["warp_status"] = "too_oblique"
    else: info["warp_status"] = "ok_partial" if partial else "ok"
    return (S, np.array([cx, cy])), info

def apply_affine(img, S, c, fill=GREY):
    """Warp an image with a linear map around a center and rescale it to 1024 px.

    Args:
        img: Image array of shape (H, W, 3).
        S: 2 by 2 matrix that stretches the plane, for example the ellipse to circle map.
        c: Center of the stretch in pixels.
        fill: Grey value for pixels outside the original image.

    Returns:
        The warped image whose long side is 1024 px.
    """
    H, W = img.shape[:2]
    corners = np.array([[0, 0], [W, 0], [0, H], [W, H]], float)
    wc = (corners - c) @ S.T + c
    lo, hi = wc.min(0), wc.max(0)
    sc = 1024 / max(hi - lo)
    A = sc * S
    off = sc * (c - S @ c) - sc * lo
    M = np.hstack([A, off[:, None]])
    size = tuple(np.ceil(sc * (hi - lo)).astype(int))
    return cv2.warpAffine(img, M, size, flags=cv2.INTER_LINEAR, borderValue=(fill,) * 3)

def fill_holes(m):
    """Fill the holes inside the largest blob of a mask.

    Args:
        m: Binary mask as a uint8 array with values 0 or 255.

    Returns:
        Mask of the same shape with only the largest outer contour filled.
    """
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros_like(m)
    if cs: cv2.drawContours(out, [max(cs, key=cv2.contourArea)], -1, 255, -1)
    return out

def pick_container(k, fm, d):
    """Container whose filled mask holds the most food; the food on top counts as part of it."""
    best, best_s = np.zeros_like(fm), -1
    for j, b in enumerate(d.get("cont_boxes", [])):
        m = clean(cv2.imread(f"a2/nut/masks/{k}_cont{j}.png", 0))
        x0, y0, x1, y1 = [int(round(v)) for v in b]
        boxm = np.zeros_like(fm); boxm[max(0, y0):y1, max(0, x0):x1] = 255
        m = fill_holes(clean(np.maximum(m, fm & boxm), 15))
        cover = ((m > 0) & (fm > 0)).sum() / max(1, (fm > 0).sum())
        sc = cover - 0.2 * (m > 0).mean()
        if sc > best_s: best, best_s = m, sc
    return best

if __name__ == "__main__":
    seg = json.load(open("a2/nut/data/seg_info.json"))
    rows = []
    for k in seg:
        img = cv2.imread(f"a2/nut/img/{k}.jpg")
        fm = clean(cv2.imread(f"a2/nut/masks/{k}_food.png", 0))
        cm = pick_container(k, fm, seg[k])
        r = {"id": k, "food_frac": fm.mean() / 255, "cont_frac": cm.mean() / 255}
        if r["food_frac"] < 0.01:
            r["warp_status"] = "seg_fail"; rows.append(r); continue
        cut = img.copy(); cut[fm == 0] = GREY
        big = cv2.dilate(fm, np.ones((25, 25), np.uint8))
        bg = img.copy(); bg[big > 0] = GREY
        cv2.imwrite(f"a2/nut/img_cut/{k}.jpg", cut, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(f"a2/nut/img_bg/{k}.jpg", bg, [cv2.IMWRITE_JPEG_QUALITY, 92])
        wp, info = ellipse_warp(cm); r.update(info)
        warped = apply_affine(cut, *wp) if (wp is not None and info["warp_status"] in ("ok", "ok_partial")) else cut
        cv2.imwrite(f"a2/nut/img_warp/{k}.jpg", warped, [cv2.IMWRITE_JPEG_QUALITY, 92])
        rows.append(r)
    pd.DataFrame(rows).to_csv("a2/nut/data/conditions.csv", index=False)
    print(pd.DataFrame(rows).warp_status.value_counts())
