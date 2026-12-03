"""Refine the food masks.

Redoes the SAM food masks with the convex hull solidity rule, so a plate rim is not taken for the food.
Writes the new masks to a2/nut/masks and updates the plate checks in a2/nut/data/seg_info.json.
"""
import torch, json, numpy as np, cv2
from PIL import Image
from transformers import SamModel, SamProcessor
torch.set_num_threads(7)
sp = SamProcessor.from_pretrained("facebook/sam-vit-base"); sm = SamModel.from_pretrained("facebook/sam-vit-base").eval()
info = json.load(open("a2/nut/data/seg_info.json"))

def solidity(m):
    """Mask area over its convex hull area; a plate rim (even a broken one) scores low."""
    m8 = m.astype(np.uint8) * 255
    cs, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs: return 0
    hull = cv2.convexHull(np.vstack(cs))
    filled = np.zeros_like(m8); cv2.fillPoly(filled, [hull], 255)
    return m.sum() / max(1, (filled > 0).sum())

for k, d in info.items():
    im = Image.open(f"a2/nut/img/{k}.jpg").convert("RGB")
    H, W = im.size[1], im.size[0]
    fm = np.zeros((H, W), bool); picks = []
    if d["food_boxes"]:
        inp = sp(im, input_boxes=[d["food_boxes"]], return_tensors="pt")
        with torch.no_grad():
            out = sm(**inp, multimask_output=True)
        ms = sp.image_processor.post_process_masks(out.pred_masks, inp["original_sizes"], inp["reshaped_input_sizes"])[0].numpy()
        sc = out.iou_scores[0].numpy()
        for i in range(len(d["food_boxes"])):
            cand = [(sc[i, j], j) for j in range(3) if solidity(ms[i, j]) > 0.6 and ms[i, j].mean() < 0.6]
            if not cand: continue
            s, j = max(cand); fm |= ms[i, j]; picks.append([int(j), float(s), float(solidity(ms[i, j]))])
    d["food_picks"] = picks; d["food_frac"] = float(fm.mean())
    cv2.imwrite(f"a2/nut/masks/{k}_food.png", fm.astype(np.uint8) * 255)
    print(k, picks, round(d["food_frac"], 3), flush=True)
json.dump(info, open("a2/nut/data/seg_info.json", "w"), indent=1)
