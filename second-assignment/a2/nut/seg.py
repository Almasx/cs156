"""Find the food and its container in every photo.

Runs GroundingDINO to propose boxes and SAM to turn each box into a mask.
Writes the boxes and masks to a2/nut/masks and a2/nut/data/seg_info.json.
"""
import torch, json, os, numpy as np, cv2, pandas as pd
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection, SamModel, SamProcessor
torch.set_num_threads(6)
gp = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-tiny")
gm = AutoModelForZeroShotObjectDetection.from_pretrained("IDEA-Research/grounding-dino-tiny").eval()
sp = SamProcessor.from_pretrained("facebook/sam-vit-base")
sm = SamModel.from_pretrained("facebook/sam-vit-base").eval()
inv = pd.read_csv("a2/nut/data/inventory.csv")
ids = inv[inv.excl.isna()].id.tolist()
OUT = "a2/nut/masks"; info = {}
if os.path.exists("a2/nut/data/seg_info.json"): info = json.load(open("a2/nut/data/seg_info.json"))

def sam_masks(im, boxes, emb):
    """Turn boxes into masks with SAM.

    Args:
        im: PIL image of the photo.
        boxes: List of [x0, y0, x1, y1] boxes in pixels.
        emb: SAM image embedding of the photo.

    Returns:
        Tuple of the best mask for each box and the best quality score for each box.
    """
    inp = sp(im, input_boxes=[boxes], return_tensors="pt")
    inp.pop("pixel_values")
    with torch.no_grad():
        out = sm(image_embeddings=emb, **inp, multimask_output=True)
    ms = sp.image_processor.post_process_masks(out.pred_masks, inp["original_sizes"], inp["reshaped_input_sizes"])[0].numpy()
    sc = out.iou_scores[0].numpy()
    return [ms[i, sc[i].argmax()] for i in range(len(boxes))], sc.max(1)

for k in ids:
    if k in info: continue
    im = Image.open(f"a2/nut/img/{k}.jpg").convert("RGB")
    inp = gp(images=im, text="food. plate. bowl. tray. pan.", return_tensors="pt")
    with torch.no_grad(): out = gm(**inp)
    r = gp.post_process_grounded_object_detection(out, inp.input_ids, threshold=0.3, text_threshold=0.25, target_sizes=[im.size[::-1]])[0]
    labs = r["text_labels"]; boxes = r["boxes"].tolist(); scores = r["scores"].tolist()
    food = [b for l, b in zip(labs, boxes) if "food" in l]
    cont = [(b, s) for l, b, s in zip(labs, boxes, scores) if "food" not in l]
    H, W = im.size[1], im.size[0]
    with torch.no_grad():
        emb = sm.get_image_embeddings(sp(im, return_tensors="pt")["pixel_values"])
    fm = np.zeros((H, W), bool)
    d = dict(n_food_boxes=len(food), n_cont_boxes=len(cont), food_boxes=food, cont_boxes=[c[0] for c in cont],
             cont_labels=[l for l in labs if "food" not in l], cont_scores=[c[1] for c in cont])
    if food:
        ms, sc = sam_masks(im, food, emb)
        for m in ms:
            if m.mean() < 0.6: fm |= m
        d["sam_iou_food"] = float(np.mean(sc))
    if cont:
        ms, sc = sam_masks(im, [c[0] for c in cont], emb)
        for j, m in enumerate(ms):
            cv2.imwrite(f"{OUT}/{k}_cont{j}.png", m.astype(np.uint8) * 255)
        d["sam_iou_cont"] = [float(x) for x in sc]
    d["food_frac"] = float(fm.mean())
    cv2.imwrite(f"{OUT}/{k}_food.png", fm.astype(np.uint8) * 255)
    info[k] = d
    json.dump(info, open("a2/nut/data/seg_info.json", "w"), indent=1)
    print(k, d["n_food_boxes"], d["n_cont_boxes"], round(d["food_frac"], 3), flush=True)
