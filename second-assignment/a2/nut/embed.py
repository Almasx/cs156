"""Compute frozen image embeddings.

Reads the four versions of every photo (full, cutout, warped, background) and encodes each with CLIP ViT B/32, DINOv2 small and ResNet50.
Writes one array per encoder and version to a2/nut/data/emb_*.npy, with the photo ids in emb_ids.npy.
"""
import torch, timm, open_clip, numpy as np, pandas as pd, torchvision
from PIL import Image
torch.set_num_threads(4)
ids = pd.read_csv("a2/nut/data/conditions.csv").id.tolist()
clip, _, cpre = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai"); clip.eval()
dino = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224).eval()
dcfg = timm.data.resolve_data_config({}, model=dino); dcfg["input_size"] = (3, 224, 224); dpre = timm.data.create_transform(**dcfg)
rn = torchvision.models.resnet50(weights="IMAGENET1K_V2"); rn.fc = torch.nn.Identity(); rn.eval()
rpre = torchvision.models.ResNet50_Weights.IMAGENET1K_V2.transforms()
out = {}
for cond in ["img", "img_cut", "img_warp", "img_bg"]:
    E = {"clip": [], "dino": [], "resnet": []}
    for k in ids:
        try: im = Image.open(f"a2/nut/{cond}/{k}.jpg").convert("RGB")
        except FileNotFoundError: im = Image.new("RGB", (224, 224), (128, 128, 128))
        with torch.no_grad():
            E["clip"].append(clip.encode_image(cpre(im)[None])[0].numpy())
            E["dino"].append(dino(dpre(im)[None])[0].numpy())
            E["resnet"].append(rn(rpre(im)[None])[0].numpy())
    for m, v in E.items(): np.save(f"a2/nut/data/emb_{m}_{cond}.npy", np.array(v))
    print(cond, flush=True)
np.save("a2/nut/data/emb_ids.npy", np.array(ids))
