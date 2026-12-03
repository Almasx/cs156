# Nutrition pipeline (CS156 Assignment 2)

The executed notebook is `a2/nutrition_pipeline.ipynb`, and the paper is `a2/paper_nutrition.md`. Every Gemini answer is cached in `a2/nut/cache/`, so the notebook reruns without an API key and without new calls. Run it from the `a2` folder.

Data: 145 hand-selected meal photos, resized to 1024 px and re-encoded so no EXIF or GPS data is kept. The notebook drops 4 that are blurry (Laplacian variance below 40) or half eaten (both Gemini 3 Flash runs report at most 80% left), which leaves 141. Photos whose food cutout failed the manual check (`a2/nut/data/seg_qa_fail.txt`) are left out of the condition and student analyses, which leaves 134.

Scripts, in run order from the repository root (the raw phone export in `raw/` is not included):

1. `a2/nut/prep.py` rotates, resizes and re-encodes the photos and writes `a2/nut/data/inventory.csv`.
2. `a2/nut/seg.py` finds food and container boxes with GroundingDINO and masks them with SAM. `a2/nut/seg_food.py` redoes the food masks with the convex hull solidity rule.
3. `a2/nut/conditions.py` builds the cutout, background and warped versions and `a2/nut/data/conditions.csv`.
4. `a2/nut/run_full.py` and `a2/nut/run_conds.py` call Gemini through `a2/nut/harness.py`. They need `GEMINI_API_KEY` only for answers that are not cached.
5. `a2/nut/embed.py` computes CLIP, DINOv2 and ResNet50 embeddings for each version.

`work/meta.csv` holds the burst groups and `work/labels_v2.csv` the hand labels for setting and container, both used as grouping and controls.

Figure 1 (the pipeline diagram) was drawn by hand in Excalidraw from a Mermaid outline, and is embedded in the notebook as an image, so the notebook has no code that draws it.
