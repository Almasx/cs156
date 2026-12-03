"""Small Gemini labeling harness: schema output, thread pool, backoff, disk cache."""
import os, json, time, base64, hashlib, random, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
URL = "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent"
PROMPT_V = "v1"
SYSTEM = ("You are a dietitian estimating the nutrition of a meal from one photo. "
          "Estimate the total for everything edible that is visible and on the plate or in the container, "
          "including oil, sauce and dressing you can reasonably infer. Use the plate, utensils and other objects for scale. "
          "Some images have regions replaced with flat grey; those regions carry no information. Give single best numbers, not ranges.")
ASK = {
    "default": "Estimate the nutrition of the food in this photo.",
    "background": ("The food in this photo has been masked out with flat grey. Using only the setting that is still visible "
                   "(table, container, restaurant or home, utensils, the shape of the masked area), guess the nutrition of the meal that was there."),
}
SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "dish": {"type": "STRING"},
        "components": {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
            "name": {"type": "STRING"}, "mass_g": {"type": "NUMBER"}}, "required": ["name", "mass_g"]}},
        "mass_g": {"type": "NUMBER"}, "kcal": {"type": "NUMBER"}, "protein_g": {"type": "NUMBER"},
        "carbs_g": {"type": "NUMBER"}, "fat_g": {"type": "NUMBER"},
        "is_meal": {"type": "BOOLEAN"}, "fraction_remaining": {"type": "NUMBER"},
        "image_issue": {"type": "STRING", "enum": ["none", "blurry", "dark", "text_overlay", "partially_eaten", "not_food", "other"]},
    },
    "required": ["dish", "components", "mass_g", "kcal", "protein_g", "carbs_g", "fat_g", "is_meal", "fraction_remaining", "image_issue"],
}


def cache_key(model, path, ask, rep):
    """Hash of everything that changes the request."""
    h = hashlib.sha1(open(path, "rb").read()).hexdigest()
    return hashlib.sha1(f"{PROMPT_V}|{model}|{ask}|{rep}|{h}".encode()).hexdigest()


def call(model, path, ask="default", rep=0, tries=8):
    """One cached request. Returns dict with parsed json, usage and latency."""
    f = f"{CACHE}/{cache_key(model, path, ask, rep)}.json"
    if os.path.exists(f):
        return json.load(open(f))
    img = base64.b64encode(open(path, "rb").read()).decode()
    body = {"systemInstruction": {"parts": [{"text": SYSTEM}]},
            "contents": [{"parts": [{"text": ASK[ask]}, {"inline_data": {"mime_type": "image/jpeg", "data": img}}]}],
            "generationConfig": {"responseMimeType": "application/json", "responseSchema": SCHEMA}}
    req = urllib.request.Request(URL.format(model), data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "x-goog-api-key": os.environ["GEMINI_API_KEY"]})
    for i in range(tries):
        t = time.time()
        try:
            out = json.load(urllib.request.urlopen(req, timeout=180))
            txt = "".join(p.get("text", "") for p in out["candidates"][0]["content"]["parts"] if not p.get("thought"))
            res = {"model": model, "path": path, "ask": ask, "rep": rep, "out": json.loads(txt),
                   "usage": out.get("usageMetadata", {}), "latency": time.time() - t}
            json.dump(res, open(f, "w"))
            return res
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 503, 504):
                time.sleep(min(60, 2 ** i + random.random()))
                continue
            raise RuntimeError(f"{e.code} {e.read()[:200]}")
        except (json.JSONDecodeError, KeyError, TimeoutError, urllib.error.URLError):
            time.sleep(2 ** i)
    raise RuntimeError("gave up " + path)


def run_jobs(jobs, workers=8):
    """jobs: list of (model, path, ask, rep). Returns list of results, errors kept as dicts."""
    res = []
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(call, *j): j for j in jobs}
        for fu in as_completed(futs):
            try:
                res.append(fu.result())
            except Exception as e:
                m, p, a, r = futs[fu]
                res.append({"model": m, "path": p, "ask": a, "rep": r, "error": str(e)[:200]})
    return res
