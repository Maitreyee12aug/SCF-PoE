"""
dd.py (FORMAT-MATCHED) — models, data loading, training and evaluation for the final pipeline.
Imports the pure-numpy parts (splits, metrics, conformal, significance) from ddstats.

Every experiment is identified by (method, condition, seed). Results are written to
  final/runs/<method>__<cond>__s<seed>.json      (metrics per test set)
  final/preds/<method>__<cond>__s<seed>__<test>.npz  (per-sample probabilities)
and a finished run is never repeated. Checkpoints of NEW runs are not saved to disk
(Drive space): the best epoch is kept in memory, evaluated, then discarded.
"""
import copy, gc, glob, io, json, math, os, random, time
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFilter

from ddstats import (build_all_pairs, build_splits, compute_metrics, EXPECTED_SIZES)

# ════════════════════════════════════════════════════════════════════════════
# Paths and hyper-parameters (identical to the runs behind the checkpoints)
# ════════════════════════════════════════════════════════════════════════════
ROOT  = "/content/drive/MyDrive/DisasterDetect"
FINAL = f"{ROOT}/final_fm"          # FORMAT-MATCHED results
FINAL_ORIGINAL = f"{ROOT}/final"    # original-format results (shortcut table)
CK    = f"{ROOT}/checkpoints"
P = {
    "records":      f"{ROOT}/cache/sare_features/large_scale_features.npz",
    "samples":      f"{ROOT}/cache/synthetic_images/large_scale_samples.json",
    "fakes":        f"{ROOT}/cache/synthetic_images/detector_train_fakes_224",
    "sdxl_results": f"{ROOT}/cache/synthetic_images/sdxl_results.json",
    "distilsare":   f"{CK}/distilsare_disaster_best.pt",
    "w_sweep":      f"{ROOT}/results/w_grid_search.json",
    "runs":   f"{FINAL}/runs",   "preds":    f"{FINAL}/preds",
    "tables": f"{FINAL}/tables", "figures":  f"{FINAL}/figures",
    "features": f"{FINAL}/features",
}
for k in ("runs", "preds", "tables", "figures", "features"):
    os.makedirs(P[k], exist_ok=True)

SEEDS = [8925, 65457, 77395]
CONDITIONS = ["main", "cross_event", "cross_generator"]
HP = dict(batch=64, epochs=15, patience=4, lr_enc=2e-5, lr_head=5e-4,
          wd=0.01, warmup=2, clip=1.0, w=0.30, workers=2, eval_batch=128,
          amp=True)
JPEG_Q = 90               # quality the synthetic images were stored at
USE_OLD_CHECKPOINTS = False
_CACHE = None             # set by ImageCache; used by the CLIP baselines
VIT_NAME, ROBERTA_NAME = "google/vit-base-patch16-224-in21k", "roberta-base"
CLIP_TXT_NAME = "openai/clip-vit-base-patch32"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
STD  = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)

# Methods: what each experiment trains. "full" is loaded from the existing checkpoints.
METHODS = {
    "full":     dict(kind="detector", use_sare=True,  use_text=True,  fusion="poe"),
    "no_sare":  dict(kind="detector", use_sare=False, use_text=True,  fusion="poe"),
    "vit_only": dict(kind="detector", use_sare=False, use_text=False, fusion="poe"),
    "no_text":  dict(kind="detector", use_sare=True,  use_text=False, fusion="poe"),
    "concat":   dict(kind="detector", use_sare=True,  use_text=True,  fusion="concat"),
    "resnet50": dict(kind="resnet"),
}


def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def _from_pretrained(cls, name, half=False, **kw):
    if half:
        try:
            return cls.from_pretrained(name, dtype=torch.float16, **kw)
        except TypeError:
            return cls.from_pretrained(name, torch_dtype=torch.float16, **kw)
    return cls.from_pretrained(name, **kw)


# ════════════════════════════════════════════════════════════════════════════
# Data: pairs, splits, image cache, caption store
# ════════════════════════════════════════════════════════════════════════════
def load_data():
    records = list(np.load(P["records"], allow_pickle=True)["records"])
    with open(P["samples"]) as f:
        samples = json.load(f)
    with open(P["sdxl_results"]) as f:
        sdxl_results = json.load(f)
    all_pairs = build_all_pairs(records, samples, P["fakes"])
    S = build_splits(all_pairs, sdxl_results)
    return records, all_pairs, S


def check_expected_sizes(S):
    ok = True
    for cond, exp in EXPECTED_SIZES.items():
        got = {"train": len(S[cond]["train"]), "val": len(S[cond]["val"])}
        got.update({t: len(v) for t, v in S[cond]["tests"].items() if t != "id"})
        for k, v in exp.items():
            flag = "OK " if got.get(k) == v else "MISMATCH"
            ok &= got.get(k) == v
            print(f"  {flag} {cond:16s} {k:9s} expected {v:6d}  got {got.get(k)}")
    return ok


def _load224(path):
    """Format-matched loading. Synthetic images are already stored as 224x224 JPEG
    (quality 90) and are decoded as stored. Every other image is resized to 224x224
    with LANCZOS and JPEG-encoded ONCE at the same quality, so real and synthetic
    images carry identical compression traces. Returns (array, was_stored_as_is)."""
    with Image.open(path) as im:
        stored = im.format == "JPEG" and im.size == (224, 224)
        im = im.convert("RGB")
        if stored:
            return np.asarray(im, dtype=np.uint8), True
        im = im.resize((224, 224), Image.Resampling.LANCZOS)
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=JPEG_Q); buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8), False


class ImageCache:
    """All images resized once to 224x224 (LANCZOS, exactly as the original
    transform) and stored as a uint8 memory-map on local disk."""
    def __init__(self, paths, base="/content/img224_fm"):
        global _CACHE
        self.paths = sorted(set(paths))
        self.index = {p: i for i, p in enumerate(self.paths)}
        data, meta = base + ".npy", base + ".json"
        if os.path.exists(data) and os.path.exists(meta):
            with open(meta) as f:
                if json.load(f) == self.paths:
                    self.arr = np.load(data, mmap_mode="r")
                    print(f"Image cache loaded: {len(self.paths)} images (format-matched)")
                    _CACHE = self
                    return
        t = time.time()
        print(f"Building image cache for {len(self.paths)} images...")
        arr = np.lib.format.open_memmap(data, mode="w+", dtype=np.uint8,
                                        shape=(len(self.paths), 224, 224, 3))
        n_stored = 0
        with Pool(max(os.cpu_count(), 2)) as pool:
            for i, (a, st) in enumerate(pool.imap(_load224, self.paths, chunksize=32)):
                arr[i] = a; n_stored += st
                if (i + 1) % 3000 == 0:
                    print(f"  {i+1}/{len(self.paths)}  ({time.time()-t:.0f}s)")
        arr.flush(); del arr
        with open(meta, "w") as f:
            json.dump(self.paths, f)
        self.arr = np.load(data, mmap_mode="r")
        _CACHE = self
        print(f"Image cache built in {(time.time()-t)/60:.1f} min: {n_stored} images "
              f"used as stored (224 JPEG), {len(self.paths)-n_stored} resized + "
              f"JPEG-encoded at quality {JPEG_Q}")


@torch.no_grad()
def clip_text_features(captions, name=CLIP_TXT_NAME, bs=256):
    """L2-normalised CLIP ViT-B/32 text embeddings (the DistilSARE text input)."""
    from transformers import CLIPModel, CLIPTokenizer
    tok = CLIPTokenizer.from_pretrained(name)
    model = _from_pretrained(CLIPModel, name, half=True).to(DEVICE).eval()
    out = []
    for i in range(0, len(captions), bs):
        t = tok(captions[i:i+bs], padding=True, truncation=True, max_length=77,
                return_tensors="pt").to(DEVICE)
        o = model.text_model(**t)
        out.append(F.normalize(model.text_projection(o.pooler_output).float(), dim=-1).cpu())
    del model; torch.cuda.empty_cache()
    return torch.cat(out)


class Store:
    """Images (cache) + per-caption RoBERTa tokens + per-caption CLIP text features."""
    def __init__(self, pair_lists):
        from transformers import AutoTokenizer
        pairs = [p for lst in pair_lists for p in lst]
        self.cache = ImageCache([p["image_path"] for p in pairs])
        self.captions = sorted({p["caption"] for p in pairs})
        self.cidx = {c: i for i, c in enumerate(self.captions)}
        tok = AutoTokenizer.from_pretrained(ROBERTA_NAME)
        enc = tok(self.captions, max_length=128, padding="max_length",
                  truncation=True, return_tensors="pt")
        self.ids, self.mask = enc["input_ids"], enc["attention_mask"]
        self.clipf = clip_text_features(self.captions)
        print(f"Store ready: {len(self.cache.paths)} images, {len(self.captions)} captions")


class BlurJPEG:
    """Wang et al. (2020) training augmentation: flip, blur σ~U[0,3] (p=0.5),
    JPEG quality~U[30,100] (p=0.5). Used only for the ResNet-50 baseline."""
    def __call__(self, a):
        img = Image.fromarray(a)
        if random.random() < 0.5:
            img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if random.random() < 0.5:
            s = random.uniform(0, 3)
            if s > 0.1:
                img = img.filter(ImageFilter.GaussianBlur(radius=s))
        if random.random() < 0.5:
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=random.randint(30, 100))
            buf.seek(0)
            img = Image.open(buf).convert("RGB")
        return np.asarray(img, dtype=np.uint8)


class PairDS(torch.utils.data.Dataset):
    def __init__(self, pairs, store, aug=None):
        self.store, self.aug = store, aug
        self.ii = np.array([store.cache.index[p["image_path"]] for p in pairs])
        self.ci = np.array([store.cidx[p["caption"]] for p in pairs])
        self.y = np.array([p["label"] for p in pairs])

    def __len__(self):
        return len(self.y)

    def __getitem__(self, k):
        a = np.array(self.store.cache.arr[self.ii[k]])
        if self.aug is not None:
            a = self.aug(a)
        return torch.from_numpy(a), int(self.ci[k]), int(self.y[k])


def _worker_init(wid):
    s = torch.initial_seed() % 2**32
    random.seed(s); np.random.seed(s)


def make_loader(pairs, store, shuffle, bs, drop_last=False, aug=None, seed=0):
    g = torch.Generator(); g.manual_seed(seed)
    return torch.utils.data.DataLoader(
        PairDS(pairs, store, aug), batch_size=bs, shuffle=shuffle, drop_last=drop_last,
        num_workers=HP["workers"], pin_memory=True, generator=g,
        worker_init_fn=_worker_init, persistent_workers=False)


def to_device(batch, store):
    imgs, ci, y = batch
    x = imgs.to(DEVICE, non_blocking=True).permute(0, 3, 1, 2).float().div_(255)
    return {"pix": (x - MEAN) / STD,
            "ids": store.ids[ci].to(DEVICE), "mask": store.mask[ci].to(DEVICE),
            "clip_txt": store.clipf[ci].to(DEVICE), "y": y.to(DEVICE)}


# ════════════════════════════════════════════════════════════════════════════
# Models (attribute names match the existing checkpoints exactly)
# ════════════════════════════════════════════════════════════════════════════
def _blocks(model):
    for path in ("encoder.layer", "encoder.layers", "layers"):
        obj, ok = model, True
        for a in path.split("."):
            if not hasattr(obj, a):
                ok = False; break
            obj = getattr(obj, a)
        if ok and isinstance(obj, nn.ModuleList):
            return obj
    raise AttributeError("could not locate transformer blocks")


def _freeze(m, flag=False):
    for p in m.parameters():
        p.requires_grad = flag


def _proj(i, o=256, d=0.2):
    return nn.Sequential(nn.Linear(i, o), nn.LayerNorm(o), nn.ReLU(), nn.Dropout(d))


class ImageEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import ViTModel
        self.vit = ViTModel.from_pretrained(VIT_NAME)
        _freeze(self.vit)
        for blk in list(_blocks(self.vit))[-2:]:
            _freeze(blk, True)
        if getattr(self.vit, "layernorm", None) is not None:
            _freeze(self.vit.layernorm, True)
        self.proj = _proj(self.vit.config.hidden_size)

    def forward(self, x):
        return self.proj(self.vit(pixel_values=x).last_hidden_state[:, 0, :])


class TextEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import RobertaModel
        self.roberta = RobertaModel.from_pretrained(ROBERTA_NAME, add_pooling_layer=False)
        _freeze(self.roberta)
        for blk in list(_blocks(self.roberta))[-4:]:
            _freeze(blk, True)
        self.proj = _proj(self.roberta.config.hidden_size)

    def forward(self, ids, mask):
        return self.proj(self.roberta(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0, :])


class DistilSARE(nn.Module):
    def __init__(self, out_dim=256):
        super().__init__()
        import timm
        self.backbone = timm.create_model("efficientnet_b0", pretrained=False, num_classes=0)
        self.img_proj = nn.Sequential(nn.Linear(self.backbone.num_features, 256), nn.ReLU())
        self.txt_proj = nn.Sequential(nn.Linear(512, 256), nn.ReLU())
        self.out_proj = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, out_dim))

    def forward(self, pix, clip_txt):
        return self.out_proj(self.img_proj(self.backbone(pix)) + self.txt_proj(clip_txt))


def load_distilsare():
    ck = torch.load(P["distilsare"], map_location="cpu", weights_only=False)
    student = DistilSARE(); student.load_state_dict(ck["student"])
    tproj = nn.Linear(512, 256); tproj.load_state_dict(ck["teacher_proj"])
    for m in (student, tproj):
        m.eval(); _freeze(m)
    return student, tproj, ck.get("fidelity")


class Detector(nn.Module):
    """use_sare / use_text / fusion ('poe' or 'concat') select the variant.
    The full model (True, True, 'poe') has the same parameter names as the
    original DisasterDetector, so the existing checkpoints load directly."""
    def __init__(self, distil=None, use_sare=True, use_text=True, fusion="poe", w=0.30):
        super().__init__()
        self.use_sare, self.use_text, self.fusion = use_sare, use_text, fusion
        self.dual_encoder = nn.Module()
        self.dual_encoder.image_encoder = ImageEncoder()
        if use_text:
            self.dual_encoder.text_encoder = TextEncoder()
        if use_sare:
            student, tproj = copy.deepcopy(distil[0]), copy.deepcopy(distil[1])
            _freeze(student); _freeze(tproj)
            self.distil_sare, self.teacher_proj = student, tproj
        self.sare_fuse = _proj(512 if use_sare else 256)
        if fusion == "concat":
            self.concat_head = nn.Sequential(nn.Linear(512, 128), nn.ReLU(), nn.Linear(128, 2))
        else:
            self.img_classifier = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 2))
            if use_text:
                self.txt_classifier = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 2))
        self.register_buffer("w", torch.tensor(float(w)))

    def forward(self, b):
        z = self.dual_encoder.image_encoder(b["pix"])
        if self.use_sare:
            z = self.sare_fuse(torch.cat([z, self.distil_sare(b["pix"], b["clip_txt"])], -1))
        else:
            z = self.sare_fuse(z)
        out = {}
        zt = self.dual_encoder.text_encoder(b["ids"], b["mask"]) if self.use_text else None
        if self.fusion == "concat":
            out["probs"] = F.softmax(self.concat_head(torch.cat([z, zt], -1)), -1)
            return out
        li = self.img_classifier(z); out["logits_img"] = li
        if self.use_text:
            lt = self.txt_classifier(zt); out["logits_txt"] = lt
            logp = self.w * F.log_softmax(li, -1) + (1 - self.w) * F.log_softmax(lt, -1)
            out["probs"] = F.softmax(logp, -1)
        else:
            out["probs"] = F.softmax(li, -1)
        return out


class ResNetBaseline(nn.Module):
    """CNNDetection-style baseline (Wang et al., 2020): ImageNet ResNet-50, fully
    fine-tuned for real/fake with blur+JPEG augmentation."""
    def __init__(self):
        super().__init__()
        import timm
        self.net = timm.create_model("resnet50", pretrained=True, num_classes=2)

    def forward(self, b):
        return {"probs": F.softmax(self.net(b["pix"]), -1)}


def make_model(method, distil):
    spec = METHODS[method]
    if spec["kind"] == "resnet":
        return ResNetBaseline()
    return Detector(distil, spec["use_sare"], spec["use_text"], spec["fusion"], HP["w"])


def load_full(cond, seed, distil):
    model = Detector(distil, True, True, "poe", HP["w"])
    sd = torch.load(f"{CK}/detector_{cond}_seed{seed}_best.pt",
                    map_location="cpu", weights_only=False)["model"]
    res = model.load_state_dict(sd, strict=False)
    miss = [k for k in res.missing_keys if "pooler" not in k]
    unexp = [k for k in res.unexpected_keys if "pooler" not in k]
    if miss or unexp:
        raise RuntimeError(f"Checkpoint mismatch. missing={miss[:5]} unexpected={unexp[:5]}")
    return model


def count_params(model):
    tot = sum(p.numel() for p in model.parameters())
    tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return tot, tr


# ════════════════════════════════════════════════════════════════════════════
# Training and prediction
# ════════════════════════════════════════════════════════════════════════════
def make_optimizer(model, kind):
    params = [p for p in model.parameters() if p.requires_grad]
    if kind == "resnet":
        return torch.optim.AdamW(params, lr=1e-4, weight_decay=HP["wd"])
    enc, head = [], []
    for n, p in model.named_parameters():
        if p.requires_grad:
            (enc if (".vit." in n or ".roberta." in n) else head).append(p)
    return torch.optim.AdamW([{"params": enc, "lr": HP["lr_enc"]},
                              {"params": head, "lr": HP["lr_head"]}], weight_decay=HP["wd"])


def make_scheduler(opt):
    n, wu = HP["epochs"], HP["warmup"]
    def f(e):
        if e < wu:
            return (e + 1) / wu
        return 0.5 * (1 + math.cos(math.pi * (e - wu) / max(n - wu, 1)))
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


@torch.no_grad()
def predict(model, pairs, store):
    model.eval()
    dl = make_loader(pairs, store, shuffle=False, bs=HP["eval_batch"])
    ps, pi, pt = [], [], []
    for batch in dl:
        with torch.autocast("cuda", dtype=torch.float16, enabled=HP["amp"]):
            out = model(to_device(batch, store))
        ps.append(out["probs"][:, 1].float().cpu())
        if "logits_img" in out:
            pi.append(F.softmax(out["logits_img"], -1)[:, 1].float().cpu())
        if "logits_txt" in out:
            pt.append(F.softmax(out["logits_txt"], -1)[:, 1].float().cpu())
    extras = {}
    if pi: extras["p_img"] = torch.cat(pi).numpy()
    if pt: extras["p_txt"] = torch.cat(pt).numpy()
    y = np.array([p["label"] for p in pairs])
    return torch.cat(ps).numpy(), y, extras


def train_model(model, kind, tr_pairs, va_pairs, store, seed, log=print):
    aug = BlurJPEG() if kind == "resnet" else None
    dl = make_loader(tr_pairs, store, shuffle=True, bs=HP["batch"],
                     drop_last=True, aug=aug, seed=seed)
    opt = make_optimizer(model, kind)
    sched = make_scheduler(opt)
    keep = {n for n, p in model.named_parameters() if p.requires_grad} | \
           {n for n, _ in model.named_buffers()}
    best, best_state, bad, hist = -1.0, None, 0, []
    trainable = [p for p in model.parameters() if p.requires_grad]
    scaler = torch.amp.GradScaler("cuda", enabled=HP["amp"])
    for ep in range(1, HP["epochs"] + 1):
        t = time.time(); model.train(); tot = 0.0
        for batch in dl:
            b = to_device(batch, store)
            with torch.autocast("cuda", dtype=torch.float16, enabled=HP["amp"]):
                probs = model(b)["probs"]
            loss = F.nll_loss(torch.log(probs.float().clamp_min(1e-8)), b["y"])
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
            scaler.unscale_(opt); nn.utils.clip_grad_norm_(trainable, HP["clip"])
            scaler.step(opt); scaler.update()
            tot += loss.item()
        sched.step()
        pv, yv, _ = predict(model, va_pairs, store)
        m = compute_metrics(pv, yv)
        hist.append({"epoch": ep, "loss": tot / len(dl), "val_f1": m["f1"], "val_ece": m["ece"]})
        log(f"    ep {ep:02d}  loss {tot/len(dl):.4f}  val F1 {m['f1']:.2f}  "
            f"ECE {m['ece']:.4f}  {time.time()-t:.0f}s")
        if m["f1"] > best:
            best, bad = m["f1"], 0
            best_state = {k: v.detach().to("cpu", copy=True)
                          for k, v in model.state_dict().items() if k in keep}
        else:
            bad += 1
            if bad >= HP["patience"]:
                log(f"    early stop at epoch {ep}")
                break
    model.load_state_dict(best_state, strict=False)
    return {"best_val_f1": best, "epochs_run": ep, "history": hist,
            "amp": HP["amp"], "format": f"224px JPEG q{JPEG_Q} (matched)"}


# ════════════════════════════════════════════════════════════════════════════
# Run management (resumable)
# ════════════════════════════════════════════════════════════════════════════
def run_path(method, cond, seed):
    return f"{P['runs']}/{method}__{cond}__s{seed}.json"


def pred_path(method, cond, seed, test):
    return f"{P['preds']}/{method}__{cond}__s{seed}__{test}.npz"


def save_run(method, cond, seed, tests_out, info):
    res = {"method": method, "cond": cond, "seed": seed, "info": info,
           "tests": {t: compute_metrics(p, y) for t, (p, y, _, _) in tests_out.items()}}
    for t, (p, y, extras, paths) in tests_out.items():
        np.savez_compressed(pred_path(method, cond, seed, t), p=p, y=y,
                            paths=np.array(paths), **extras)
    with open(run_path(method, cond, seed), "w") as f:
        json.dump(res, f, indent=1)
    return res


def evaluate_model(model, method, cond, seed, S, store, info):
    model.to(DEVICE)
    outs = {}
    for t, pairs in [("val", S[cond]["val"]), *S[cond]["tests"].items()]:   # VAL-PREDS
        p, y, ex = predict(model, pairs, store)
        outs[t] = (p, y, ex, [q["image_path"] for q in pairs])
    return save_run(method, cond, seed, outs, info)


def run_experiment(method, cond, seed, S, store, distil, log=print):
    rp = run_path(method, cond, seed)
    if os.path.exists(rp):
        with open(rp) as f:
            return json.load(f)
    t = time.time()
    set_seed(seed)
    if method == "full" and USE_OLD_CHECKPOINTS:
        model = load_full(cond, seed, distil).to(DEVICE)
        info = {"source": "checkpoint"}
    else:
        model = make_model(method, distil).to(DEVICE)
        info = train_model(model, METHODS[method]["kind"], S[cond]["train"],
                           S[cond]["val"], store, seed, log)
    info["params_total"], info["params_trainable"] = count_params(model)
    info["minutes"] = (time.time() - t) / 60
    res = evaluate_model(model, method, cond, seed, S, store, info)
    del model; gc.collect(); torch.cuda.empty_cache()
    return res


def load_runs(method):
    out = []
    for f in sorted(glob.glob(f"{P['runs']}/{method}__*.json")):
        with open(f) as fh:
            out.append(json.load(fh))
    return out


def load_preds(method, cond, seed, test):
    d = np.load(pred_path(method, cond, seed, test), allow_pickle=True)
    return {k: d[k] for k in d.files}


def summarize(method, metric_keys=("f1", "acc", "auc", "ece", "brier")):
    """{(cond, test): {metric: (mean, std, n_seeds)}} over all finished seeds."""
    acc = {}
    for r in load_runs(method):
        for t, m in r["tests"].items():
            acc.setdefault((r["cond"], t), []).append(m)
    out = {}
    for key, ms in acc.items():
        out[key] = {k: (float(np.mean([m[k] for m in ms])),
                        float(np.std([m[k] for m in ms])), len(ms)) for k in metric_keys}
    return out


# ════════════════════════════════════════════════════════════════════════════
# Frozen-feature baselines (linear probes)
# ════════════════════════════════════════════════════════════════════════════
@torch.no_grad()
def clip_image_features(paths, name, bs=64):
    """CLIP image embeddings with the model's own preprocessing (resize + centre crop)."""
    from concurrent.futures import ThreadPoolExecutor
    from transformers import CLIPModel, CLIPImageProcessor
    model = _from_pretrained(CLIPModel, name, half=True).to(DEVICE).eval()
    proc = CLIPImageProcessor.from_pretrained(name)
    def load(p):   # format-matched 224x224 image from the cache when available
        if _CACHE is not None and p in _CACHE.index:
            return Image.fromarray(np.array(_CACHE.arr[_CACHE.index[p]]))
        return Image.open(p).convert("RGB")
    out = []
    with ThreadPoolExecutor(8) as ex:
        for i in range(0, len(paths), bs):
            ims = list(ex.map(load, paths[i:i+bs]))
            px = proc(images=ims, return_tensors="pt")["pixel_values"].to(DEVICE, torch.float16)
            o = model.vision_model(pixel_values=px)
            out.append(F.normalize(model.visual_projection(o.pooler_output).float(), dim=-1).cpu())
            if (i // bs) % 50 == 0:
                print(f"    {name.split('/')[-1]}: {i+len(ims)}/{len(paths)}")
    del model; torch.cuda.empty_cache()
    return torch.cat(out).numpy()


@torch.no_grad()
def sare_features(pairs, store, distil, bs=128):
    student = distil[0].to(DEVICE).eval()
    dl = make_loader(pairs, store, shuffle=False, bs=bs)
    out = []
    for batch in dl:
        b = to_device(batch, store)
        out.append(student(b["pix"], b["clip_txt"]).float().cpu())
    student.cpu()
    return torch.cat(out).numpy()


def fit_probe(Xtr, ytr, Xva, yva, Cs=(0.01, 0.1, 1.0, 10.0)):
    """Standardised logistic regression; C chosen on validation macro-F1 (ties: log-loss)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import log_loss
    best = None
    for C in Cs:
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))
        clf.fit(Xtr, ytr)
        pv = clf.predict_proba(Xva)[:, 1]
        key = (compute_metrics(pv, yva)["f1"], -log_loss(yva, pv))
        if best is None or key > best[0]:
            best = (key, C, clf)
    return best[2], best[1]