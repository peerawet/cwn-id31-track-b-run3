#!/usr/bin/env python3
"""InvoiceFlow · B08: prepare data, train Qwen3-VL-2B LoRA, and measure validation (one file, several subcommands).

  python train.py prepare  [--src DIR | --synthetic]   -> data/ · split.json · DATA-CARD.md   (phase setup)
  python train.py train    [--smoke]                   -> train-log.csv · val-log.csv · train-config.json ·
                                                          model-card.json · curves.png · weights/adapter(.tar.gz)
  python train.py validate --pred FILE.jsonl           -> recompute acc_* from predictions (validation only)
  python train.py validate --adapter DIR | --baseline  -> local HF greedy generation over validation
  python train.py all      [--smoke]                   -> prepare + train  (--smoke = synthetic data + 2 steps)
  python train.py selftest                             -> unit tests for prepare/metrics (no GPU, no network)

Rules from the assignment (03_invoiceflow.md + central README):
  * SEED comes from nonce e0ucnl7yn7wj. It seeds the data order and every training library.
  * Uses only split `train` (425) and `validation` (50). The `test` parquet is never downloaded or read.
  * Loss is computed only on the answer JSON tokens (labels = -100 before the assistant turn).
  * train-log.csv / val-log.csv follow the central schema and every row has tag = hw-31b-e0ucnl.
  * The script stops itself before 55 minutes (by default) and keeps time to save the adapter.
  * Uses warmup_steps, not warmup_ratio (transformers 5, which vLLM pulls in).
  * No keys in this file (the dataset is public; HF_TOKEN is read from env by huggingface_hub when needed).
LoRA values come from B07 DECISION: image_size 1280 · rank 16 (alpha 32) · epochs 3 · batch 4 (1x4) · lr 2e-4.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import random
import re
import shutil
import statistics
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path

# --------------------------------------------------------------------------- constants
NONCE = "e0ucnl7yn7wj"
SEED = int(hashlib.sha256(NONCE.encode()).hexdigest()[:8], 16)  # = 130275924
TAG = os.environ.get("STUDENT_TAG", "hw-31b-e0ucnl")
BASE_MODEL = "Qwen/Qwen3-VL-2B-Instruct"
DATASET = "katanaml-org/invoices-donut-data-v1"
SPLITS = {"train": "train", "val": "validation"}  # our key -> HF split name (test is never listed)
FORBIDDEN_SPLIT = "test"
N_TRAIN, N_VAL = 425, 50
TIME_LIMIT_S = 55 * 60
MAX_TOKENS = 256

# B07 DECISION
IMAGE_SIZE = 1280
LORA_RANK, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05
EPOCHS = 3
MICRO_BATCH, GRAD_ACCUM = 1, 4
LEARNING_RATE = 2e-4
WARMUP_FRACTION = 0.05  # converted to integer warmup_steps (never passed as warmup_ratio)
LORA_TARGET = r"model\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"

FIELDS = ["invoice_no", "invoice_date", "seller", "client", "net", "vat", "gross"]
TEXT_FIELDS = ["invoice_no", "invoice_date", "seller", "client"]
MONEY_FIELDS = {"net": "net_c", "vat": "vat_c", "gross": "gross_c"}

HERE = Path(__file__).resolve().parent              # hw/app/ai/train
APP = HERE.parent.parent                            # hw/app
RESULTS_TRAIN = APP.parent / "results" / "train"    # hw/results/train
LOG_HEADER_TRAIN = ["tag", "ts_utc", "step", "epoch", "train_loss", "lr", "gpu_mem_mb"]
LOG_HEADER_VAL = ["tag", "ts_utc", "epoch", "step", "val_loss", "val_metric"]

# Used only when prompt.md is missing. prompt.md (one copy used for Baseline, trained model and Serving)
# overrides it: the first ``` fenced block is the system prompt, or the whole file when there is no fence.
DEFAULT_SYSTEM_PROMPT = (
    "You read one scanned invoice image. Reply with exactly one JSON object and nothing else, "
    "with the keys in this order: invoice_no, invoice_date, seller, client, net, vat, gross. "
    "Copy each value exactly as printed on the invoice. net, vat and gross are the total net worth, "
    "total VAT and total gross worth from the summary table; keep the amount text as printed "
    "(for example \"$ 8 825,67\"). Use null for any field you cannot read."
)


# --------------------------------------------------------------------------- small helpers
def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def seed_all(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np
        np.random.seed(seed % (2**32))
    except Exception:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass
    try:
        from transformers import set_seed
        set_seed(seed)
    except Exception:
        pass


def progress(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- answer conversion (same as web lib/money.ts)
_MONEY_RE = re.compile(r"^(-?)(\d+)(?:\.(\d*))?$")


def clean_text(v) -> str | None:
    if not isinstance(v, str):
        return None
    t = v.strip()
    return t or None


def parse_money_cents(v) -> int | None:
    """Strip `$` and all whitespace -> `,` becomes the decimal point -> x100, round half up. None if it does not parse."""
    if not isinstance(v, str):
        return None
    s = re.sub(r"\s", "", v.replace("$", "")).replace(",", ".")
    m = _MONEY_RE.match(s)
    if not m:
        return None
    frac = (m.group(3) or "").ljust(3, "0")
    cents = int(m.group(2)) * 100 + int(frac[:2])
    if frac[2] >= "5":
        cents += 1
    return -cents if m.group(1) == "-" else cents


def normalize_answer(raw: dict) -> dict:
    out = {f: clean_text(raw.get(f)) for f in TEXT_FIELDS}
    for f, fc in MONEY_FIELDS.items():
        out[fc] = parse_money_cents(raw.get(f))
    return out


def parse_model_text(text: str) -> dict | None:
    """Model text -> answer dict, or None when the JSON does not parse."""
    if not isinstance(text, str):
        return None
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z]*\s*", "", t)
        t = re.sub(r"\s*```$", "", t)
    try:
        obj = json.loads(t)
    except Exception:
        return None
    return normalize_answer(obj) if isinstance(obj, dict) else None


def target_from_gt(gt) -> dict:
    """ground_truth (str/dict) of the dataset -> the 7 answer fields as text (what the model must print)."""
    g = json.loads(gt) if isinstance(gt, str) else gt
    p = g.get("gt_parse", g)
    h, s = p.get("header") or {}, p.get("summary") or {}
    src = {"invoice_no": h.get("invoice_no"), "invoice_date": h.get("invoice_date"),
           "seller": h.get("seller"), "client": h.get("client"),
           "net": s.get("total_net_worth"), "vat": s.get("total_vat"), "gross": s.get("total_gross_worth")}
    return {k: clean_text(src[k]) for k in FIELDS}


def answer_text(target: dict) -> str:
    """Target JSON in a fixed key order, same format the web expects from choices[0].message.content."""
    return json.dumps({k: target.get(k) for k in FIELDS}, ensure_ascii=False)


def load_system_prompt(path: str | None) -> tuple[str, str]:
    cands = [Path(path)] if path else [HERE / "prompt.md", RESULTS_TRAIN / "prompt.md"]
    for p in cands:
        if p.is_file():
            txt = p.read_text(encoding="utf-8")
            m = re.search(r"```[^\n]*\n(.*?)\n```", txt, re.S)
            return (m.group(1) if m else txt).strip(), str(p)
    if path:
        sys.exit(f"prompt file not found: {path}")
    return DEFAULT_SYSTEM_PROMPT, "DEFAULT_SYSTEM_PROMPT (train.py)"


# --------------------------------------------------------------------------- metrics (problem section 6)
def metrics(preds: dict[str, dict | None], truths: dict[str, dict]) -> dict:
    """preds: id -> answer (None = wrong in every field). Every id in truths counts (missing = wrong)."""
    m = len(truths)
    ok = {"invoice_no": 0, "invoice_date": 0, "gross": 0, "all": 0}
    for i, t in truths.items():
        a = preds.get(i)
        if not a:
            continue
        c_no = a.get("invoice_no") is not None and a.get("invoice_no") == t.get("invoice_no")
        c_dt = a.get("invoice_date") is not None and a.get("invoice_date") == t.get("invoice_date")
        c_gr = a.get("gross_c") is not None and a.get("gross_c") == t.get("gross_c")
        ok["invoice_no"] += c_no
        ok["invoice_date"] += c_dt
        ok["gross"] += c_gr
        ok["all"] += c_no and c_dt and c_gr
    r = lambda k: round(100.0 * ok[k] / m, 1) if m else 0.0  # noqa: E731
    return {"n": m, "acc_invoice_no": r("invoice_no"), "acc_invoice_date": r("invoice_date"),
            "acc_gross": r("gross"), "acc_all": r("all")}


# --------------------------------------------------------------------------- prepare
def pick_parquet_files(files: list[str], split: str) -> list[str]:
    """Pick the parquet files of one split by file name. Refuses the test split."""
    if split == FORBIDDEN_SPLIT:
        raise ValueError("split test is forbidden")
    out = sorted(f for f in files if f.endswith(".parquet")
                 and (Path(f).name.startswith(split + "-") or Path(f).name == split + ".parquet"
                      or f"/{split}/" in f"/{f}"))
    bad = [f for f in out if FORBIDDEN_SPLIT in Path(f).name.split("-")[0] or f"/{FORBIDDEN_SPLIT}/" in f"/{f}"]
    if bad:
        raise ValueError(f"test files slipped into split {split}: {bad}")
    return out


def _iter_parquet(paths: list[Path]):
    import pyarrow.parquet as pq
    for p in paths:
        for row in pq.read_table(p).to_pylist():
            img = row["image"]
            b = img["bytes"] if isinstance(img, dict) else img
            if b is None and isinstance(img, dict) and img.get("path"):
                b = Path(img["path"]).read_bytes()
            yield b, row["ground_truth"]


def _source_rows(a) -> tuple[dict, str]:
    """-> {our_split: [(bytes, ground_truth), ...]}, source description. Never opens the test split."""
    rows = {}
    if a.src:
        src = Path(a.src)
        files = [str(p.relative_to(src)) for p in src.rglob("*.parquet")]
        for key, hf in SPLITS.items():
            rows[key] = list(_iter_parquet([src / f for f in pick_parquet_files(files, hf)]))
        return rows, f"{DATASET} (local parquet in {src}) · MIT"
    from huggingface_hub import HfApi, hf_hub_download
    files = HfApi().list_repo_files(DATASET, repo_type="dataset")
    for key, hf in SPLITS.items():
        chosen = pick_parquet_files(files, hf)
        if not chosen:
            sys.exit(f"no parquet file found for split {hf} in {DATASET}")
        local = [Path(hf_hub_download(DATASET, f, repo_type="dataset")) for f in chosen]
        rows[key] = list(_iter_parquet(local))
    return rows, f"{DATASET} (Hugging Face, only the train/validation parquet files) · MIT"


def synthetic_rows(n_train: int, n_val: int) -> dict:
    """Synthetic invoices for testing the pipeline (not real data). Uses PIL when available, otherwise unique fake bytes."""
    rng = random.Random(SEED)
    try:
        from PIL import Image, ImageDraw
    except Exception:
        Image = None
    out = {}
    for key, n in (("train", n_train), ("val", n_val)):
        items = []
        for i in range(n):
            net = rng.randint(1000, 900000)
            vat = net // 10
            t = {"invoice_no": str(rng.randint(10**7, 10**8 - 1)),
                 "invoice_date": f"{rng.randint(1, 12):02d}/{rng.randint(1, 28):02d}/20{rng.randint(10, 21)}",
                 "seller": f"Seller {key} {i}", "client": f"Client {key} {i}",
                 "net": f"$ {net // 100},{net % 100:02d}", "vat": f"$ {vat // 100},{vat % 100:02d}",
                 "gross": f"$ {(net + vat) // 100},{(net + vat) % 100:02d}"}
            gt = {"gt_parse": {"header": {k: t[k] for k in TEXT_FIELDS},
                               "summary": {"total_net_worth": t["net"], "total_vat": t["vat"],
                                           "total_gross_worth": t["gross"]}}}
            if Image is not None:
                im = Image.new("RGB", (620, 877), "white")
                d = ImageDraw.Draw(im)
                y = 40
                for k in FIELDS:
                    d.text((40, y), f"{k}: {t[k]}", fill="black")
                    y += 40
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=90)
                b = buf.getvalue()
            else:
                b = b"\xff\xd8SYNTH" + f"{key}-{i}-{t['invoice_no']}".encode()
            items.append((b, json.dumps(gt)))
        out[key] = items
    return out


def _ext(b: bytes) -> str:
    return ".png" if b[:4] == b"\x89PNG" else ".jpg"


def build_prepared(rows: dict, data: Path, out: Path, want: tuple[int, int] | None, source: str) -> dict:
    """Write images + {train,val}.jsonl + split.json + DATA-CARD.md. Pure Python (testable without a GPU)."""
    for k in rows:
        if k not in ("train", "val"):
            raise ValueError(f"unexpected split {k!r} (only train/val allowed)")
    n_t, n_v = len(rows["train"]), len(rows["val"])
    if want is not None and (n_t, n_v) != want:
        raise ValueError(f"count mismatch: train={n_t} val={n_v}, need {want[0]}/{want[1]}")
    if data.exists():
        shutil.rmtree(data)
    (data / "images").mkdir(parents=True)
    out.mkdir(parents=True, exist_ok=True)

    split, recs = {}, {}
    for key in ("train", "val"):
        items, lines = [], []
        for i, (b, gt) in enumerate(rows[key]):
            rid = f"{key}_{i:04d}"
            p = data / "images" / f"{rid}{_ext(b)}"
            p.write_bytes(b)
            tgt = target_from_gt(gt)
            truth = normalize_answer(tgt)
            h = sha256_bytes(b)
            items.append({"id": rid, "sha256": h})
            lines.append({"id": rid, "image": str(p), "sha256": h, "target": tgt, "truth": truth})
        split[key] = items
        recs[key] = lines
        with open(data / f"{key}.jsonl", "w", encoding="utf-8") as f:
            for ln in lines:
                f.write(json.dumps(ln, ensure_ascii=False) + "\n")
    (out / "split.json").write_text(json.dumps(split, indent=1, ensure_ascii=False), encoding="utf-8")

    overlap = {i["sha256"] for i in split["train"]} & {i["sha256"] for i in split["val"]}
    (out / "DATA-CARD.md").write_text(_data_card(recs, source, len(overlap)), encoding="utf-8")
    return {"train": n_t, "val": n_v, "overlap": len(overlap)}


def _data_card(recs: dict, source: str, overlap: int) -> str:
    def stats(lines):
        g = [r["truth"]["gross_c"] for r in lines if r["truth"]["gross_c"] is not None]
        miss = {f: sum(r["truth"][f] is None for r in lines) for f in TEXT_FIELDS}
        mism = sum(1 for r in lines if None not in (r["truth"]["net_c"], r["truth"]["vat_c"], r["truth"]["gross_c"])
                   and abs(r["truth"]["net_c"] + r["truth"]["vat_c"] - r["truth"]["gross_c"]) > 1)
        hi = sum(1 for x in g if x >= 1_000_000)
        return {"n": len(lines), "gross_n": len(g), "gross_min": min(g) if g else None,
                "gross_med": int(statistics.median(g)) if g else None, "gross_max": max(g) if g else None,
                "gross_hi": hi, "mismatch": mism, "miss": miss,
                "gross_null": len(lines) - len(g)}
    st = {k: stats(v) for k, v in recs.items()}
    rows = [("images", "n"), ("gross_c parsed", "gross_n"), ("gross_c null", "gross_null"),
            ("gross_c min (cents)", "gross_min"), ("gross_c median (cents)", "gross_med"),
            ("gross_c max (cents)", "gross_max"), ("gross_c ≥ 1,000,000 (R2)", "gross_hi"),
            ("D = |net+vat−gross| > 1 (R1)", "mismatch")]
    body = "\n".join(f"| {lab} | {st['train'][k]} | {st['val'][k]} |" for lab, k in rows)
    body += "\n" + "\n".join(f"| `{f}` null | {st['train']['miss'][f]} | {st['val']['miss'][f]} |" for f in TEXT_FIELDS)
    return (f"# DATA-CARD · {TAG}\n\n"
            f"- Source: {source}\n- seed: {SEED} (nonce `{NONCE}`)\n"
            f"- Train: **{st['train']['n']}** images (split `train`) · Validation: **{st['val']['n']}** images "
            f"(split `validation`)\n"
            "- Split `test` (26 images): not downloaded and not used in prepare, training, checkpoint "
            "selection or prompt tuning\n"
            f"- Images shared between train and val (sha256): {overlap}\n"
            "- `id` = `train_NNNN` / `val_NNNN` in dataset order · `sha256` = sha256 of the original image file\n"
            "- Amounts converted to cents with the problem's rule (strip `$` and whitespace → `,` becomes the decimal point → ×100)\n\n"
            "| Item | train | val |\n|---|---|---|\n" + body + "\n\nAll numbers are computed from the ground truth actually used\n")


def cmd_prepare(a) -> dict:
    data, out = Path(a.data).resolve(), Path(a.out).resolve()
    if a.synthetic:
        rows, source, want = synthetic_rows(a.n_train, a.n_val), "synthetic (for pipeline tests only, not real data)", None
    else:
        rows, source = _source_rows(a)
        want = (N_TRAIN, N_VAL)
    res = build_prepared(rows, data, out, want, source)
    if res["overlap"]:
        print(f"WARN: train/val share {res['overlap']} images (sha256)", file=sys.stderr)
    progress(f"prepare OK train={res['train']} val={res['val']} -> {out / 'split.json'}")
    return res


def load_split(data: Path, key: str, limit: int | None = None) -> list[dict]:
    if key not in ("train", "val"):
        raise ValueError("only train/val may be loaded")
    p = data / f"{key}.jsonl"
    if not p.exists():
        sys.exit(f"{p} not found: run prepare first")
    rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    return rows[:limit] if limit else rows


# --------------------------------------------------------------------------- model helpers (GPU)
def resize_long(img, size: int):
    """Shrink so the longest side = size (keep aspect ratio). Must match eval and Serving (image_size)."""
    from PIL import Image
    w, h = img.size
    s = size / max(w, h)
    if s >= 1:
        return img
    return img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.Resampling.LANCZOS)


class Samples:
    """Cache of resized images + prompt length per id (avoids decoding the 2481x3508 JPEG every epoch)."""

    def __init__(self, processor, system_prompt: str, image_size: int, cache: bool = True):
        self.p, self.sp, self.size, self.cache = processor, system_prompt, image_size, cache
        self._img, self._nprompt = {}, {}
        msgs = [{"role": "system", "content": system_prompt}, {"role": "user", "content": [{"type": "image"}]}]
        self.prompt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def image(self, row):
        if row["id"] in self._img:
            return self._img[row["id"]]
        from PIL import Image
        with Image.open(row["image"]) as im:
            img = resize_long(im.convert("RGB"), self.size)
        if self.cache:
            self._img[row["id"]] = img
        return img

    def prompt_inputs(self, row):
        return self.p(text=[self.prompt], images=[self.image(row)], return_tensors="pt")

    tensor_dir = None   # set by cmd_train when `train.py precompute` ran in the setup phase

    def train_inputs(self, row):
        """Prompt + answer JSON + <|im_end|>; labels = -100 for every token before the answer."""
        if self.tensor_dir is not None:
            p = Path(self.tensor_dir) / f"{row['id']}.pt"
            if p.exists():
                import torch
                return torch.load(p)
        img = self.image(row)
        full = self.p(text=[self.prompt + answer_text(row["target"]) + "<|im_end|>"], images=[img], return_tensors="pt")
        n = self._nprompt.get(row["id"])
        if n is None:
            pids = self.p(text=[self.prompt], images=[img], return_tensors="pt")["input_ids"][0]
            n = int(pids.shape[0])
            if full["input_ids"][0, :n].tolist() != pids.tolist():
                raise RuntimeError(f"prompt tokens are not a prefix of prompt+answer ({row['id']})")
            self._nprompt[row["id"]] = n
        labels = full["input_ids"].clone()
        labels[:, :n] = -100
        full["labels"] = labels
        return full


def to_dev(batch, dev):
    import torch
    return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in batch.items()}


def n_answer_tokens(b) -> int:
    return int((b["labels"][:, 1:] != -100).sum())


def eval_val_loss(model, samples: Samples, rows, dev) -> float:
    import torch
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for r in rows:
            b = samples.train_inputs(r)
            k = n_answer_tokens(b)
            tot += model(**to_dev(b, dev)).loss.item() * k
            n += k
    model.train()
    return tot / max(n, 1)


def generate_val(model, processor, samples: Samples, rows, dev, max_new_tokens=MAX_TOKENS) -> list[dict]:
    """Greedy (temperature 0) over validation -> [{id, text, answer, truth}]."""
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for r in rows:
            b = to_dev(samples.prompt_inputs(r), dev)
            g = model.generate(**b, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
            text = processor.batch_decode(g[:, b["input_ids"].shape[1]:], skip_special_tokens=True)[0]
            out.append({"id": r["id"], "text": text, "answer": parse_model_text(text), "truth": r["truth"]})
    model.train()
    return out


def load_base(dev):
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    processor = AutoProcessor.from_pretrained(BASE_MODEL)
    model = Qwen3VLForConditionalGeneration.from_pretrained(BASE_MODEL, dtype=torch.bfloat16,
                                                            attn_implementation="sdpa").to(dev)
    return processor, model


def make_tarball(src_dir: Path, dst: Path) -> None:
    tmp = dst.with_suffix(".tmp")
    with tarfile.open(tmp, "w:gz") as t:
        for p in sorted(src_dir.rglob("*")):
            t.add(p, arcname=str(Path("adapter") / p.relative_to(src_dir)), recursive=False)
    os.replace(tmp, dst)


def plot_curves(out: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        tr = list(csv.DictReader(open(out / "train-log.csv")))
        va = list(csv.DictReader(open(out / "val-log.csv")))
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        ax[0].plot([int(r["step"]) for r in tr], [float(r["train_loss"]) for r in tr], lw=0.8, label="train_loss")
        ax[0].plot([int(r["step"]) for r in va], [float(r["val_loss"]) for r in va], "o-", label="val_loss")
        ax[0].set_xlabel("optimizer step"); ax[0].set_title("loss (answer tokens only)"); ax[0].legend()
        vm = [r for r in va if r["val_metric"] not in ("", None)]
        ax[1].plot([int(r["epoch"]) for r in vm], [float(r["val_metric"]) for r in vm], "o-", color="#d9480f")
        ax[1].set_xlabel("epoch"); ax[1].set_ylabel("acc_all (%)"); ax[1].set_ylim(0, 100)
        ax[1].set_title("validation acc_all")
        fig.suptitle(f"{TAG} · Qwen3-VL-2B LoRA")
        fig.tight_layout()
        fig.savefig(out / "curves.png", dpi=110)
        plt.close(fig)
    except Exception as e:
        print("curves.png skipped:", e, file=sys.stderr)


# --------------------------------------------------------------------------- train
_PRE = {}


def _pre_one(row):
    import torch
    t = _PRE["samples"].train_inputs(row)
    torch.save(dict(t), Path(_PRE["out"]) / f"{row['id']}.pt")
    return row["id"]


def cmd_precompute(a) -> None:
    """Setup phase: run the processor once for every train/val sample (the same inputs train() builds each step)
    and save them, so training is GPU-bound instead of waiting for CPU image processing (K4)."""
    import multiprocessing as mp
    from transformers import AutoProcessor
    data = Path(a.data); out = data / "tensors"; out.mkdir(parents=True, exist_ok=True)
    system_prompt, _src = load_system_prompt(a.prompt)
    _PRE["samples"] = Samples(AutoProcessor.from_pretrained(BASE_MODEL), system_prompt, a.image_size, cache=False)
    _PRE["out"] = str(out)
    rows = load_split(data, "train") + load_split(data, "val")
    t0 = time.time()
    with mp.get_context("fork").Pool(min(24, os.cpu_count() or 4)) as pool:
        for i, _ in enumerate(pool.imap_unordered(_pre_one, rows, chunksize=4), 1):
            if i % 100 == 0:
                print(f"precompute {i}/{len(rows)} ({time.time() - t0:.0f}s)", flush=True)
    (out / "DONE").write_text(str(len(rows)))
    print(f"precompute done: {len(rows)} samples in {time.time() - t0:.0f}s -> {out}", flush=True)


def cmd_train(a) -> dict:
    t0 = time.time()
    ts_start = now_utc()
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import get_cosine_schedule_with_warmup

    cpu_rehearsal = os.environ.get("ALLOW_CPU") == "1"   # CPU rehearsal of the pipeline only, never for results
    if not torch.cuda.is_available() and not cpu_rehearsal:
        sys.exit("needs a CUDA GPU (training runs on GPU 0 only)")
    data, out = Path(a.data).resolve(), Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    wdir = out / "weights"
    (wdir / "epochs").mkdir(parents=True, exist_ok=True)
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    seed_all(SEED)

    train_rows = load_split(data, "train", a.limit_train)
    val_rows = load_split(data, "val", a.limit_val)
    gen_rows = val_rows[: a.limit_val_gen] if a.limit_val_gen else val_rows
    system_prompt, prompt_src = load_system_prompt(a.prompt)
    steps_per_epoch = math.ceil(len(train_rows) / (MICRO_BATCH * a.grad_accum))
    total_steps = steps_per_epoch * a.epochs
    if a.max_steps:
        total_steps = min(total_steps, a.max_steps)
    warmup_steps = a.warmup_steps if a.warmup_steps is not None else max(1, round(WARMUP_FRACTION * total_steps))
    progress(f"train={len(train_rows)} val={len(val_rows)} steps/epoch={steps_per_epoch} total={total_steps} "
             f"warmup_steps={warmup_steps} image_size={a.image_size} rank={a.rank} prompt={prompt_src}")

    processor, model = load_base(dev)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    n_total = sum(p.numel() for p in model.parameters())
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=LORA_DROPOUT,
                                             target_modules=LORA_TARGET, task_type="CAUSAL_LM"))
    params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in params)
    assert not any("visual" in n for n, p in model.named_parameters() if p.requires_grad), "vision encoder must stay frozen"
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    samples = Samples(processor, system_prompt, a.image_size, cache=not a.no_cache)
    tdir = Path(a.data) / "tensors"
    if (tdir / "DONE").exists():
        samples.tensor_dir = str(tdir)
        progress(f"using precomputed processor outputs from {tdir} (GPU does not wait for CPU preprocessing)")

    f_tr = open(out / "train-log.csv", "w", newline="")
    f_va = open(out / "val-log.csv", "w", newline="")
    w_tr, w_va = csv.writer(f_tr), csv.writer(f_va)
    w_tr.writerow(LOG_HEADER_TRAIN)
    w_va.writerow(LOG_HEADER_VAL)
    f_tr.flush(); f_va.flush()

    history, step, stopped_by_time = [], 0, False
    val_cost = float(a.val_reserve)   # seconds kept for one validation pass (replaced by the measured value)
    step_cost = 0.0

    def elapsed() -> float:
        return time.time() - t0

    def gpu_mb() -> float:
        return round(torch.cuda.memory_reserved(0) / 1048576, 1) if torch.cuda.is_available() else 0.0

    def run_validation(epoch: int, partial: bool) -> None:
        nonlocal val_cost
        tv = time.time()
        vl = eval_val_loss(model, samples, val_rows, dev)
        vm, gen = "", []
        if not a.no_val_gen:
            gen = generate_val(model, processor, samples, gen_rows, dev)
            vm = metrics({g["id"]: g["answer"] for g in gen}, {g["id"]: g["truth"] for g in gen})["acc_all"]
        w_va.writerow([TAG, now_utc(), epoch, step, f"{vl:.6f}", vm if vm == "" else f"{vm:.1f}"])
        f_va.flush()
        cdir = wdir / "epochs" / f"epoch_{epoch}"
        shutil.rmtree(cdir, ignore_errors=True)
        model.save_pretrained(str(cdir))
        if gen:
            with open(cdir / "val_gen.jsonl", "w", encoding="utf-8") as f:
                for g in gen:
                    f.write(json.dumps(g, ensure_ascii=False) + "\n")
        val_cost = time.time() - tv
        history.append({"epoch": epoch, "step": step, "val_loss": vl, "val_metric": vm if vm != "" else None,
                        "partial": partial, "dir": str(cdir)})
        progress(f"VAL epoch {epoch}{' (partial)' if partial else ''}: loss {vl:.4f} acc_all {vm} "
                 f"({val_cost:.0f}s) elapsed {elapsed() / 60:.1f} min")

    model.train()
    epoch = 0
    while step < total_steps and not stopped_by_time:
        epoch += 1
        order = list(range(len(train_rows)))
        random.Random(SEED + epoch).shuffle(order)
        done_in_epoch = 0
        for s in range(0, len(order), a.grad_accum):
            # stop before the limit: keep time for this step + one validation + saving/tar
            if elapsed() + step_cost + val_cost + a.save_reserve > a.time_limit:
                stopped_by_time = True
                break
            ts = time.time()
            batches = [samples.train_inputs(train_rows[i]) for i in order[s:s + a.grad_accum]]
            ntok = [n_answer_tokens(b) for b in batches]
            tot_tok = max(sum(ntok), 1)
            loss_sum = 0.0
            for b, k in zip(batches, ntok):  # token-weighted mean over the accumulated samples
                o = model(**to_dev(b, dev))
                (o.loss * k / tot_tok).backward()
                loss_sum += o.loss.item() * k
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            lr_used = sched.get_last_lr()[0]
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            done_in_epoch += 1
            w_tr.writerow([TAG, now_utc(), step, epoch, f"{loss_sum / tot_tok:.6f}", f"{lr_used:.8e}", gpu_mb()])
            f_tr.flush()
            dt = time.time() - ts
            step_cost = dt if step_cost == 0 else 0.9 * step_cost + 0.1 * dt
            if step % 10 == 0 or step == 1:
                progress(f"epoch {epoch} step {step}/{total_steps} loss {loss_sum / tot_tok:.4f} lr {lr_used:.2e} "
                         f"mem {gpu_mb():.0f} MB elapsed {elapsed() / 60:.1f} min")
            if step >= total_steps:
                break
        if done_in_epoch:
            run_validation(epoch, partial=done_in_epoch < steps_per_epoch)
    f_tr.close()
    t_train_end = time.time()

    # ---- select checkpoint from validation only: highest acc_all, then lowest val_loss
    if not history:
        sys.exit("no validated checkpoint (time limit too small?)")
    best = max(history, key=lambda h: ((h["val_metric"] if h["val_metric"] is not None else -1.0), -h["val_loss"]))
    adir = wdir / "adapter"
    shutil.rmtree(adir, ignore_errors=True)
    shutil.copytree(best["dir"], adir, ignore=shutil.ignore_patterns("val_gen.jsonl"))
    tarball = wdir / "adapter.tar.gz"
    make_tarball(adir, tarball)
    f_va.close()

    epochs_done = sum(1 for h in history if not h["partial"])
    cfg = {"tag": TAG, "base_model": BASE_MODEL, "method": "lora", "seed": SEED, "nonce": NONCE,
           "epochs": a.epochs, "epochs_completed": epochs_done, "batch_size": MICRO_BATCH * a.grad_accum,
           "micro_batch": MICRO_BATCH, "grad_accum": a.grad_accum, "learning_rate": a.lr,
           "image_size": a.image_size, "lora_rank": a.rank, "lora_alpha": a.alpha, "lora_dropout": LORA_DROPOUT,
           "lora_target": LORA_TARGET, "gpus": 1, "optimizer": "AdamW (weight_decay 0)",
           "scheduler": "cosine", "warmup_steps": warmup_steps, "total_steps": total_steps, "steps_done": step,
           "loss": "cross-entropy on answer JSON tokens only", "max_tokens": MAX_TOKENS, "temperature": 0,
           "selected_checkpoint": f"epoch_{best['epoch']} (validation: acc_all {best['val_metric']}, "
                                  f"val_loss {best['val_loss']:.6f})",
           "prompt_source": prompt_src, "prompt_sha256": sha256_bytes(system_prompt.encode()),
           "dataset": DATASET, "n_train": len(train_rows), "n_val": len(val_rows),
           "smoke": bool(a.smoke), "time_limit_s": a.time_limit, "stopped_by_time": stopped_by_time,
           "train_start_utc": ts_start, "train_end_utc": now_utc(),
           "trainable_params": n_trainable, "total_params": n_total, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    (out / "train-config.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False))
    card = {"tag": TAG, "base_model": BASE_MODEL, "train_seconds": round(t_train_end - t0, 1),
            "best_epoch": best["epoch"],
            "files": [{"name": tarball.name, "sha256": sha256_file(tarball), "bytes": tarball.stat().st_size}]}
    (out / "model-card.json").write_text(json.dumps(card, indent=1))
    plot_curves(out)
    summary = {"steps": step, "epochs_completed": epochs_done, "best_epoch": best["epoch"],
               "val_acc_all": best["val_metric"], "val_loss": round(best["val_loss"], 6),
               "train_seconds": card["train_seconds"], "stopped_by_time": stopped_by_time,
               "adapter": str(adir), "tarball": str(tarball)}
    print(json.dumps(summary, ensure_ascii=False))
    return summary


# --------------------------------------------------------------------------- validate
def _truths(data: Path) -> dict[str, dict]:
    return {r["id"]: r["truth"] for r in load_split(data, "val")}


def validate_predictions(pred_path: Path, truths: dict[str, dict], model_name: str | None = None) -> dict:
    """Recompute acc_* from a predictions jsonl (validation only). Ids outside validation = error (guards against test)."""
    preds = {}
    for ln in pred_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if model_name and r.get("model") != model_name:
            continue
        if r["id"] not in truths:
            raise ValueError(f"id {r['id']} is not in the validation split")
        ans = r.get("answer")
        if ans is None and "text" in r:
            ans = parse_model_text(r["text"])
        preds[r["id"]] = ans  # a repeated id: the last row wins
    return metrics(preds, truths)


def cmd_validate(a) -> dict:
    data, out = Path(a.data).resolve(), Path(a.out).resolve()
    truths = _truths(data)
    if a.pred:
        res = validate_predictions(Path(a.pred), truths, a.model_name)
        print(json.dumps(res))
        return res
    import torch
    if not (a.adapter or a.baseline):
        sys.exit("give --pred FILE, --adapter DIR or --baseline")
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    seed_all(SEED)
    rows = load_split(data, "val", a.limit_val)
    system_prompt, _ = load_system_prompt(a.prompt)
    processor, model = load_base(dev)
    name = "baseline"
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter)
        name = "trained"
    gen = generate_val(model, processor, Samples(processor, system_prompt, a.image_size), rows, dev)
    out.mkdir(parents=True, exist_ok=True)
    dst = out / f"val-local-{name}.jsonl"
    with open(dst, "w", encoding="utf-8") as f:
        for g in gen:
            f.write(json.dumps({"tag": TAG, "model": name, **g}, ensure_ascii=False) + "\n")
    res = metrics({g["id"]: g["answer"] for g in gen}, {g["id"]: g["truth"] for g in gen})
    res.update({"model": name, "file": str(dst), "image_size": a.image_size})
    print(json.dumps(res))
    return res


# --------------------------------------------------------------------------- selftest (unit tests for prepare/metrics)
def cmd_selftest(_a=None) -> None:
    import tempfile
    import unittest

    class T(unittest.TestCase):
        def test_seed_tag(self):
            self.assertEqual(SEED, 130275924)
            self.assertEqual(int(hashlib.sha256(b"e0ucnl7yn7wj").hexdigest()[:8], 16), SEED)
            self.assertTrue(TAG.startswith("hw-31b-"))

        def test_money(self):
            self.assertEqual(parse_money_cents("$ 192,81"), 19281)
            self.assertEqual(parse_money_cents("$ 8 825,67"), 882567)
            self.assertEqual(parse_money_cents("$\u00a01 000,00"), 100000)
            self.assertEqual(parse_money_cents("1,005"), 101)
            self.assertEqual(parse_money_cents("12"), 1200)
            self.assertIsNone(parse_money_cents("abc"))
            self.assertIsNone(parse_money_cents("1.234,56"))
            self.assertIsNone(parse_money_cents(None))

        def test_target_and_answer_text(self):
            gt = json.dumps({"gt_parse": {"header": {"invoice_no": " 40378170 ", "invoice_date": "10/15/2012",
                                                     "seller": "Patel", "client": "", "iban": "X"},
                                          "summary": {"total_net_worth": "$ 8 250,00", "total_vat": "$ 575,67",
                                                      "total_gross_worth": "$ 8 825,67"}}})
            t = target_from_gt(gt)
            self.assertEqual(list(t), FIELDS)
            self.assertEqual(t["invoice_no"], "40378170")
            self.assertIsNone(t["client"])
            txt = answer_text(t)
            self.assertTrue(txt.startswith('{"invoice_no": "40378170", "invoice_date"'))
            a = parse_model_text(txt)
            self.assertEqual(a["gross_c"], 882567)
            self.assertEqual(a["net_c"] + a["vat_c"], a["gross_c"])
            self.assertEqual(parse_model_text("```json\n" + txt + "\n```"), a)
            self.assertIsNone(parse_model_text("not json"))
            self.assertIsNone(parse_model_text("[1, 2]"))

        def test_pick_parquet_excludes_test(self):
            files = ["README.md", "data/train-00000-of-00001-a.parquet", "data/validation-00000-of-00001-b.parquet",
                     "data/test-00000-of-00001-c.parquet"]
            self.assertEqual(pick_parquet_files(files, "train"), ["data/train-00000-of-00001-a.parquet"])
            self.assertEqual(pick_parquet_files(files, "validation"), ["data/validation-00000-of-00001-b.parquet"])
            self.assertEqual(pick_parquet_files(["train/0.parquet", "test/0.parquet"], "train"), ["train/0.parquet"])
            with self.assertRaises(ValueError):
                pick_parquet_files(files, "test")
            self.assertNotIn("test", SPLITS.values())

        def test_build_prepared_counts_and_split_json(self):
            rows = synthetic_rows(N_TRAIN, N_VAL)
            with tempfile.TemporaryDirectory() as d:
                data, out = Path(d) / "data", Path(d) / "out"
                res = build_prepared(rows, data, out, (N_TRAIN, N_VAL), "unit test")
                self.assertEqual((res["train"], res["val"], res["overlap"]), (425, 50, 0))
                sp = json.loads((out / "split.json").read_text())
                self.assertEqual(set(sp), {"train", "val"})
                self.assertEqual((len(sp["train"]), len(sp["val"])), (425, 50))
                self.assertEqual(set(sp["train"][0]), {"id", "sha256"})
                ids = [x["id"] for x in sp["train"] + sp["val"]]
                self.assertEqual(len(ids), len(set(ids)))
                first = load_split(data, "train")[0]
                self.assertEqual(sha256_file(Path(first["image"])), sp["train"][0]["sha256"])
                self.assertEqual(first["truth"]["gross_c"], parse_money_cents(first["target"]["gross"]))
                self.assertEqual(len(load_split(data, "val")), 50)
                self.assertIn("Train: **425**", (out / "DATA-CARD.md").read_text())
                with self.assertRaises(ValueError):
                    load_split(data, "test")
                with self.assertRaises(ValueError):
                    build_prepared({**rows, "test": rows["val"]}, data, out, None, "x")
                with self.assertRaises(ValueError):
                    build_prepared(synthetic_rows(424, 50), data, out, (N_TRAIN, N_VAL), "x")

        def test_metrics_hand_example(self):
            T_ = {str(i): {"invoice_no": "A", "invoice_date": "D", "gross_c": 100} for i in range(1, 6)}
            P = {"1": dict(T_["1"]), "2": dict(T_["2"]), "3": {**T_["3"], "invoice_no": "X"},
                 "4": {**T_["4"], "invoice_date": "X"}, "5": {**T_["5"], "gross_c": 99}}
            self.assertEqual(metrics(P, T_), {"n": 5, "acc_invoice_no": 80.0, "acc_invoice_date": 80.0,
                                              "acc_gross": 80.0, "acc_all": 40.0})
            self.assertEqual(metrics({"1": None}, T_)["acc_all"], 0.0)
            nulls = {"1": {"invoice_no": None, "invoice_date": None, "gross_c": None}}
            self.assertEqual(metrics(nulls, {"1": nulls["1"]})["acc_all"], 0.0)

        def test_validate_predictions_guards_ids(self):
            truths = {"val_0000": {"invoice_no": "1", "invoice_date": "d", "gross_c": 5}}
            with tempfile.TemporaryDirectory() as d:
                p = Path(d) / "p.jsonl"
                p.write_text(json.dumps({"id": "val_0000", "model": "trained",
                                         "answer": {"invoice_no": "1", "invoice_date": "d", "gross_c": 5}}) + "\n")
                self.assertEqual(validate_predictions(p, truths)["acc_all"], 100.0)
                self.assertEqual(validate_predictions(p, truths, "baseline")["acc_all"], 0.0)
                p.write_text(json.dumps({"id": "test_0001", "answer": None}) + "\n")
                with self.assertRaises(ValueError):
                    validate_predictions(p, truths)

        def test_prompt_md_fence(self):
            with tempfile.TemporaryDirectory() as d:
                p = Path(d) / "prompt.md"
                p.write_text("# prompt\n\ntext\n\n```text\nREAD THE INVOICE\nline 2\n```\n")
                self.assertEqual(load_system_prompt(str(p))[0], "READ THE INVOICE\nline 2")
                p.write_text("  plain prompt \n")
                self.assertEqual(load_system_prompt(str(p))[0], "plain prompt")

        def test_log_headers(self):
            self.assertEqual(",".join(LOG_HEADER_TRAIN), "tag,ts_utc,step,epoch,train_loss,lr,gpu_mem_mb")
            self.assertEqual(",".join(LOG_HEADER_VAL), "tag,ts_utc,epoch,step,val_loss,val_metric")
            self.assertRegex(now_utc(), r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z$")

        def test_tarball(self):
            with tempfile.TemporaryDirectory() as d:
                src = Path(d) / "a"
                src.mkdir()
                (src / "adapter_config.json").write_text("{}")
                make_tarball(src, Path(d) / "adapter.tar.gz")
                with tarfile.open(Path(d) / "adapter.tar.gz") as t:
                    self.assertIn("adapter/adapter_config.json", t.getnames())

    r = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(T))
    sys.exit(0 if r.wasSuccessful() else 1)


# --------------------------------------------------------------------------- main
def apply_smoke(a) -> None:
    """--smoke: separate folder, small subset, 2 optimizer steps, 2 generated validation images, 15-minute limit."""
    base = Path(a.smoke_dir)
    if a.out == str(RESULTS_TRAIN):
        a.out = str(base / "out")  # never overwrite the real results/train
    if a.cmd in ("prepare", "all"):
        a.synthetic = True  # smoke prepare = synthetic data only (no network, real data/ untouched)
        if a.data == str(HERE / "data"):
            a.data = str(base / "data")
    elif a.data == str(HERE / "data") and (base / "data" / "train.jsonl").exists():
        a.data = str(base / "data")  # after `prepare --smoke`; otherwise a subset of the real data/
    a.n_train, a.n_val = 8, 4
    a.limit_train, a.limit_val, a.limit_val_gen = 8, 4, 2
    a.epochs, a.max_steps = 1, 2
    a.image_size = min(a.image_size, 512)
    a.time_limit = min(a.time_limit, 15 * 60)
    a.val_reserve = min(a.val_reserve, 60)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prepare", "precompute", "train", "validate", "all", "selftest"])
    ap.add_argument("--data", default=str(HERE / "data"), help="folder for images + train/val.jsonl")
    ap.add_argument("--out", default=str(RESULTS_TRAIN), help="results/train (split.json, logs, weights/)")
    ap.add_argument("--src", help="folder of already-downloaded parquet files (test files are ignored)")
    ap.add_argument("--synthetic", action="store_true", help="synthetic data for pipeline tests (not real data)")
    ap.add_argument("--n-train", type=int, default=N_TRAIN)
    ap.add_argument("--n-val", type=int, default=N_VAL)
    ap.add_argument("--prompt", help="prompt.md (default ai/train/prompt.md then results/train/prompt.md)")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--lr", type=float, default=LEARNING_RATE)
    ap.add_argument("--rank", type=int, default=LORA_RANK)
    ap.add_argument("--alpha", type=int, default=LORA_ALPHA)
    ap.add_argument("--grad-accum", type=int, default=GRAD_ACCUM)
    ap.add_argument("--image-size", type=int, default=IMAGE_SIZE, help="longest image side (same in train/eval/serving)")
    ap.add_argument("--warmup-steps", type=int, default=None, help="default = 5%% of total steps (integer)")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--time-limit", type=float, default=TIME_LIMIT_S, help="seconds (default 55 min)")
    ap.add_argument("--val-reserve", type=float, default=300, help="seconds kept for validation before it is measured")
    ap.add_argument("--save-reserve", type=float, default=90, help="seconds kept for saving + tar")
    ap.add_argument("--limit-train", type=int, default=None)
    ap.add_argument("--limit-val", type=int, default=None)
    ap.add_argument("--limit-val-gen", type=int, default=None)
    ap.add_argument("--no-val-gen", action="store_true", help="skip generation (val_metric left empty)")
    ap.add_argument("--no-cache", action="store_true", help="do not keep resized images in RAM")
    ap.add_argument("--smoke", action="store_true", help="quick pipeline test, written to --smoke-dir")
    ap.add_argument("--smoke-dir", default="/tmp/invoiceflow-smoke")
    ap.add_argument("--pred", help="validate: predictions jsonl (val_predictions.jsonl)")
    ap.add_argument("--model-name", help="validate --pred: only rows with this model (baseline/trained)")
    ap.add_argument("--adapter", help="validate: LoRA adapter folder")
    ap.add_argument("--baseline", action="store_true", help="validate: base model without adapter")
    a = ap.parse_args()

    if a.cmd == "selftest":
        cmd_selftest(a)
    if a.smoke:
        apply_smoke(a)
    if a.cmd == "prepare":
        cmd_prepare(a)
    elif a.cmd == "precompute":
        cmd_precompute(a)
    elif a.cmd == "train":
        cmd_train(a)
    elif a.cmd == "validate":
        cmd_validate(a)
    else:  # all
        cmd_prepare(a)
        cmd_train(a)


if __name__ == "__main__":
    main()
