import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "bd3lm"))

import datasets
import numpy as np
from omegaconf import OmegaConf
from transformers import AutoTokenizer
import dataloader

NUM_PROC = 192

SETS = {
    "owt": dict(
        tokenizer="gpt2",
        n=1000,
        items=[("openwebtext-valid", "validation", 1024, True),
               ("openwebtext-valid", "validation", 1024, False)]),

    "lm1b": dict(
        tokenizer="bert-base-uncased",
        n=5000,
        items=[("lm1b", "test", 128, True)]),
}


LLADA2_TOKENIZER = ROOT / "checkpoints/llada2/LLaDA2.0-mini"
LLADA2_FILE = "eval_n400_llada2.npy"


def filename(name, split, length, special):
    return f"{name}_{split}_bs{length}_wrapped{'' if special else '_specialFalse'}.dat"


def prepare_llada2(out):
    path = out / LLADA2_FILE
    if path.exists():
        print(f"[owt] {LLADA2_FILE} exists", flush=True)
        return
    tokenizer = AutoTokenizer.from_pretrained(str(LLADA2_TOKENIZER), trust_remote_code=True)
    docs = datasets.load_dataset("openwebtext", split="train[-100000:]", cache_dir=str(out), trust_remote_code=True)
    n_rows, seq_len, batch_size = 400, 1024, 500
    content_len = seq_len - 2
    needed = n_rows * content_len
    bos = tokenizer.convert_tokens_to_ids(tokenizer.bos_token)
    eos = tokenizer.convert_tokens_to_ids("<|endoftext|>")

    stream = []
    for start in range(0, len(docs), batch_size):
        texts = docs[start:start + batch_size]["text"]
        for ids in tokenizer(texts, add_special_tokens=False)["input_ids"]:
            stream.extend(ids)
            stream.append(eos)
        if len(stream) >= needed:
            break
    if len(stream) < needed:
        raise ValueError(f"{len(stream)} tokens: {n_rows} rows need {needed}")

    rows = np.empty((n_rows, seq_len), dtype=np.int64)
    rows[:, 0] = bos
    rows[:, 1:-1] = np.asarray(stream[:needed], dtype=np.int64).reshape(n_rows, content_len)
    rows[:, -1] = eos
    np.save(path, rows)
    print(f"[owt] {LLADA2_FILE}: {n_rows} rows x {seq_len} tokens", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", choices=sorted(SETS), default=sorted(SETS))
    ap.add_argument("--n", type=int, default=None, help="rows in the evaluation subset (owt 1000, lm1b 5000)")
    ap.add_argument("--seed", type=int, default=0, help="seed of the evaluation subset")
    args = ap.parse_args()

    for ds in args.datasets:
        spec = SETS[ds]
        out = ROOT / "data" / ds
        out.mkdir(parents=True, exist_ok=True)
        tokenizer = dataloader.get_tokenizer(OmegaConf.create({"data": {"tokenizer_name_or_path": spec["tokenizer"]}}))

        for name, split, length, special in spec["items"]:
            t0 = time.time()
            dataloader.get_dataset(name, tokenizer, wrap=True, mode=split, cache_dir=str(out), block_size=length,
                                   num_proc=NUM_PROC, insert_eos=True, insert_special_tokens=special)
            fn = filename(name, split, length, special)
            rows = len(datasets.load_from_disk(str(out / fn)))
            print(f"[{ds}] {fn}: {rows} rows x {length} tokens ({time.time() - t0:.0f}s)", flush=True)

        if ds == "owt" and LLADA2_TOKENIZER.exists():
            prepare_llada2(out)

        # clear directory space from not useful cache files after loading datasets
        for p in out.iterdir():
            if not p.name.endswith(".dat") and not p.name.startswith("eval_n"):
                shutil.rmtree(p) if p.is_dir() else p.unlink()

        n = args.n or spec["n"]
        sub = out / f"eval_n{n}"
        sub.mkdir(exist_ok=True)
        meta = {
            "seed": args.seed,
            "n": n,
            "files": {}
        }
        for name, split, length, special in spec["items"]:
            fn = filename(name, split, length, special)
            full = datasets.load_from_disk(str(out / fn))
            idx = np.sort(np.random.default_rng(args.seed).choice(len(full), size=n, replace=False))
            shutil.rmtree(sub / fn, ignore_errors=True)
            full.select(idx.tolist()).save_to_disk(str(sub / fn))
            meta["files"][fn] = {"rows_full": len(full), "indices": idx.tolist()}
            print(f"[{ds}] {sub.name}/{fn}: {n} of {len(full)} rows", flush=True)
        (sub / "indices.json").write_text(json.dumps(meta))


if __name__ == "__main__":
    main()
