import argparse
import json
import os
import shutil
import time
import datasets
import numpy as np
import torch

from likelihoods import ROOT, SEED
from likelihoods.logp_ar_bd3lm_mdlm import ARM, BD3LM, MDLM, load_bd3lm_checkpoint
from likelihoods.logp_llada2 import LLaDA2, LingARM
from likelihoods.logp_udlm import AUDM, UDM, MDMRevUDM


DATA = {
    "owt": (ROOT / "data/owt/eval_n1000/openwebtext-valid_validation_bs1024_wrapped_specialFalse.dat", 1000),
    "lm1b": (ROOT / "data/lm1b/eval_n5000/lm1b_test_bs128_wrapped.dat", 5000),
}
LLADA2_DATA = (ROOT / "data/owt/eval_n400_llada2.npy", 400)

MODELS = {
    "ar":          (ARM,       {}),
    "bd3lm_bs4":   (BD3LM,     {}),
    "bd3lm_bs8":   (BD3LM,     {}),
    "bd3lm_bs16":  (BD3LM,     {"n_mc": 256, "nfe": [1, 2, 4, 8, 16]}),
    "mdlm":        (MDLM,      {"n_mc": 1024, "nfe": [128, 512]}),
    "mdm_revudm":  (MDMRevUDM, {"n_mc": 2048}),
    "audm":        (AUDM,      {"n_mc": 2048}),
    "udm":         (UDM,       {"n_mc": 2048}),
    "llada2_mini": (LLaDA2,    {"data": LLADA2_DATA, "n_mc": {"ao-arm": 1022, "mdm": 512}, "nfe": [4, 16, 32]}),
    "ling_mini":   (LingARM,   {"data": LLADA2_DATA}),
}


PARTS = 4


def collect_banks(model, n_rows, n_mc, types, nfes, gpus):
    model.out.mkdir(parents=True, exist_ok=True)
    banks = [b for b in model.banks(n_mc, types, nfes) if not (model.out / f"{b.name}.json").exists()]
    parts = [rows for rows in np.array_split(np.arange(n_rows), PARTS) if len(rows)]
    jobs = [(bank, p, rows) for bank in banks for p, rows in enumerate(parts)]
    for bank in banks:
        shutil.rmtree(model.out / f".tmp.{bank.name}", ignore_errors=True)
    gpus = gpus[:len(jobs)]
    print(f"{model.name}: {len(banks)} bank(s), {len(jobs)} jobs on GPUs {','.join(gpus)}", flush=True)
    torch.multiprocessing.spawn(worker, args=(gpus, model, jobs), nprocs=len(gpus))

    for bank in banks:
        save(model, bank, n_rows, len(parts))


def worker(i, gpus, model, jobs):
    os.environ["CUDA_VISIBLE_DEVICES"] = gpus[i]
    model.load()
    tokens = load_tokens(model.data)
    for bank, p, rows in jobs[i::len(gpus)]:
        t0 = time.time()
        arrays = model.collect(bank, tokens[torch.from_numpy(rows)].cuda())
        part = model.out / f".tmp.{bank.name}" / f"part{p}"
        part.mkdir(parents=True)
        for a, v in arrays.items():
            np.save(part / f"{a}.npy", v)
        (part / "seconds").write_text(str(time.time() - t0))
        print(f"[gpu {gpus[i]}] {bank.name} part {p}, rows {rows[0]}..{rows[-1]}: {time.time() - t0:.0f}s", flush=True)


def load_tokens(path):
    if path.suffix == ".npy":
        return torch.from_numpy(np.load(path)).long()
    return datasets.load_from_disk(str(path)).with_format("torch")[:]["input_ids"].long()


def save(model, bank, n_rows, n_parts):
    tmp = model.out / f".tmp.{bank.name}"
    parts = [tmp / f"part{p}" for p in range(n_parts)]
    for f in sorted(parts[0].glob("*.npy")):
        np.save(model.out / f"{bank.name}.{f.name}", np.concatenate([np.load(d / f.name) for d in parts]))
    meta = dict(family=model.family, dataset=model.dataset, model=model.name,
                checkpoint=str(model.path.relative_to(ROOT)), data=str(model.data.relative_to(ROOT)),
                rows=n_rows, **bank._asdict(), seed=SEED, parts=n_parts,
                gpu_seconds=sum(float((d / "seconds").read_text()) for d in parts))
    (model.out / f"{bank.name}.json").write_text(json.dumps(meta, indent=1))
    shutil.rmtree(tmp)
    print(f"{bank.name} -> {model.out}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Log-likelihood banks of a model, the input of the estimators")
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--dataset", required=True, choices=list(DATA))
    ap.add_argument("--n-seq", type=int, help="the first N rows of the data (default: all)")
    ap.add_argument("--n-mc", type=int, help="sampled trajectories per block (default: the paper)")
    ap.add_argument("--nfe", type=int, nargs="+", help="NFE of the mdm banks (default: the paper)")
    ap.add_argument("--type", nargs="+", choices=["ao-arm", "mdm"], default=["ao-arm", "mdm"],
                    help="ao-arm: one token per step, mdm: NFE steps per block")
    ap.add_argument("--gpus", default="0", help="comma-separated GPU ids")
    args = ap.parse_args()

    cls, paper = MODELS[args.model]
    data, n_all = paper.get("data", DATA[args.dataset])
    n_mc = args.n_mc or paper.get("n_mc", 1)
    if not isinstance(n_mc, dict):
        n_mc = {
            "ao-arm": n_mc, 
            "mdm": n_mc
        }
    gpus = args.gpus.split(",")

    model = cls(args.model, args.dataset, data)
    collect_banks(model, args.n_seq or n_all, n_mc, args.type, args.nfe or paper.get("nfe", []), gpus)
    model.native_elbo(gpus)
