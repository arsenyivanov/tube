import json
import math
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np
import torch
from omegaconf import OmegaConf
from transformers import AutoModelForMaskedLM

from bd3lm import diffusion
from likelihoods import INF, ROOT, SEED, Bank, Model

BATCH = 32
TRAJ_BATCH = {"owt": 32, "lm1b": 256}


def load_bd3lm_checkpoint(model):
    model.hf = model.path.is_dir()
    if model.hf:
        model.net = AutoModelForMaskedLM.from_pretrained(str(model.path), trust_remote_code=True).cuda().eval()
        cfg = model.net.config
        is_ar = bool(getattr(cfg, "causal", False))
        model.cross = cfg.model_type != "mdlm"
        model.block_size = cfg.model_length if cfg.model_type == "mdlm" else cfg.block_size
        model.mask_id, time_cond = cfg.vocab_size - 1, cfg.time_conditioning
    else:
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        for k, f in {"cwd": os.getcwd, "device_count": torch.cuda.device_count, "eval": eval,
                     "div_up": lambda x, y: (x + y - 1) // y}.items():
            OmegaConf.register_new_resolver(k, f, replace=True)
        checkpoint_args = torch.load(model.path, map_location="cpu", weights_only=False)["hyper_parameters"]
        net = diffusion.Diffusion.load_from_checkpoint(
            str(model.path), tokenizer=checkpoint_args["tokenizer"], config=checkpoint_args["config"],
            strict=False, weights_only=False,
        )
        net.ema.copy_to(net._get_parameters())
        net.ema = None
        model.net = net.cuda().eval()
        is_ar = net.parameterization == "ar"
        model.cross = bool(net.cross_attn)
        model.block_size, model.mask_id, time_cond = net.block_size, net.mask_index, net.time_conditioning
    if time_cond and not is_ar:
        raise ValueError("time-conditioned model: predictions would depend on more than the reveal state")


class ARM(Model):
    family = "bd3lm"

    def __init__(self, name, dataset, data):
        super().__init__(name, dataset, data)
        directory = ROOT / "checkpoints" / dataset / name
        self.path = directory if (directory / "config.json").is_file() else directory / "best.ckpt"

    def load(self):
        load_bd3lm_checkpoint(self)

    def banks(self, n_mc, types, nfes):
        return [Bank("ar", "ar")]

    @torch.no_grad()
    def collect(self, bank, X):
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        tokens = np.zeros(X.shape, dtype=np.float32)
        for start in range(0, len(X), BATCH):
            x = X[start:start + BATCH]
            zero = torch.zeros(len(x), device=x.device)
            if self.hf:
                logits = self.net(input_ids=x[:, :-1], timesteps=zero).float()
            else:
                logits = self.net.forward(x[:, :-1], sigma=zero[:, None]).float()
            logits[..., self.mask_id] = -INF
            logp = logits.log_softmax(-1).gather(-1, x[:, 1:, None])
            tokens[start:start + len(x), 1:] = logp.squeeze(-1).cpu().numpy()
        return {"tokens": tokens}


class MDLM(Model):
    family = "bd3lm"
    lightning_file = "72-1000000.ckpt"
    betas = (0.0,)

    def __init__(self, name, dataset, data):
        super().__init__(name, dataset, data)
        directory = ROOT / "checkpoints" / dataset / name
        self.path = directory if (directory / "config.json").is_file() else directory / self.lightning_file

    def load(self):
        load_bd3lm_checkpoint(self)

    def banks(self, n_mc, types, nfes):
        policies = []
        if "ao-arm" in types:
            policies.append(("ao", None, n_mc["ao-arm"]))
        if "mdm" in types:
            policies.extend(("nfe", nfe, n_mc["mdm"]) for nfe in nfes)

        banks = []
        for sampler, nfe, budget in policies:
            policy = "ao" if sampler == "ao" else f"nfe{nfe}"
            for beta in ((0.0,) if nfe == 1 else self.betas):
                deterministic = nfe == 1 or (sampler == "ao" and math.isinf(beta))
                count = 1 if deterministic else budget
                name = f"traj-sample.{policy}.b{beta:g}.c{count}.s{SEED}"
                banks.append(Bank(name, "sample_reveal_orders", sampler, nfe, beta, count))
        return banks

    def collect(self, bank, X):
        return self.sample_reveal_orders(bank, X)

    @torch.no_grad()
    def _token_scores(self, xt, x0):
        zero = torch.zeros(len(xt), device=xt.device)
        x_in = torch.cat([xt, x0], 1) if self.cross else xt
        if self.hf:
            logits = self.net(input_ids=x_in, timesteps=zero).float()[:, :xt.shape[1]]
        else:
            logits = self.net.forward(x_in, sigma=zero[:, None]).float()
        logits[..., self.mask_id] = -INF
        lse = torch.logsumexp(logits, -1)
        return logits.gather(-1, x0[..., None])[..., 0] - lse, logits.max(-1).values - lse

    def sample_reveal_orders(self, bank, X):
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        n_rows, length = X.shape
        block_size = self.block_size
        n_blocks = length // block_size
        steps = block_size if bank.sampler == "ao" else bank.nfe
        batch_size = TRAJ_BATCH[self.dataset]
        gen = torch.Generator(device=X.device).manual_seed(SEED)
        logp = np.empty((n_rows * bank.n_traj, n_blocks), dtype=np.float64)

        for start in range(0, len(logp), batch_size):
            stop = min(start + batch_size, len(logp))
            rows = torch.arange(start, stop, device=X.device) // bank.n_traj
            x0 = X[rows]
            shape = (len(x0), n_blocks, block_size)
            revealed = torch.zeros(shape, dtype=torch.bool, device=X.device)
            revealed[:, 0, 0] = True
            block_logp = torch.zeros(shape[:2], dtype=torch.float64, device=X.device)

            for step in range(steps):
                masked = ~revealed
                if not masked.any():
                    break
                xt = torch.where(revealed.view_as(x0), x0, self.mask_id)
                token_logp, confidence = self._token_scores(xt, x0)
                token_logp = token_logp.view(shape).double()
                confidence = confidence.view(shape).double()

                if math.isinf(bank.beta):
                    priority = confidence.clone()
                else:
                    u = torch.rand(shape, generator=gen, device=X.device, dtype=torch.float64)
                    gumbel = -torch.log(-torch.log(u.clamp_min(1e-300)))
                    priority = gumbel if bank.beta == 0 else bank.beta * confidence + gumbel
                priority[~masked] = -INF

                if bank.sampler == "ao":
                    count = masked.any(-1).long()
                elif step == steps - 1:
                    count = masked.sum(-1)
                else:
                    coin = torch.rand(shape, generator=gen, device=X.device) < 1.0 / (steps - step)
                    count = (coin & masked).sum(-1)
                rank = torch.sort(-priority, dim=-1, stable=True).indices.argsort(-1)
                to_reveal = (rank < count[..., None]) & masked
                block_logp += (token_logp * to_reveal).sum(-1)
                revealed |= to_reveal

            logp[start:stop] = block_logp.cpu().numpy()
        return {"logp": logp.reshape(n_rows, bank.n_traj, n_blocks)}

    def _elbo_flags(self):
        flags = ["algo=mdlm"]
        if self.dataset == "owt":
            flags.extend(["algo.backbone=hf_dit", "algo.ignore_bos=false"])
        return flags

    def native_elbo(self, gpus, seeds=15):
        path = self.out / "native_elbo.json"
        if path.exists():
            print(f"{path} exists (delete it to run again)")
            return
        if self.dataset == "owt":
            dataset, length, batch = "openwebtext-split", 1024, 16
        else:
            dataset, length, batch = "lm1b-wrap", 128, 128
        flags = [f"loader.eval_batch_size={batch}", "model=small", f"data={dataset}",
                 f"data.cache_dir={self.data.parent}", f"model.length={length}",
                 f"eval.checkpoint_path={self.path}", *self._elbo_flags()]

        self.out.mkdir(parents=True, exist_ok=True)
        tmp = self.out / ".tmp_native"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        todo, running, ppl = list(range(1, seeds + 1)), {}, {}
        while todo or running:
            for g in [g for g in gpus if g not in running]:
                if not todo:
                    break
                s = todo.pop(0)
                cmd = [sys.executable, "-u", "main.py", *flags, f"seed={s}",
                       "wandb=null", "mode=ppl_eval", f"hydra.run.dir={tmp}/seed{s}"]
                with (tmp / f"seed{s}.log").open("w") as log:
                    process = subprocess.Popen(cmd, cwd=ROOT / "bd3lm", stdout=log, stderr=subprocess.STDOUT,
                                               env={**os.environ, "CUDA_VISIBLE_DEVICES": g})
                running[g] = (s, process)
                print(f"[gpu {g}] ppl_eval {self.dataset}/{self.name} seed {s}", flush=True)
            time.sleep(5)
            for g, (s, p) in list(running.items()):
                if p.poll() is None:
                    continue
                del running[g]
                found = re.findall(r"val/ppl\D+([0-9.]+)", (tmp / f"seed{s}.log").read_text(errors="ignore"))
                if p.returncode != 0 or not found:
                    raise SystemExit(f"ppl_eval seed {s} failed, see {tmp}/seed{s}.log")
                ppl[s] = float(found[-1])
                print(f"  seed {s}: PPL {ppl[s]:.4f}", flush=True)
        vals = np.array([ppl[s] for s in sorted(ppl)])
        path.write_text(json.dumps({"family": self.family, "dataset": self.dataset, "model": self.name,
                                    "ppl": {str(s): ppl[s] for s in sorted(ppl)},
                                    "mean": float(vals.mean()), "std": float(vals.std())}, indent=1))
        shutil.rmtree(tmp)
        print(f"native ELBO PPL {vals.mean():.4f} +- {vals.std():.4f} over {len(vals)} seeds -> {path}", flush=True)


class BD3LM(MDLM):
    lightning_file = "best.ckpt"
    betas = (0.0, 1.0, INF)

    def __init__(self, name, dataset, data):
        super().__init__(name, dataset, data)
        self.block_size = int(name.rsplit("bs", 1)[1])

    def banks(self, n_mc, types, nfes):
        if self.block_size <= 8:
            return [Bank("table", "dp_over_reveal_states")]
        return super().banks(n_mc, types, nfes)

    def collect(self, bank, X):
        if bank.mode == "dp_over_reveal_states":
            return self.score_reveal_states(X)
        return self.sample_reveal_orders(bank, X)

    def score_reveal_states(self, X):
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        block_size = self.block_size
        n_rows, length = X.shape
        n_blocks = length // block_size
        pos_in_block = torch.arange(length, device=X.device) % block_size
        cond = np.full((n_rows, n_blocks, 1 << block_size, block_size), np.nan, dtype=np.float32)
        conf = np.full((n_rows, n_blocks, 1 << block_size, block_size), np.nan, dtype=np.float32)
        full_state = (1 << block_size) - 1
        passes = [(row, state) for row in range(n_rows) for state in range(full_state)]
        for j in range(0, len(passes), BATCH):
            batch = passes[j:j + BATCH]
            x0 = X[[row for row, _ in batch]]
            states = torch.tensor([state for _, state in batch], device=X.device)
            revealed = ((states[:, None] >> pos_in_block) & 1).bool()
            revealed[:, 0] = True
            xt = torch.where(revealed, x0, self.mask_id)
            logp, confidence = self._token_scores(xt, x0)
            logp = logp.view(len(batch), n_blocks, block_size).cpu().numpy()
            confidence = confidence.view(len(batch), n_blocks, block_size).cpu().numpy()
            for idx, (row, state_id) in enumerate(batch):
                masked = [i for i in range(block_size) if not state_id >> i & 1]
                cond[row, :, state_id][:, masked] = logp[idx][:, masked]
                conf[row, :, state_id][:, masked] = confidence[idx][:, masked]
        return {"cond": cond, "conf": conf}

    def _elbo_flags(self):
        flags = ["algo=bd3lm"]
        if self.dataset == "owt":
            flags.extend(["algo.backbone=hf_dit", "data.insert_valid_special=False"])
        return [*flags, "model.attn_backend=flex", f"block_size={self.block_size}"]
