import sys

import numpy as np
import torch
from omegaconf import OmegaConf

from likelihoods import ROOT, SEED, Bank, Model

sys.path[:0] = [str(ROOT / "udlm"), str(ROOT / "udlm" / "src")]
import dataloader as revudm_data
import ddm
from lit_text_model import Backbone
from models.dit import DIT


class RevUDM(Model):
    family = "udlm"
    BATCH = 128
    T_NAIVE = 128
    EPS = 1e-3
    ckpt = None
    ESTIMATORS = []

    def __init__(self, name, dataset, data):
        super().__init__(name, dataset, data)
        self.path = ROOT / "checkpoints" / dataset / name / self.ckpt

    def build(self, ddm, net, schedule, cfg, vocab, tok):
        raise NotImplementedError

    def load(self):
        ck = torch.load(self.path, map_location="cpu", weights_only=False)
        cfg = OmegaConf.create(ck["hyper_parameters"]["config"])
        tok = revudm_data.get_tokenizer(cfg)
        self.vocab, self.L = len(tok), cfg.model.length
        backbone = DIT(cfg, vocab_size=self.vocab)
        self.schedule = ddm.LinearSchedule(eps=self.EPS)
        net = Backbone(backbone, cfg.algo.time_conditioning, self.schedule)
        self.diffusion = self.build(ddm, net, self.schedule, cfg, self.vocab, tok)
        prefix = "diffusion.model.backbone."
        backbone.load_state_dict({k[len(prefix):]: v for k, v in ck["state_dict"].items() if k.startswith(prefix)},
                                 strict=True)
        params = [p for p in backbone.parameters() if p.requires_grad]
        assert len(params) == len(ck["ema"]["shadow_params"])
        with torch.no_grad():
            for p, s in zip(params, ck["ema"]["shadow_params"]):  # EMA weights, as the rev_udm evaluation
                p.data.copy_(s.data)
        self.diffusion = self.diffusion.cuda().eval()
        torch.set_grad_enabled(False)

    def banks(self, n_mc, types, nfes):
        return [Bank(f"traj-sample.{e}.b0.c{n_mc[t]}.s{SEED}", "revudm", e, None, 0.0, n_mc[t])
                for t, e in self.ESTIMATORS if t in types]

    def collect(self, bank, X):
        """(rows, n_traj, 1): log p(x | z) of every sequence of X, n_traj samples z each."""
        estimate = getattr(self, "_" + bank.sampler.replace("-", "_"))
        gen = torch.Generator(device=X.device).manual_seed(SEED)
        logp = np.zeros((len(X), bank.n_traj, 1), dtype=np.float64)
        for r in range(len(X)):
            for j in range(0, bank.n_traj, self.BATCH):
                x0 = X[r:r + 1].expand(min(self.BATCH, bank.n_traj - j), -1).contiguous()
                logp[r, j:j + len(x0), 0] = estimate(x0, gen).cpu().numpy()
        return {"logp": logp}

    def _reveal_times(self, x0, gen):
        """Transition times tau of every position (decreasing tau = reveal order)."""
        v = torch.rand(x0.shape, generator=gen, device=x0.device)
        tau = (v / (1 - self.EPS)).clamp(max=1.0)
        return tau, torch.argsort(tau, dim=1, descending=True)

    def _ordered_reveal(self, x0, xt, tau, order, noise=None):
        B, L = x0.shape
        acc = torch.zeros(B, dtype=torch.float64, device=x0.device)
        for k in range(L):
            pos = order[:, k:k + 1]
            t_k = tau.gather(1, pos).squeeze(1).clamp(min=self.EPS)
            if noise is not None:
                xt.noise = noise
            # (B, L, V): the network runs in bf16 autocast, so renormalise its log-probabilities in float64
            logp = self.diffusion(xt, t_k).double().log_softmax(-1)
            true = x0.gather(1, pos)
            acc += logp.gather(1, pos[..., None].expand(-1, 1, logp.shape[-1]))[:, 0].gather(1, true)[:, 0]
            xt = xt.scatter(1, pos, true)
        return acc

    def _naive(self, x0, gen):
        """log p(x_{0:T}) - log q(x_{1:T} | x0) along one sampled path, the last step to t = 0 included."""
        B, L = x0.shape
        V = self.vocab
        ts = torch.linspace(1.0, 0.0, self.T_NAIVE + 1, device=x0.device)
        xt = self.prior(B, gen, x0.device)
        onehot = torch.nn.functional.one_hot(x0, V).double()
        logw = torch.zeros(B, dtype=torch.float64, device=x0.device)
        for i in range(self.T_NAIVE):
            t, s = ts[i], ts[i + 1]
            a_t, a_s = self.schedule(t)[0].double(), self.schedule(s)[0].double()
            probs = self.diffusion(xt, t).double().exp()  # scalar t, as ddm.sample: what the rev_udm sampler plugs in
            q = self.step_probs(xt, onehot, a_t, a_s)     # proposal: bridge with the true x0
            p = self.step_probs(xt, probs, a_t, a_s)      # model reverse step
            xs = torch.multinomial(q.view(-1, V), 1, generator=gen).view(B, L)
            lq = q.gather(-1, xs[..., None])[..., 0].clamp_min(1e-300).log()
            lp = p.gather(-1, xs[..., None])[..., 0].clamp_min(1e-300).log()
            logw += (lp - lq).sum(-1)
            xt = xs
        assert torch.equal(xt, x0), "the last step must reach x0"
        return logw


class MDMRevUDM(RevUDM):
    """Masked diffusion of rev_udm (not time-conditioned)."""
    ckpt = "mdlm_elbo_mean.ckpt"
    ESTIMATORS = [("ao-arm", "ao"), ("mdm", "naive")]

    def build(self, ddm, net, schedule, cfg, vocab, tok):
        self.mask_id = tok.mask_token_id
        return ddm.MDLM(model=net, schedule_fn=schedule, config=cfg, vocab_size=vocab, mask_index=self.mask_id)

    def prior(self, B, gen, device):
        return torch.full((B, self.L), self.mask_id, dtype=torch.long, device=device)

    def step_probs(self, xt, x0_probs, a_t, a_s):
        """MDLM reverse step of rev_udm (ddm.MDLM._ancestral_step), normalised: a masked position is revealed to v
        with probability (a_s - a_t) / (1 - a_t) * x0(v) and stays masked otherwise. A revealed one stays."""
        p = (a_s - a_t) * x0_probs
        p[..., self.mask_id] += 1 - a_s
        p = p / p.sum(-1, keepdim=True)
        keep = torch.nn.functional.one_hot(xt, x0_probs.shape[-1]).double()
        return torch.where((xt == self.mask_id)[..., None], p, keep)

    def _ao(self, x0, gen):
        tau, order = self._reveal_times(x0, gen)
        return self._ordered_reveal(x0, self.prior(len(x0), gen, x0.device), tau, order)


class AUDM(RevUDM):
    """Absorbing-state uniform diffusion of rev_udm: latent (u, pi), u ~ Uniform(V)^L the absorbing tokens."""
    ckpt = "audlm_elbo_mean.ckpt"
    ESTIMATORS = [("ao-arm", "ao-u")]

    def build(self, ddm, net, schedule, cfg, vocab, tok):
        return ddm.AUDM(model=net, schedule_fn=schedule, config=cfg, vocab_size=vocab)

    def _ao_u(self, x0, gen):
        u = torch.randint(0, self.vocab, x0.shape, generator=gen, device=x0.device)
        tau, order = self._reveal_times(x0, gen)
        xt = u.clone()
        return self._ordered_reveal(x0, xt, tau, order, noise=u)


class UDM(RevUDM):
    """Uniform diffusion of rev_udm: no absorbing state, so only the full-path importance sampler."""
    ckpt = "udlm_elbo_mean.ckpt"
    ESTIMATORS = [("mdm", "naive")]

    def build(self, ddm, net, schedule, cfg, vocab, tok):
        return ddm.UDLM(model=net, schedule_fn=schedule, config=cfg, vocab_size=vocab,
                        model_prediction=cfg.algo.get("prediction", "mean"))

    def prior(self, B, gen, device):
        return torch.randint(0, self.vocab, (B, self.L), generator=gen, device=device)

    def step_probs(self, xt, x0_probs, a_t, a_s):
        """UDLM bridge of rev_udm (ddm._sample_udlm_bridge_from_probs), normalised."""
        V = x0_probs.shape[-1]
        ratio, diff = a_t / a_s, a_s - a_t
        x_xt = x0_probs.gather(-1, xt[..., None])
        num = diff * x0_probs + (1 - ratio) * (1 - a_s) / V
        num = num.scatter_add(-1, xt[..., None], V * a_t * x_xt + (ratio - a_t))
        return num / num.sum(-1, keepdim=True)
