import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from likelihoods import ROOT, SEED, Bank, Model

BLOCK_SIZE = 32
SEQ_LEN = 1024
NUM_BLOCKS = SEQ_LEN // BLOCK_SIZE
BATCH = 4
MASK_ID = 156895
THRESHOLD = 0.95


def block_diffusion_mask(q_idx, kv_idx, block_size, n):
    """dFactory: the input is [x_t, x_0] of length 2n. x_t attends to its own block of x_t and to the previous
    blocks of x_0, x_0 attends block-causally to x_0."""
    x0_flag_q = (q_idx >= n)
    x0_flag_kv = (kv_idx >= n)
    block_q = torch.where(x0_flag_q, (q_idx - n) // block_size, q_idx // block_size)
    block_kv = torch.where(x0_flag_kv, (kv_idx - n) // block_size, kv_idx // block_size)
    block_diagonal = (block_q == block_kv) & (x0_flag_q == x0_flag_kv)
    offset_block_causal = (block_q > block_kv) & (x0_flag_kv == True) & (x0_flag_q == False)
    block_causal = (block_q >= block_kv) & (x0_flag_kv == True) & (x0_flag_q == True)
    return block_diagonal | offset_block_causal | block_causal


def get_num_transfer_tokens(block_length, steps):
    """Minimum number of tokens revealed at each step (block_length // steps, the remainder on the first steps)."""
    base = block_length // steps
    remainder = block_length % steps
    sched = [base] * steps
    for i in range(remainder):
        sched[i] += 1
    assert sum(sched) == block_length
    return sched


class LLaDA2Family(Model):
    family = "llada2"
    checkpoint = None
    device = "cuda"

    def __init__(self, name, dataset, data):
        super().__init__(name, dataset, data)
        self.path = ROOT / "checkpoints/llada2" / self.checkpoint

    def load(self):
        self.net = AutoModelForCausalLM.from_pretrained(self.path, trust_remote_code=True,
                                                        dtype=torch.bfloat16).to(self.device)
        self.net.eval()


class LLaDA2(LLaDA2Family):
    """AO-ARM: logp[:, 0] the left-to-right order, logp[:, 1] right-to-left, logp[:, 2:] n random orders, the
    same orders for every row. MDM: the confidence-threshold policy of the checkpoint, n realisations per block."""

    checkpoint = "LLaDA2.0-mini"

    def banks(self, n_mc, types, nfes):
        out = []
        if "ao-arm" in types:
            n = n_mc["ao-arm"]
            out.append(Bank(f"traj-sample.ao.c{n}.s{SEED}", "ao", "ao", n_traj=n))
        if "mdm" in types:
            n = n_mc["mdm"]
            out += [Bank(f"traj-sample.nfe{m}.c{n}.s{SEED}", "nfe", "threshold", m, n_traj=n) for m in nfes]
        return out

    def load(self):
        super().load()
        n = SEQ_LEN
        q_idx = torch.arange(2 * n, device=self.device)[:, None]
        kv_idx = torch.arange(2 * n, device=self.device)[None, :]
        bd_bool = block_diffusion_mask(q_idx, kv_idx, BLOCK_SIZE, n)
        bd_additive = torch.zeros(2 * n, 2 * n, dtype=torch.bfloat16, device=self.device)
        bd_additive.masked_fill_(~bd_bool, float("-inf"))
        self.bd_additive = bd_additive.unsqueeze(0).unsqueeze(0)
        self.position_ids = torch.cat([torch.arange(n), torch.arange(n)]).unsqueeze(0).to(self.device)
        self.block_starts = torch.arange(NUM_BLOCKS, device=self.device) * BLOCK_SIZE

    def collect(self, bank, X):
        if bank.mode == "ao":
            gen = torch.Generator().manual_seed(SEED)
            orders = ([torch.arange(BLOCK_SIZE), torch.arange(BLOCK_SIZE - 1, -1, -1)]
                      + [torch.randperm(BLOCK_SIZE, generator=gen) for _ in range(bank.n_traj)])
        else:
            gen = torch.Generator(device=self.device).manual_seed(SEED)
        logp = []
        for x0 in X.split(BATCH):
            if bank.mode == "ao":
                lp = [self.ao_logp(x0, order) for order in orders]
            else:
                lp = [self.nfe_logp(x0, bank.nfe, gen) for _ in range(bank.n_traj)]
            logp.append(torch.stack(lp, 1).cpu().numpy())
        return {"logp": np.concatenate(logp)}

    def logits(self, xt, x0):
        """Logits at the positions of x_t, from the input [x_t, x_0] with the dFactory mask."""
        bsz = x0.shape[0]
        out = self.net(input_ids=torch.cat([xt, x0], dim=1),
                       attention_mask=self.bd_additive.expand(bsz, -1, -1, -1),
                       position_ids=self.position_ids.expand(bsz, -1))
        return out.logits[:, :SEQ_LEN]

    @torch.no_grad()
    def ao_logp(self, x0, order):
        """(bsz, NUM_BLOCKS) log p(block | order): one position of every block revealed per step, BLOCK_SIZE steps."""
        bsz = x0.shape[0]
        order = order.to(self.device)
        logp_accum = torch.zeros(bsz, NUM_BLOCKS, device=self.device)
        xt = x0.clone()
        all_block_pos = (self.block_starts.unsqueeze(1) + order.unsqueeze(0))  # (NUM_BLOCKS, BLOCK_SIZE)
        xt.scatter_(1, all_block_pos.reshape(-1).unsqueeze(0).expand(bsz, -1), MASK_ID)

        for s in range(BLOCK_SIZE):
            noisy_logits = self.logits(xt, x0)
            pos_this_step = self.block_starts + order[s]
            logp = torch.log_softmax(noisy_logits[:, pos_this_step, :].float(), dim=-1)
            logp_accum += logp.gather(-1, x0[:, pos_this_step].unsqueeze(-1)).squeeze(-1)
            xt[:, pos_this_step] = x0[:, pos_this_step]
        return logp_accum

    @torch.no_grad()
    def nfe_logp(self, x0, nfe, gen):
        """(bsz, NUM_BLOCKS) log p(block | one realisation of the threshold policy of generate()).

        At step k a guess token is sampled at every masked position (multinomial over the softmax: generate()
        samples even at temperature 0) and its probability is the confidence. If at least
        get_num_transfer_tokens(...)[k] positions have confidence > THRESHOLD, all of them are revealed,
        otherwise the most confident ones up to that number. The guess only chooses the positions: the
        revealed and scored token is the true one."""
        bsz = x0.shape[0]
        schedule = get_num_transfer_tokens(BLOCK_SIZE, nfe)

        xt = torch.full_like(x0, MASK_ID)
        is_masked = torch.ones(bsz, NUM_BLOCKS, BLOCK_SIZE, dtype=torch.bool, device=self.device)
        logp_accum = torch.zeros(bsz, NUM_BLOCKS, device=self.device)

        for step in range(nfe):
            if not is_masked.any():
                break
            noisy_logits = self.logits(xt, x0)  # (bsz, n, V)
            V = noisy_logits.shape[-1]
            block_logits = noisy_logits.view(bsz, NUM_BLOCKS, BLOCK_SIZE, V).float()

            probs = F.softmax(block_logits, dim=-1)
            flat_probs = probs.reshape(-1, V)
            guess_flat = torch.multinomial(flat_probs, 1, generator=gen).squeeze(-1)
            guess_prob = flat_probs.gather(-1, guess_flat.unsqueeze(-1)).squeeze(-1).view(bsz, NUM_BLOCKS, BLOCK_SIZE)

            confidence = torch.where(is_masked, guess_prob, torch.full_like(guess_prob, -float("inf")))
            high_conf_mask = confidence > THRESHOLD
            num_to_transfer = schedule[step]

            transfer_index = torch.zeros_like(is_masked)
            n_high = high_conf_mask.sum(dim=-1)  # (bsz, NUM_BLOCKS)
            n_masked = is_masked.sum(dim=-1)
            use_high_conf = n_high >= num_to_transfer

            # enough confident positions: reveal all of them
            transfer_index |= (high_conf_mask & use_high_conf.unsqueeze(-1))

            # not enough: the most confident ones, min(schedule, masked) of them
            need_topk = ~use_high_conf
            if need_topk.any():
                k_actual = torch.minimum(torch.full_like(n_masked, num_to_transfer), n_masked)
                for bi in range(bsz):
                    for blk in range(NUM_BLOCKS):
                        if not need_topk[bi, blk]:
                            continue
                        k = int(k_actual[bi, blk].item())
                        if k <= 0:
                            continue
                        _, idx = torch.topk(confidence[bi, blk], k=k)
                        transfer_index[bi, blk, idx] = True

            true_tok = x0.view(bsz, NUM_BLOCKS, BLOCK_SIZE)
            logp_full = F.log_softmax(block_logits, dim=-1)
            step_logp = torch.gather(logp_full, -1, true_tok.unsqueeze(-1)).squeeze(-1)
            logp_accum += (step_logp * transfer_index.float()).sum(dim=-1)

            xt_view = xt.view(bsz, NUM_BLOCKS, BLOCK_SIZE)
            xt_view[transfer_index] = true_tok[transfer_index]
            is_masked = is_masked & (~transfer_index)

        assert not is_masked.any(), "not every position is revealed at the end of the schedule"
        return logp_accum


class LingARM(LLaDA2Family):

    checkpoint = "Ling-mini-2.0"

    def banks(self, n_mc, types, nfes):
        return [Bank("ar", "ar")]

    @torch.no_grad()
    def collect(self, bank, X):
        tokens = np.zeros(X.shape, dtype=np.float32)
        for j in range(0, len(X), BATCH):
            x = X[j:j + BATCH]
            logp = torch.log_softmax(self.net(input_ids=x).logits[:, :-1].float(), dim=-1)
            tokens[j:j + len(x), 1:] = logp.gather(-1, x[:, 1:, None])[..., 0].cpu().numpy()
        return {"tokens": tokens}
