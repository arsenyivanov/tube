<h1 align="center">TUBE: Tangent Upper Bound on Evidence<br>for Discrete Diffusion Language Models</h1>

<div align="center">

**[Arseny Ivanov](https://scholar.google.com/citations?user=lvr79TEAAAAJ&hl=ru)**<sup>1,2,3</sup>,
**[Sergei Kholkin](https://scholar.google.com/citations?user=KwhztSMAAAAJ&hl=en)**<sup>2</sup>,
**[Vladislav Gromadskii](https://www.researchgate.net/profile/Vladislav-Gromadskii)**<sup>2</sup>, <br>
**[Grigoriy Ksenofontov](https://scholar.google.com/citations?user=e0mirzYAAAAJ&hl=ru)**<sup>2,4</sup>,
**[Ivan Oseledets](https://scholar.google.com/citations?user=5kMqBQEAAAAJ&hl=en)**<sup>1,2</sup>,
**[Alexander Korotin](https://scholar.google.com/citations?user=1rIIvjAAAAAJ&hl=ru)**<sup>2,1</sup>

<sup>1</sup>AXXX &nbsp; <sup>2</sup>Applied AI Institute &nbsp; <sup>3</sup>HSE University &nbsp; <sup>4</sup>MIRAI

[![arXiv](https://img.shields.io/badge/arXiv-2605.24292-B31B1B?style=flat&logo=arxiv)](https://arxiv.org/abs/2605.24292)
[![Project Page](https://img.shields.io/badge/🌐_Project_Page-blue?style=flat)](https://arseny5.github.io/tube/)

</div>

## News
- **[2026-09]** Our paper is accepted in [NeurIPS](https://neurips.cc/) 2026 Main Track Conference

## Official Code Repository

<p align="center">
  <img src="assets/method.png" width="88%">
</p>

**Overview of TUBE.** *Left:* the log-likelihood of masked / any-order diffusion models is intractable, as it marginalizes over all latent generation orders. *Right:* TUBE is a tractable upper bound that, together with the ELBO, two-sidedly localizes the true log-likelihood, ELBO(x) ≤ log p(x) ≤ TUBE(x).

## Reproducing the experiments

### 1. Prepare the checkpoints and evaluation data

```bash
conda create -n tube python=3.11 -y
conda activate tube
python -m pip install -r requirements.txt

hf download kuleshov-group/ar-noeos-owt --local-dir checkpoints/owt/ar
hf download kuleshov-group/mdlm-owt --local-dir checkpoints/owt/mdlm
for size in 4 8 16; do
  hf download "kuleshov-group/bd3lm-owt-block_size${size}" --local-dir "checkpoints/owt/bd3lm_bs${size}"
done
for model in LLaDA2.0-mini Ling-mini-2.0; do
  hf download "inclusionAI/$model" --local-dir "checkpoints/llada2/$model"
done
```

For LM1B, place each checkpoint under `checkpoints/lm1b/`:

| Models | Files relative to `checkpoints/lm1b/` |
| --- | --- |
| ARM and BD3-LM trained for this paper | `ar/best.ckpt`, `bd3lm_bs4/best.ckpt`, `bd3lm_bs8/best.ckpt`, `bd3lm_bs16/best.ckpt` |
| [rev_udm checkpoints](https://github.com/samsongourevitch/rev_udm#revisited-uniform-diffusion-models) | `udm/udlm_elbo_mean.ckpt`, `audm/audlm_elbo_mean.ckpt`, `mdm_revudm/mdlm_elbo_mean.ckpt` |

```bash
python prepare_data.py --datasets owt lm1b
```

### 2. Collect log-likelihoods

The collector creates `banks/` on the first run. Set `gpus` to the GPU IDs you want to use (for example, `0,1,2,3`).

```bash
gpus=0

# ARM and BD3-LM on OWT and LM1B
for dataset in owt lm1b; do
  for model in ar bd3lm_bs4 bd3lm_bs8 bd3lm_bs16; do
    python collect_likelihoods.py --model "$model" --dataset "$dataset" --gpus "$gpus"
  done
done

# Full-sequence models: 100 sequences per experiment
python collect_likelihoods.py --model mdlm --dataset owt --n-seq 100 --gpus "$gpus"
for model in udm audm mdm_revudm; do
  python collect_likelihoods.py --model "$model" --dataset lm1b --n-seq 100 --gpus "$gpus"
done

# LLaDA2 and its Ling ARM baseline on OWT
for model in llada2_mini ling_mini; do
  python collect_likelihoods.py --model "$model" --dataset owt --gpus "$gpus"
done
```

### 3. Compute the tables and figures

| Notebook | What it computes |
| --- | --- |
| [bd3lm.ipynb](notebooks/bd3lm.ipynb) | ARM perplexity and BD3-LM likelihood bounds on OWT and LM1B, with exact likelihoods for block sizes 4 and 8. |
| [llada2.ipynb](notebooks/llada2.ipynb) | LLaDA2 perplexity bounds on OWT, the Ling ARM baseline, and the effect of the sampling budget (Table 4, Figure 3). |
| [mdlm.ipynb](notebooks/mdlm.ipynb) | MDLM perplexity bounds on OWT for AO-ARM and for MDM with 128 or 512 function evaluations (Table 5). |
| [udlm.ipynb](notebooks/udlm.ipynb) | TUBE, ELBO_K, and ELBO perplexity estimates for UDM, AUDM, and MDM on LM1B (Table 8). |

## Citing

If you find this work useful, please cite:

```bibtex
@article{ivanov2026tube,
  title   = {TUBE: Tangent Upper Bound on Evidence for Discrete Diffusion Language Models},
  author  = {Ivanov, Arseny and Kholkin, Sergei and Gromadskii, Vladislav and
             Ksenofontov, Grigoriy and Oseledets, Ivan and Korotin, Alexander},
  journal = {arXiv preprint arXiv:2605.24292},
  year    = {2026}
}
```
