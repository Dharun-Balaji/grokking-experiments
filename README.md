# Grokking Beyond Ideal Assumptions

Empirical follow-up to Xu, Vardi, and Safran, *To Grok Grokking: Provable Grokking in Ridge Regression* (ICML 2026, [arXiv:2601.19791](https://arxiv.org/abs/2601.19791)).

The paper proves grokking for realizable ridge regression and studies a two-layer ReLU network with a zero teacher. This repository contains three small PyTorch experiments that probe nearby settings:

1. Label noise in agnostic ridge regression.
2. GD vs. AdamW under matched effective weight decay.
3. Two-layer ReLU networks trained on zero and non-zero ReLU teachers.

The results are single-seed, fixed-horizon runs. They are exploratory and should not be read as proofs. See [Limitations](#limitations).

## 1. Label noise in agnostic ridge regression

Setup: `n = 100`, `m = 1000`, Gaussian features scaled by `1/√m`, normalized teacher `θ*`, labels `y = Xθ* + σξ ξ`. Training uses GD with learning rate 1 and weight decay `λ` for 50k steps. Following the paper, `t1` is the last step with train MSE at least 0.01 and `t2` is the first step with excess population risk at most 0.01, where excess risk is `‖θ − θ*‖² / m`.

![Agnostic ridge label-noise phase boundary](figures/agnostic_phase.png)

| `σξ` | `t2` at `λ = 1e-4` | `1e-3` | `3e-3` | `1e-2` | `1e-1` |
|---:|---:|---:|---:|---:|---:|
| 0.0 | 22970 | 2300 | 770 | 230 | 30 |
| 0.1 | 23440 | 2340 | 780 | 230 | 30 |
| 0.25 | 27050 | 2600 | 830 | 240 | 30 |
| 0.5 | ∞ | ∞ | ∞ | 260 | 30 |

- With no label noise, `t2` tracks the reference `2.3/λ` within 0.4% over `λ ∈ [1e-4, 1e-2]`.
- Weak noise (`σξ = 0.1`) changes `t2` by about 2%; `σξ = 0.25` delays it by 13–18%.
- For `σξ = 0.5`, `t2 = ∞` and the minimum excess risk stays above 0.01 for all `λ ≤ 3e-3` (`0.01208` at `λ = 3e-3`). At `λ = 1e-2`, `t2 = 260` and the minimum risk is `0.00529`. The boundary is therefore bracketed between `3e-3` and `1e-2`, not resolved more finely.
- In the strong-decay regime the training MSE never falls below 0.01 (`t1 = 49990`, the final evaluation), because weight decay prevents fitting the noise. This is a threshold effect; see [Limitations](#limitations).

Full grid: [`results/experiment_a.csv`](results/experiment_a.csv).

## 2. GD vs. AdamW under matched effective decay

Same ridge problem. GD uses learning rate 1.0; AdamW uses learning rate `1e-2` with decoupled weight decay. Runs use 40k steps and seed 7. `t2` is plotted against effective per-step decay `ηλ`. GD covers six values; AdamW covers five matched values from `1e-4` to `3e-3`.

![GD and AdamW scaling under matched effective decay](figures/adamw_scaling.png)

| Optimizer | `α` in `t2 ∝ (ηλ)^−α` | `t2` at `ηλ = 1e-4, 2e-4, 3e-4, 1e-3, 3e-3` | extra point at `1e-2` |
|---|---:|---|---:|
| GD | 0.982 | 22450, 11250, 7500, 2250, 750 | 250 |
| AdamW | 0.986 | 22800, 11400, 7650, 2300, 800 | not run |

On the five matched points, AdamW is 1.3–6.7% slower than GD.

This is consistent with the null-space structure of ridge regression. For a parameter split `θ = θ∥ + θ⊥` into the row space of `X` and its orthogonal complement, data gradients vanish in the null space. Both SGD and AdamW then update the null-space component as `θ⊥ ← (1 − ηλ) θ⊥`, so its contribution to `t2` scales with `(ηλ)^−1` for either optimizer. The data-subspace dynamics are not identical in general; the match here is empirical over five points.

Full table: [`results/experiment_b.csv`](results/experiment_b.csv).

## 3. Two-layer ReLU with zero and non-zero ReLU teachers

Both layers are trained with SGD (`lr = 8e-3`, weight decay `λ`, gradient norm clipped at 10), `d = 20`, `n = 300`, `m = 1000`, `ν = 1.5`, 45k steps, seed 11. The `k = 0` teacher is the zero function. For `k > 0`, the teacher is `y(x) = Σ_j ReLU(x · w_j*) / √k` with unit rows `w_j*`. Minimum test MSE is measured on 2000 held-out points. Thresholds are `t2 ≤ 0.01` and minimum test MSE ≤ 0.01.

![Two-layer ReLU results for zero and non-zero teachers](figures/relu_teachers.png)

| `k` | `α` | `t2` at `λ = 3e-3, 1e-2, 2e-2, 3e-2, 1e-1` | minimum test MSE over the same grid |
|---:|---:|---|---|
| 0 | 0.899 | 13900, 4400, 2300, 1600, 600 | 0.00051, 0, 0, 0, 0 |
| 1 | 0.727 (3 points) | ∞, 28300, 16600, 12800, ∞ | 0.02894, 0.00136, 0.00155, 0.00341, 0.03354 |
| 3 | — (1 point) | ∞, ∞, 35300, ∞, ∞ | 0.03022, 0.01041, 0.00911, 0.01577, 0.05568 |

- The zero teacher gives the expected clean scaling and test MSE converging to zero.
- With a 1-ReLU teacher, test MSE is U-shaped in `λ`: `λ = 3e-3` is too slow within the 45k-step budget, `λ ∈ [1e-2, 3e-2]` generalizes, and `λ = 0.1` over-decays.
- With a 3-ReLU teacher, only `λ = 0.02` crosses the threshold, and only by `0.00089` (`0.00911` versus `0.01041` at `λ = 0.01`). This is a narrow, threshold-sensitive window.
- For `k = 1`, only three of the five `t2` values are finite, so `α = 0.727` is a three-point fit. For `k = 3`, a single finite point cannot define an exponent.
- `k = 0` test MSE reaches exactly zero at larger `λ` and is plotted at `10^-12` on the log axis.

Full table: [`results/experiment_c.csv`](results/experiment_c.csv).

## Limitations

- **Single seed.** Results use seeds 42, 7, and 11 for the three experiments. No confidence intervals are reported. The borderline ReLU points, especially `k = 3` at `λ = 1e-2` vs. `2e-2`, need repeated runs.
- **Finite horizon.** `t2 = ∞` means the threshold was not reached within 50k, 40k, or 45k steps. These values are right-censored; fitted exponents exclude them, which can bias `α`.
- **Label-noise threshold.** With label noise, the training MSE has an irreducible floor of roughly `σξ²`. Once weight decay suppresses noise memorization, `train MSE < 0.01` never occurs. Thus `t1` at the horizon for strong noise is not evidence about clean-label interpolation. Measuring a grokking window under label noise would require a noise-floor-adjusted `t1`.
- **Different hyperparameters.** The ReLU experiment uses a different learning rate, width, sample size, and initialization scale from the paper's Section 5.3. It is an extension, not a direct replication.
- **Five matched AdamW points.** AdamW does not cover the largest GD effective decay `ηλ = 1e-2`, so the tail of the scaling comparison rests on GD alone.
- **Reference line.** `2.3/λ` is an empirical reference for the noiseless scaling, not an exact prediction of Theorem 4.2.

## Reproducing

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebook.ipynb
```

The notebook runs on CUDA and writes the figures to `figures/` and the CSV tables to `results/`. A full run took about an hour on a Colab GPU. CPU execution is much slower. The committed figures and CSVs come from the original GPU runs; notebook outputs were cleared during cleanup.

## Repository layout

```text
notebook.ipynb
figures/
  agnostic_phase.png
  adamw_scaling.png
  relu_teachers.png
results/
  experiment_a.csv
  experiment_b.csv
  experiment_c.csv
```

## Reference

Mingyue Xu, Gal Vardi, and Itay Safran. *To Grok Grokking: Provable Grokking in Ridge Regression.* ICML 2026. arXiv:2601.19791.
