# KL-Budget Arbitrator

Minimal Python simulation of dynamic Softmax expert weighting using expected loss, log-loss variance, and `KL` divergence to the group consensus.

---

## Formulation

Given experts $p_1, \dots, p_n$ and target distribution $P_{\text{true}}$:

1. **Composite loss** ($\lambda = 0.3$):
   $$L_i = (1 - \lambda)\,\mathbb{E}_{P_{\text{true}}}\!\left[(p_i - P_{\text{true}})^2\right] + \lambda\,\mathbb{E}_{P_{\text{true}}}\!\left[-\log p_i\right]$$

2. **Log-loss variance** (penalizes brittle / overconfident tails):
   $$V_i = \operatorname{Var}_{P_{\text{true}}}\!\left(-\log p_i\right) = \mathbb{E}_{P_{\text{true}}}\!\left[\left(-\log p_i - \bar{\ell}_i\right)^2\right]$$

3. **Consensus agreement** (against $p_{\text{cons}} = \frac{1}{n}\sum_j p_j$):
   $$A_i = -D_{\text{KL}}\!\left(p_i \parallel p_{\text{cons}}\right)$$

4. **Softmax weights and mixture**:
   $$W_i = \frac{\exp(-\alpha L_i - \beta V_i + \gamma A_i)}{\sum_j \exp(-\alpha L_j - \beta V_j + \gamma A_j)}, \qquad p = \sum_i W_i\, p_i$$

---

## Simulation Results

3-expert bimodal Gaussian test (`kl_budget_arbitrator.py`):

| Expert | Loss $L_i$ | NLL Variance $V_i$ | $D_{\text{KL}}(p_i \parallel p_{\text{cons}})$ | `Loss only` ($\alpha=2$) | `KL-budget` ($\alpha=1, \beta=0.1, \gamma=2$) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Expert 0 (left mode) | `0.9444` | `7.1424` | `0.6353` | `0.4306` | `0.4083` |
| Expert 1 (broad right) | `0.8048` | `2.3877` | `0.7574` | `0.5693` | `0.5917` |
| Expert 2 (outlier) | `5.0441` | `103.5549` | `0.9779` | `0.0001` | `0.0000` |

![KL-Budget Arbitrator simulation](./kl_budget_arbitrator.png)

On this fixture, `D_KL(P_true || p)` is `0.1361` for `Loss only` and `0.1440` for `KL-budget`. Both cleanly suppress the overconfident outlier (Expert 2), while the variance penalty slightly shifts weight toward the broader Expert 1.

---

## Quickstart

```bash
git clone https://github.com/0Moon-Light/kl-budget-arbitrator.git
cd kl-budget-arbitrator
pip install numpy scipy matplotlib
python3 kl_budget_arbitrator.py
```

### Importing the weighting function

```python
import numpy as np
from kl_budget_arbitrator import compute_weights

losses = np.array([0.94, 0.80, 5.04])
variances = np.array([7.14, 2.39, 103.55])
agreements = np.array([-0.64, -0.76, -0.98])  # -KL(p_i || consensus)

weights = compute_weights(losses, variances, agreements, alpha=1.0, beta=0.1, gamma=2.0)
print(weights)
```

---

## License

MIT — see [`LICENSE`](./LICENSE).
