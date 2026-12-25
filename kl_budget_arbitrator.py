"""Toy simulation of dynamic Softmax expert weighting using loss, log-loss variance, and KL consensus."""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.special import softmax


def compute_weights(
    loss: np.ndarray,
    variance: np.ndarray,
    agreement: np.ndarray,
    alpha: float = 1.0,
    beta: float = 1.0,
    gamma: float = 2.0,
) -> np.ndarray:
    """Compute normalized Softmax weights for an ensemble of experts."""
    logits = -alpha * loss - beta * variance + gamma * agreement
    return softmax(logits)


def kl_divergence(p: np.ndarray, q: np.ndarray, dx: float, eps: float = 1e-12) -> float:
    return float(np.sum(p * np.log((p + eps) / (q + eps)) * dx))


def run_simulation(out_path: Path | None = None) -> dict[str, object]:
    x = np.linspace(-5, 5, 500)
    dx = float(x[1] - x[0])
    eps = 1e-12

    # True target distribution: bimodal Gaussian mixture.
    p_true = 0.6 * norm.pdf(x, loc=-1.0, scale=0.8) + 0.4 * norm.pdf(x, loc=2.0, scale=0.6)
    p_true /= np.sum(p_true * dx)

    # Three synthetic experts.
    p_experts = np.vstack([
        norm.pdf(x, loc=-0.8, scale=0.9),   # Expert 0: covers left mode
        norm.pdf(x, loc=1.5, scale=1.2),    # Expert 1: broad right-shifted
        norm.pdf(x, loc=-3.0, scale=0.5),   # Expert 2: sharp outlier
    ])
    p_experts /= np.sum(p_experts * dx, axis=1, keepdims=True)

    p_consensus = np.mean(p_experts, axis=0)
    p_consensus /= np.sum(p_consensus * dx)

    lam = 0.3
    n_experts = len(p_experts)
    loss = np.zeros(n_experts)
    variance = np.zeros(n_experts)
    agreement = np.zeros(n_experts)

    for i in range(n_experts):
        nll_x = -np.log(p_experts[i] + eps)
        nll_mean = float(np.sum(p_true * nll_x * dx))
        mse = float(np.sum(p_true * (p_experts[i] - p_true) ** 2 * dx))

        loss[i] = (1.0 - lam) * mse + lam * nll_mean
        variance[i] = float(np.sum(p_true * (nll_x - nll_mean) ** 2 * dx))
        agreement[i] = -kl_divergence(p_experts[i], p_consensus, dx, eps)

    w_loss = compute_weights(loss, variance, agreement, alpha=2.0, beta=0.0, gamma=0.0)
    w_risk = compute_weights(loss, variance, agreement, alpha=1.0, beta=0.1, gamma=0.0)
    w_kl = compute_weights(loss, variance, agreement, alpha=1.0, beta=0.1, gamma=2.0)

    p_loss = w_loss @ p_experts
    p_kl = w_kl @ p_experts

    results = {
        "loss": loss,
        "variance": variance,
        "kl_to_consensus": -agreement,
        "w_loss": w_loss,
        "w_risk": w_risk,
        "w_kl": w_kl,
        "kl_true_loss_only": kl_divergence(p_true, p_loss, dx, eps),
        "kl_true_kl_budget": kl_divergence(p_true, p_kl, dx, eps),
    }

    if out_path is not None:
        _plot_results(x, p_true, p_experts, p_consensus, p_loss, p_kl, results, out_path)

    return results


def _plot_results(
    x: np.ndarray,
    p_true: np.ndarray,
    p_experts: np.ndarray,
    p_consensus: np.ndarray,
    p_loss: np.ndarray,
    p_kl: np.ndarray,
    results: dict[str, object],
    out_path: Path,
) -> None:
    plt.style.use("dark_background")
    plt.rcParams.update({
        "font.sans-serif": "DejaVu Sans",
        "font.size": 10,
        "axes.edgecolor": "#30363d",
        "axes.linewidth": 1.0,
    })

    fig, axs = plt.subplots(2, 2, figsize=(12.5, 8.2), facecolor="#0d1117")
    for ax in axs.flat:
        ax.set_facecolor("#0d1117")
        ax.grid(True, linestyle="--", alpha=0.18, color="#8b949e")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Panel 1: distributions
    axs[0, 0].plot(x, p_true, "--", color="#f0f6fc", linewidth=2.0, label="Target P_true")
    axs[0, 0].plot(x, p_experts[0], color="#c9d1d9", linewidth=1.6, label="Expert 0 (left mode)")
    axs[0, 0].plot(x, p_experts[1], color="#8b949e", linewidth=1.6, label="Expert 1 (broad right)")
    axs[0, 0].plot(x, p_experts[2], color="#484f58", linewidth=1.6, linestyle="-.", label="Expert 2 (outlier)")
    axs[0, 0].plot(x, p_consensus, ":", color="#6e7681", linewidth=1.3, label="Consensus mean")
    axs[0, 0].set_title("1. Expert Distributions", color="#f0f6fc", pad=8)
    axs[0, 0].set_xlabel("x", color="#c9d1d9")
    axs[0, 0].set_ylabel("Density", color="#c9d1d9")
    axs[0, 0].legend(facecolor="#161b22", edgecolor="#30363d", labelcolor="#c9d1d9", fontsize=8.5)

    # Panel 2: metrics (log scale helpful since outlier variance is huge)
    idx = np.arange(3)
    w = 0.25
    axs[0, 1].bar(idx - w, results["loss"], w, label="Loss L_i", color="#f0f6fc")
    axs[0, 1].bar(idx, results["variance"], w, label="NLL Variance V_i", color="#8b949e")
    axs[0, 1].bar(idx + w, results["kl_to_consensus"], w, label="KL(p_i || consensus)", color="#484f58")
    axs[0, 1].set_xticks(idx)
    axs[0, 1].set_xticklabels(["Expert 0", "Expert 1", "Expert 2"])
    axs[0, 1].set_title("2. Arbitration Components (lower is better)", color="#f0f6fc", pad=8)
    axs[0, 1].legend(facecolor="#161b22", edgecolor="#30363d", labelcolor="#c9d1d9", fontsize=8.5)

    # Panel 3: weights
    axs[1, 0].bar(idx - w, results["w_loss"], w, label="Loss only (a=2, b=0, g=0)", color="#484f58")
    axs[1, 0].bar(idx, results["w_risk"], w, label="Loss + var (a=1, b=0.1, g=0)", color="#8b949e")
    axs[1, 0].bar(idx + w, results["w_kl"], w, label="KL-budget (a=1, b=0.1, g=2)", color="#f0f6fc")
    axs[1, 0].set_xticks(idx)
    axs[1, 0].set_xticklabels(["Expert 0", "Expert 1", "Expert 2"])
    axs[1, 0].set_ylim(0, 1.05)
    axs[1, 0].set_ylabel("Softmax weight", color="#c9d1d9")
    axs[1, 0].set_title("3. Resulting Expert Weights", color="#f0f6fc", pad=8)
    axs[1, 0].legend(facecolor="#161b22", edgecolor="#30363d", labelcolor="#c9d1d9", fontsize=8.5)

    # Panel 4: combined prediction
    axs[1, 1].plot(x, p_true, "--", color="#f0f6fc", linewidth=2.0, label="Target P_true")
    axs[1, 1].plot(x, p_loss, "-.", color="#8b949e", linewidth=1.8, label="Loss only")
    axs[1, 1].plot(x, p_kl, "-", color="#c9d1d9", linewidth=2.0, label="KL-budget")
    axs[1, 1].set_title("4. Combined Predictive Distribution", color="#f0f6fc", pad=8)
    axs[1, 1].set_xlabel("x", color="#c9d1d9")
    axs[1, 1].set_ylabel("Density", color="#c9d1d9")
    axs[1, 1].legend(facecolor="#161b22", edgecolor="#30363d", labelcolor="#c9d1d9", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=220, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    out_img = Path(__file__).with_name("kl_budget_arbitrator.png")
    res = run_simulation(out_img)
    print("loss:", np.round(res["loss"], 4))
    print("variance:", np.round(res["variance"], 4))
    print("kl_to_consensus:", np.round(res["kl_to_consensus"], 4))
    print("w_loss:", np.round(res["w_loss"], 4))
    print("w_risk:", np.round(res["w_risk"], 4))
    print("w_kl:", np.round(res["w_kl"], 4))
    print(f"KL(P_true || loss_only): {res['kl_true_loss_only']:.4f}")
    print(f"KL(P_true || kl_budget): {res['kl_true_kl_budget']:.4f}")
    print(f"saved: {out_img.name}")


if __name__ == "__main__":
    main()
