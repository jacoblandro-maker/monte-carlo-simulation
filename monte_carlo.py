"""
Monte Carlo simulation model for financial projections.

Usage:
    sim = MonteCarloSimulation(n_simulations=10000)
    sim.add_input("revenue_growth", "normal", mean=0.08, std=0.03)
    sim.add_input("cost_ratio", "uniform", low=0.55, high=0.70)
    sim.run(projection_fn)
    sim.summary()
    sim.plot()
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from dataclasses import dataclass, field
from typing import Callable
import warnings

warnings.filterwarnings("ignore")


DISTRIBUTIONS = {
    "normal":      lambda rng, p, n: rng.normal(p["mean"], p["std"], n),
    "lognormal":   lambda rng, p, n: rng.lognormal(p["mean"], p["std"], n),
    "uniform":     lambda rng, p, n: rng.uniform(p["low"], p["high"], n),
    "triangular":  lambda rng, p, n: rng.triangular(p["low"], p["mode"], p["high"], n),
    "beta":        lambda rng, p, n: rng.beta(p["alpha"], p["beta"], n),
    "poisson":     lambda rng, p, n: rng.poisson(p["lam"], n).astype(float),
}


@dataclass
class InputVariable:
    name: str
    distribution: str
    params: dict


@dataclass
class SimulationResults:
    outputs: np.ndarray
    input_samples: dict
    label: str = "Output"

    def percentile(self, p):
        return np.percentile(self.outputs, p)

    def var(self, confidence=0.95):
        """Value at Risk — loss not exceeded at given confidence level."""
        return self.percentile((1 - confidence) * 100)

    def cvar(self, confidence=0.95):
        """Conditional VaR (Expected Shortfall)."""
        cutoff = self.var(confidence)
        tail = self.outputs[self.outputs <= cutoff]
        return tail.mean() if len(tail) else cutoff

    def summary(self):
        o = self.outputs
        print(f"\n{'='*50}")
        print(f"  Monte Carlo Results — {self.label}")
        print(f"{'='*50}")
        print(f"  Simulations : {len(o):,}")
        print(f"  Mean        : {o.mean():>14,.2f}")
        print(f"  Std Dev     : {o.std():>14,.2f}")
        print(f"  Min         : {o.min():>14,.2f}")
        print(f"  5th pct     : {self.percentile(5):>14,.2f}")
        print(f"  25th pct    : {self.percentile(25):>14,.2f}")
        print(f"  Median      : {self.percentile(50):>14,.2f}")
        print(f"  75th pct    : {self.percentile(75):>14,.2f}")
        print(f"  95th pct    : {self.percentile(95):>14,.2f}")
        print(f"  Max         : {o.max():>14,.2f}")
        print(f"  VaR (95%)   : {self.var(0.95):>14,.2f}")
        print(f"  CVaR (95%)  : {self.cvar(0.95):>14,.2f}")
        prob_positive = (o > 0).mean() * 100
        print(f"  P(> 0)      : {prob_positive:>13.1f}%")
        print(f"{'='*50}\n")

    def plot(self, bins=80, figsize=(14, 10)):
        o = self.outputs
        p5, p50, p95 = self.percentile(5), self.percentile(50), self.percentile(95)

        fig = plt.figure(figsize=figsize)
        fig.suptitle(f"Monte Carlo Simulation — {self.label}", fontsize=14, fontweight="bold")
        gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.3)

        # 1. Output distribution
        ax1 = fig.add_subplot(gs[0, :])
        n, edges, patches = ax1.hist(o, bins=bins, color="#4C72B0", alpha=0.75, edgecolor="white", linewidth=0.3)
        for patch, left in zip(patches, edges[:-1]):
            if left < p5 or left > p95:
                patch.set_facecolor("#C44E52")
                patch.set_alpha(0.6)
        ax1.axvline(p5,  color="#C44E52", linestyle="--", linewidth=1.5, label=f"5th pct: {p5:,.0f}")
        ax1.axvline(p50, color="#55A868", linestyle="-",  linewidth=2.0, label=f"Median: {p50:,.0f}")
        ax1.axvline(p95, color="#C44E52", linestyle="--", linewidth=1.5, label=f"95th pct: {p95:,.0f}")
        ax1.axvline(o.mean(), color="orange", linestyle=":", linewidth=1.5, label=f"Mean: {o.mean():,.0f}")
        ax1.set_xlabel(self.label)
        ax1.set_ylabel("Frequency")
        ax1.set_title("Output Distribution")
        ax1.legend(fontsize=9)
        ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x):,}"))

        # 2. Cumulative distribution (S-curve)
        ax2 = fig.add_subplot(gs[1, 0])
        sorted_o = np.sort(o)
        cdf = np.arange(1, len(sorted_o) + 1) / len(sorted_o)
        ax2.plot(sorted_o, cdf * 100, color="#4C72B0", linewidth=1.5)
        ax2.axvline(p5,  color="#C44E52", linestyle="--", linewidth=1, alpha=0.7)
        ax2.axvline(p50, color="#55A868", linestyle="-",  linewidth=1.5, alpha=0.8)
        ax2.axvline(p95, color="#C44E52", linestyle="--", linewidth=1, alpha=0.7)
        ax2.fill_betweenx([0, 100], p5, p95, alpha=0.1, color="#4C72B0")
        ax2.set_xlabel(self.label)
        ax2.set_ylabel("Cumulative Probability (%)")
        ax2.set_title("Cumulative Distribution (S-Curve)")
        ax2.set_ylim(0, 100)
        ax2.grid(True, alpha=0.3)

        # 3. Convergence of mean
        ax3 = fig.add_subplot(gs[1, 1])
        running_mean = np.cumsum(o) / np.arange(1, len(o) + 1)
        ax3.plot(running_mean, color="#4C72B0", linewidth=1, alpha=0.8)
        ax3.axhline(o.mean(), color="orange", linestyle="--", linewidth=1.5, label=f"Final mean: {o.mean():,.0f}")
        ax3.set_xlabel("Number of Simulations")
        ax3.set_ylabel(f"Running Mean of {self.label}")
        ax3.set_title("Convergence of Mean")
        ax3.legend(fontsize=9)
        ax3.grid(True, alpha=0.3)
        ax3.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x):,}"))

        plt.savefig("monte_carlo_results.png", dpi=150, bbox_inches="tight")
        plt.show()
        print("Plot saved to monte_carlo_results.png")


class MonteCarloSimulation:
    def __init__(self, n_simulations: int = 10_000, seed: int = None):
        self.n = n_simulations
        self.rng = np.random.default_rng(seed)
        self.inputs: list[InputVariable] = []
        self.results: SimulationResults = None

    def add_input(self, name: str, distribution: str, **params):
        if distribution not in DISTRIBUTIONS:
            raise ValueError(f"Unknown distribution '{distribution}'. Choose from: {list(DISTRIBUTIONS)}")
        self.inputs.append(InputVariable(name, distribution, params))
        return self

    def _sample_inputs(self) -> dict:
        return {
            iv.name: DISTRIBUTIONS[iv.distribution](self.rng, iv.params, self.n)
            for iv in self.inputs
        }

    def run(self, projection_fn: Callable[..., np.ndarray], output_label: str = "Output") -> SimulationResults:
        samples = self._sample_inputs()
        outputs = projection_fn(**samples)
        outputs = np.asarray(outputs, dtype=float)
        self.results = SimulationResults(outputs, samples, label=output_label)
        return self.results

    def sensitivity_analysis(self, top_n: int = None):
        if self.results is None:
            raise RuntimeError("Run the simulation first.")
        correlations = {
            name: np.corrcoef(samples, self.results.outputs)[0, 1]
            for name, samples in self.results.input_samples.items()
        }
        ranked = sorted(correlations.items(), key=lambda x: abs(x[1]), reverse=True)
        if top_n:
            ranked = ranked[:top_n]

        names = [r[0] for r in ranked]
        corrs = [r[1] for r in ranked]
        colors = ["#C44E52" if c < 0 else "#4C72B0" for c in corrs]

        fig, ax = plt.subplots(figsize=(8, max(3, len(names) * 0.5 + 1)))
        bars = ax.barh(names, corrs, color=colors, alpha=0.8, edgecolor="white")
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Pearson Correlation with Output")
        ax.set_title("Sensitivity Analysis (Tornado Chart)")
        for bar, val in zip(bars, corrs):
            ax.text(val + (0.01 if val >= 0 else -0.01), bar.get_y() + bar.get_height() / 2,
                    f"{val:.3f}", va="center", ha="left" if val >= 0 else "right", fontsize=9)
        ax.set_xlim(-1.1, 1.1)
        ax.grid(True, axis="x", alpha=0.3)
        plt.tight_layout()
        plt.savefig("monte_carlo_sensitivity.png", dpi=150, bbox_inches="tight")
        plt.show()
        print("Sensitivity plot saved to monte_carlo_sensitivity.png")
        return dict(ranked)


# ---------------------------------------------------------------------------
# Example: 5-year NPV projection for a business
# ---------------------------------------------------------------------------

def npv_projection(
    initial_revenue,
    revenue_growth,
    cost_ratio,
    discount_rate,
    capex,
    tax_rate,
):
    years = 5
    npv = -capex  # year-0 outlay
    revenue = initial_revenue
    for year in range(1, years + 1):
        revenue = revenue * (1 + revenue_growth)
        ebitda = revenue * (1 - cost_ratio)
        nopat = ebitda * (1 - tax_rate)
        npv += nopat / (1 + discount_rate) ** year
    return npv


if __name__ == "__main__":
    sim = MonteCarloSimulation(n_simulations=50_000, seed=42)

    sim.add_input("initial_revenue", "normal",    mean=5_000_000, std=300_000)
    sim.add_input("revenue_growth",  "triangular", low=0.02, mode=0.07, high=0.15)
    sim.add_input("cost_ratio",      "normal",    mean=0.62, std=0.04)
    sim.add_input("discount_rate",   "uniform",   low=0.08, high=0.14)
    sim.add_input("capex",           "lognormal", mean=14.8, std=0.2)   # ~$2.7M ± spread
    sim.add_input("tax_rate",        "uniform",   low=0.21, high=0.28)

    results = sim.run(npv_projection, output_label="5-Year NPV ($)")

    results.summary()
    results.plot()
    sim.sensitivity_analysis()
