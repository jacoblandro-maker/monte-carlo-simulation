"""
Odfjell SE (ODF.OL) — 5-Year DCF Valuation with Monte Carlo Simulation

Pulls live financials from Yahoo Finance, runs 50,000 DCF simulations,
and outputs a probability distribution of fair value vs. current price.

Run: python3 odfjell_dcf.py
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import yfinance as yf
import sys
import os

sys.path.insert(0, os.path.expanduser("~"))
from monte_carlo import MonteCarloSimulation


# ---------------------------------------------------------------------------
# 1. Pull live financials from Yahoo Finance
# ---------------------------------------------------------------------------

def fetch_financials(ticker="ODF.OL"):
    print(f"Fetching live financials for {ticker}...")
    stock = yf.Ticker(ticker)
    info  = stock.info

    income   = stock.income_stmt
    cashflow = stock.cash_flow
    balance  = stock.balance_sheet
    col      = income.columns[0]   # most recent fiscal year

    # Core financials (reported in USD)
    base_revenue   = income.loc["Total Revenue",        col]
    base_ebitda    = income.loc["EBITDA",               col]
    capex          = abs(cashflow.loc["Capital Expenditure", col])
    net_debt       = balance.loc["Net Debt",            col]
    shares         = info["sharesOutstanding"]
    price_nok      = info["currentPrice"]

    # NOK → USD conversion
    fx             = yf.Ticker("NOKUSD=X").fast_info["lastPrice"]
    price_usd      = price_nok * fx

    ebitda_margin  = base_ebitda / base_revenue
    capex_ratio    = capex / base_revenue

    data = {
        "base_revenue":   base_revenue,
        "ebitda_margin":  ebitda_margin,
        "capex_ratio":    capex_ratio,
        "net_debt":       net_debt,
        "shares":         shares,
        "price_nok":      price_nok,
        "price_usd":      price_usd,
        "fx_nokusd":      fx,
    }

    print(f"\n{'='*55}")
    print(f"  Odfjell SE — Live Financials Snapshot")
    print(f"{'='*55}")
    print(f"  Base Revenue     : ${base_revenue/1e6:>8.1f}M")
    print(f"  EBITDA Margin    : {ebitda_margin*100:>8.1f}%")
    print(f"  CapEx / Revenue  : {capex_ratio*100:>8.1f}%")
    print(f"  Net Debt         : ${net_debt/1e6:>8.1f}M")
    print(f"  Shares Out.      : {shares/1e6:>8.1f}M")
    print(f"  Current Price    : NOK {price_nok:.2f}  /  ${price_usd:.2f} USD")
    print(f"  NOK/USD Rate     : {fx:.5f}")
    print(f"{'='*55}\n")

    return data


# ---------------------------------------------------------------------------
# 2. DCF projection function (called 50,000 times by Monte Carlo)
# ---------------------------------------------------------------------------

def build_dcf_fn(base_revenue, net_debt, shares):
    """Returns a closure that captures the fixed financial anchors."""

    def dcf_projection(revenue_growth, ebitda_margin, wacc, terminal_growth, capex_ratio, tax_rate):
        """
        Returns intrinsic equity value per share (USD) for one simulation.
        revenue_growth, ebitda_margin, etc. are numpy arrays of length n_simulations.
        """
        n = len(revenue_growth)
        pv_fcf = np.zeros(n)
        revenue = np.full(n, base_revenue, dtype=float)

        for year in range(1, 6):  # 5-year explicit forecast
            revenue  = revenue * (1 + revenue_growth)
            ebitda   = revenue * ebitda_margin
            nopat    = ebitda * (1 - tax_rate)           # tax shield simplified on EBITDA
            capex    = revenue * capex_ratio
            fcf      = nopat - capex
            pv_fcf  += fcf / (1 + wacc) ** year

        # Terminal value (Gordon Growth on year-5 FCF)
        fcf_terminal = revenue * ebitda_margin * (1 - tax_rate) - revenue * capex_ratio
        terminal_val = fcf_terminal * (1 + terminal_growth) / np.maximum(wacc - terminal_growth, 0.001)
        pv_terminal  = terminal_val / (1 + wacc) ** 5

        enterprise_value = pv_fcf + pv_terminal
        equity_value     = enterprise_value - net_debt           # subtract net debt
        price_per_share  = equity_value / shares                 # USD per share

        return price_per_share

    return dcf_projection


# ---------------------------------------------------------------------------
# 3. Plot results
# ---------------------------------------------------------------------------

def plot_results(outputs, current_price_usd, current_price_nok, fx, ticker="ODF.OL"):
    p5   = np.percentile(outputs, 5)
    p25  = np.percentile(outputs, 25)
    p50  = np.percentile(outputs, 50)
    p75  = np.percentile(outputs, 75)
    p95  = np.percentile(outputs, 95)
    mean = outputs.mean()
    prob_undervalued = (outputs > current_price_usd).mean() * 100

    fig = plt.figure(figsize=(15, 11))
    fig.suptitle(f"Odfjell SE ({ticker}) — 5-Year DCF Monte Carlo Valuation",
                 fontsize=14, fontweight="bold")
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.32)

    # --- 1. Fair Value Distribution ---
    ax1 = fig.add_subplot(gs[0, :])
    n_hist, edges, patches = ax1.hist(outputs, bins=100, color="#4C72B0", alpha=0.75,
                                       edgecolor="white", linewidth=0.2)
    for patch, left in zip(patches, edges[:-1]):
        if left < p5 or left > p95:
            patch.set_facecolor("#C44E52")
            patch.set_alpha(0.5)

    ax1.axvline(current_price_usd, color="red",    linewidth=2.5, linestyle="-",
                label=f"Current Price: ${current_price_usd:.2f}  (NOK {current_price_nok:.1f})")
    ax1.axvline(mean,              color="orange",  linewidth=2,   linestyle="--",
                label=f"Mean Fair Value: ${mean:.2f}")
    ax1.axvline(p50,               color="#55A868", linewidth=2,   linestyle="-",
                label=f"Median Fair Value: ${p50:.2f}")
    ax1.axvline(p5,                color="#C44E52", linewidth=1.5, linestyle=":",
                label=f"5th–95th pct: ${p5:.2f} – ${p95:.2f}")
    ax1.axvline(p95,               color="#C44E52", linewidth=1.5, linestyle=":")

    ax1.fill_betweenx([0, n_hist.max()], p25, p75, alpha=0.12, color="#55A868",
                       label=f"25th–75th pct: ${p25:.2f} – ${p75:.2f}")

    ax1.set_xlabel("Intrinsic Value Per Share (USD)", fontsize=11)
    ax1.set_ylabel("Frequency")
    ax1.set_title(f"Fair Value Distribution  |  P(undervalued) = {prob_undervalued:.1f}%", fontsize=12)
    ax1.legend(fontsize=9, loc="upper right")

    # --- 2. S-Curve (CDF) ---
    ax2 = fig.add_subplot(gs[1, 0])
    sorted_o = np.sort(outputs)
    cdf = np.arange(1, len(sorted_o) + 1) / len(sorted_o) * 100
    ax2.plot(sorted_o, cdf, color="#4C72B0", linewidth=1.5)
    ax2.axvline(current_price_usd, color="red", linewidth=2, linestyle="--",
                label=f"Current: ${current_price_usd:.2f}")
    prob_below = (outputs < current_price_usd).mean() * 100
    ax2.axhline(prob_below, color="red", linewidth=1, linestyle=":", alpha=0.6)
    ax2.fill_betweenx([0, 100], p5, p95, alpha=0.1, color="#4C72B0")
    ax2.set_xlabel("Intrinsic Value Per Share (USD)")
    ax2.set_ylabel("Cumulative Probability (%)")
    ax2.set_title("S-Curve (CDF)")
    ax2.set_ylim(0, 100)
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)
    ax2.text(0.03, 0.55,
             f"{prob_below:.1f}% of simulations\nbelow current price",
             transform=ax2.transAxes, fontsize=8, color="red", alpha=0.8)

    # --- 3. Upside/Downside Summary ---
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.axis("off")
    upside_mean   = (mean - current_price_usd) / current_price_usd * 100
    upside_median = (p50  - current_price_usd) / current_price_usd * 100

    summary_lines = [
        ("Current Price",        f"${current_price_usd:.2f}  (NOK {current_price_nok:.1f})"),
        ("", ""),
        ("Mean Fair Value",      f"${mean:.2f}  ({upside_mean:+.1f}%)"),
        ("Median Fair Value",    f"${p50:.2f}  ({upside_median:+.1f}%)"),
        ("", ""),
        ("5th Percentile",       f"${p5:.2f}"),
        ("25th Percentile",      f"${p25:.2f}"),
        ("75th Percentile",      f"${p75:.2f}"),
        ("95th Percentile",      f"${p95:.2f}"),
        ("", ""),
        ("P(Undervalued)",       f"{prob_undervalued:.1f}%"),
        ("Simulations",          "50,000"),
    ]

    y = 0.95
    ax3.text(0.5, 1.02, "Valuation Summary", transform=ax3.transAxes,
             fontsize=11, fontweight="bold", ha="center", va="top")
    for label, value in summary_lines:
        if label == "":
            y -= 0.04
            continue
        color = "black"
        if "Undervalued" in label:
            color = "#55A868" if prob_undervalued > 50 else "#C44E52"
        if "Mean" in label or "Median" in label:
            weight = "bold"
            val_color = "#55A868" if upside_mean > 0 else "#C44E52"
        else:
            weight = "normal"
            val_color = color
        ax3.text(0.02, y, label + ":", transform=ax3.transAxes,
                 fontsize=9.5, fontweight=weight, va="top", color="gray")
        ax3.text(0.98, y, value, transform=ax3.transAxes,
                 fontsize=9.5, fontweight=weight, va="top", ha="right", color=val_color)
        y -= 0.075

    plt.savefig("odfjell_dcf_results.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Chart saved to odfjell_dcf_results.png")


# ---------------------------------------------------------------------------
# 4. Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Pull live data
    fin = fetch_financials("ODF.OL")

    # Set up Monte Carlo with uncertainty ranges around the live financials
    sim = MonteCarloSimulation(n_simulations=50_000, seed=42)

    # Revenue growth: shipping is cyclical — wide range
    sim.add_input("revenue_growth", "triangular",
                  low=-0.05, mode=0.04, high=0.12)

    # EBITDA margin: centered on live figure with uncertainty
    sim.add_input("ebitda_margin", "normal",
                  mean=fin["ebitda_margin"], std=0.04)

    # WACC: typical range for a leveraged shipping company
    sim.add_input("wacc", "uniform", low=0.09, high=0.14)

    # Terminal growth: conservative (shipping is mature)
    sim.add_input("terminal_growth", "uniform", low=0.01, high=0.025)

    # CapEx ratio: centered on live figure
    sim.add_input("capex_ratio", "normal",
                  mean=fin["capex_ratio"], std=0.01)

    # Tax rate
    sim.add_input("tax_rate", "uniform", low=0.20, high=0.28)

    # Build DCF function anchored to live financials
    dcf_fn = build_dcf_fn(
        base_revenue = fin["base_revenue"],
        net_debt     = fin["net_debt"],
        shares       = fin["shares"],
    )

    # Run 50,000 simulations
    print("Running 50,000 DCF simulations...")
    results = sim.run(dcf_fn, output_label="Fair Value Per Share (USD)")

    # Print statistics
    results.summary()

    # Print plain-English verdict
    mean_usd   = results.outputs.mean()
    price_usd  = fin["price_usd"]
    upside     = (mean_usd - price_usd) / price_usd * 100
    prob_under = (results.outputs > price_usd).mean() * 100

    print(f"  Current price    : ${price_usd:.2f}  (NOK {fin['price_nok']:.1f})")
    print(f"  Mean fair value  : ${mean_usd:.2f}  ({upside:+.1f}% vs current)")
    print(f"  Probability stock is undervalued: {prob_under:.1f}%\n")

    # Plot
    plot_results(results.outputs, price_usd, fin["price_nok"], fin["fx_nokusd"])

    # Sensitivity (which assumption matters most?)
    print("\nRunning sensitivity analysis...")
    sim.sensitivity_analysis()
