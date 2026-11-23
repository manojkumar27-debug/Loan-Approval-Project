"""Loan-level SLSQP and portfolio-level trust-constr risk-adjusted pricing."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, NonlinearConstraint, minimize


@dataclass(frozen=True)
class PricingParameters:
    reference_rate: float = .12
    beta: float = 4.5
    loss_given_default: float = .60
    cost_rate: float = .065
    min_rate: float = .08
    max_rate: float = .28
    max_default_probability: float = .25
    portfolio_default_limit: float = .15


def rate_default_probability(pd0, rate, params: PricingParameters):
    return np.clip(np.asarray(pd0) * np.exp(params.beta * (np.asarray(rate) - params.reference_rate)), 0, .999)


def expected_profit(principal, pd0, rate, params: PricingParameters):
    p = rate_default_probability(pd0, rate, params)
    return ((1 - p) * principal * rate
            - p * params.loss_given_default * principal
            - params.cost_rate * principal)


def optimize_individual(principal, pd0, params: PricingParameters):
    """Maximize expected profit subject to rate, risk, and break-even constraints."""
    principal = float(principal)
    pd0 = float(np.clip(pd0, 0, 1))
    bounds = [(params.min_rate, params.max_rate)]
    constraints = [
        {"type": "ineq", "fun": lambda x: params.max_default_probability
         - rate_default_probability(pd0, x[0], params)},
        {"type": "ineq", "fun": lambda x: x[0] - params.cost_rate
         - rate_default_probability(pd0, x[0], params) * params.loss_given_default},
    ]
    result = minimize(
        lambda x: -float(expected_profit(principal, pd0, x[0], params)),
        x0=np.array([np.clip(params.reference_rate, *bounds[0])]),
        method="SLSQP", bounds=bounds, constraints=constraints,
        options={"maxiter": 150, "ftol": 1e-10},
    )
    if not result.success:
        return {"approved": False, "rate": np.nan, "default_probability": np.nan,
                "expected_profit": 0.0, "optimizer_success": False,
                "optimizer_message": result.message}
    rate = float(result.x[0])
    p = float(rate_default_probability(pd0, rate, params))
    profit = float(expected_profit(principal, pd0, rate, params))
    feasible = (params.min_rate - 1e-7 <= rate <= params.max_rate + 1e-7
                and p <= params.max_default_probability + 1e-7
                and rate >= params.cost_rate + p * params.loss_given_default - 1e-7)
    approved = bool(feasible and profit > 0)
    return {"approved": approved, "rate": rate if approved else np.nan,
            "default_probability": p if approved else np.nan,
            "expected_profit": profit if approved else 0.0,
            "optimizer_success": True, "optimizer_message": result.message}


def optimize_portfolio(pd0, principals, params: PricingParameters):
    """Optimize rates jointly with trust-constr under individual and mean-risk limits."""
    pd0 = np.asarray(pd0, dtype=float)
    principals = np.asarray(principals, dtype=float)
    n = len(pd0)
    if n == 0:
        return {"success": False, "message": "No feasible applicants for portfolio optimization."}
    pd0 = np.clip(pd0, 0, 1)
    def probs(rates):
        return rate_default_probability(pd0, rates, params)
    def profit(rates):
        p = probs(rates)
        return (1 - p) * principals * rates - p * params.loss_given_default * principals - params.cost_rate * principals
    def gradient(rates):
        p = probs(rates)
        dp = params.beta * p
        return -(principals * (1 - p) - dp * principals * (rates + params.loss_given_default))
    def constraints(rates):
        p = probs(rates)
        return np.r_[params.max_default_probability - p,
                     rates - params.cost_rate - p * params.loss_given_default,
                     params.portfolio_default_limit - np.mean(p)]
    def constraint_jac(rates):
        p = probs(rates)
        dp = params.beta * p
        jac = np.zeros((2 * n + 1, n))
        idx = np.arange(n)
        jac[idx, idx] = -dp
        jac[n + idx, idx] = 1 - params.loss_given_default * dp
        jac[-1, :] = -dp / n
        return jac
    start = np.full(n, params.min_rate)
    constraint = NonlinearConstraint(constraints, 0, np.inf, jac=constraint_jac)
    result = minimize(
        lambda rates: -float(np.sum(profit(rates))), start, method="trust-constr",
        jac=gradient, hess=lambda rates: np.eye(n) * 1e-5,
        bounds=Bounds(np.full(n, params.min_rate), np.full(n, params.max_rate)),
        constraints=[constraint],
        options={"maxiter": 300, "gtol": 1e-7, "xtol": 1e-9, "verbose": 0},
    )
    feasible = np.min(constraints(result.x)) >= -1e-5
    if not result.success and not feasible:
        return {"success": False, "message": result.message}
    return {"success": bool(feasible), "message": result.message, "rates": result.x,
            "expected_profit": float(np.sum(profit(result.x))),
            "average_default_probability": float(np.mean(probs(result.x)))}


def run_pricing(pd_values, data, output_dir="outputs", params=None, portfolio_max_size=75):
    params = params or PricingParameters()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    principals_all = data["Loan_Amount"].to_numpy(dtype=float)
    pd_values = np.asarray(pd_values, dtype=float)
    optimized_rows = []
    for i, (principal, pd0) in enumerate(zip(principals_all, pd_values)):
        optimized_rows.append(optimize_individual(principal, pd0, params))
    individual = pd.DataFrame(optimized_rows)
    result = pd.DataFrame({
        "row_index": data.index.to_numpy(), "principal": principals_all,
        "baseline_default_probability": pd_values,
        "decision": np.where(individual["approved"], "Approved", "Rejected"),
        "optimal_rate": individual["rate"],
        "expected_default_probability": individual["default_probability"],
        "expected_net_profit": individual["expected_profit"],
        "optimizer_success": individual["optimizer_success"],
    })
    result.to_csv(out / "individual_pricing_results.csv", index=False)

    eligible = np.flatnonzero(individual["approved"].to_numpy())
    portfolio = {"success": False, "message": "No individually feasible approved loans."}
    if len(eligible):
        # A deterministic, bounded batch avoids an impractically large dense trust-region solve.
        chosen = eligible[np.linspace(0, len(eligible) - 1,
                                      min(portfolio_max_size, len(eligible)), dtype=int)]
        portfolio = optimize_portfolio(pd_values[chosen], principals_all[chosen], params)
        if not portfolio["success"]:
            raise RuntimeError(f"Portfolio trust-constr optimization failed: {portfolio['message']}")
    pd.DataFrame([{
        "success": portfolio["success"],
        "message": portfolio["message"],
        "portfolio_batch_size": len(portfolio.get("rates", [])),
        "portfolio_average_default_probability": portfolio.get("average_default_probability", np.nan),
        "portfolio_expected_profit": portfolio.get("expected_profit", np.nan),
    }]).to_json(out / "portfolio_optimization_summary.json", orient="records", indent=2)

    quantiles = np.quantile(pd_values, [.1, .5, .9])
    bands = [("Low risk", float(quantiles[0])), ("Medium risk", float(quantiles[1])),
             ("High risk", float(quantiles[2]))]
    schedule = []
    for band, pd0 in bands:
        pricing = optimize_individual(1.0, pd0, params)
        schedule.append({
            "risk_band": band, "baseline_default_probability": pd0,
            "decision": "Approved" if pricing["approved"] else "Rejected",
            "optimal_interest_rate_pct": pricing["rate"] * 100 if pricing["approved"] else np.nan,
            "expected_default_probability_at_rate": pricing["default_probability"],
            "expected_net_profit_per_1000_principal": pricing["expected_profit"] * 1000,
        })
    pd.DataFrame(schedule).to_csv(out / "risk_pricing_schedule.csv", index=False)

    rates = np.linspace(params.min_rate, params.max_rate, 200)
    fig, ax = plt.subplots(figsize=(9, 6))
    for band, pd0 in bands:
        profits = expected_profit(1.0, pd0, rates, params)
        optimum = optimize_individual(1.0, pd0, params)
        ax.plot(rates * 100, profits, label=f"{band} (base PD={pd0:.1%})")
        if optimum["approved"]:
            ax.scatter(optimum["rate"] * 100, optimum["expected_profit"], s=35)
    ax.set(title="Expected profit by offered interest rate",
           xlabel="Annual interest rate (%)", ylabel="Expected profit per unit principal")
    ax.grid(alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "profit_vs_rate_curve.png", dpi=180)
    plt.close(fig)
    return result, portfolio, pd.DataFrame(schedule)
