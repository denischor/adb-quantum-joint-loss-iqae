import numpy as np
from scipy.linalg import expm

# Table 2: Exact implied compound Poisson rates (per year) from the ADB brief
LAM_KG = np.array([0.016147, 0.005498, 0.006215, 0.011743], dtype=float)
RATE_KG = 0.039604

LAM_TJ = np.array([0.022711, 0.004020, 0.002915, 0.010395], dtype=float)
RATE_TJ = 0.040041


def annual_eq_dist(m: float = 1.0) -> np.ndarray:
    """Steps 3-4: Return 5x5 annual earthquake joint distribution over (a, b) in 0..4."""
    # Eq. (4): Shared-event rate c scaled by scenario multiplier m
    c = m * 0.5 * (0.075 * RATE_KG + 0.074 * RATE_TJ)

    w1 = LAM_KG / RATE_KG
    w2 = LAM_TJ / RATE_TJ

    # 25 states indexed as 5*a + b for a, b in 0..4
    G = np.zeros((25, 25), dtype=float)
    rate1_only = max(RATE_KG - c, 0.0)
    rate2_only = max(RATE_TJ - c, 0.0)

    for a in range(5):
        for b in range(5):
            u = 5 * a + b
            outflow = 0.0

            # Country 1 only
            for k in range(1, 5):
                r = rate1_only * w1[k - 1]
                v = 5 * min(a + k, 4) + b
                if v != u:
                    G[u, v] += r
                outflow += r

            # Country 2 only
            for j in range(1, 5):
                r = rate2_only * w2[j - 1]
                v = 5 * a + min(b + j, 4)
                if v != u:
                    G[u, v] += r
                outflow += r

            # Jointly across both countries
            for k in range(1, 5):
                for j in range(1, 5):
                    r = c * w1[k - 1] * w2[j - 1]
                    v = 5 * min(a + k, 4) + min(b + j, 4)
                    if v != u:
                        G[u, v] += r
                    outflow += r

            G[u, u] = -outflow

    # First row of exp(G) gives distribution at t=1 starting from state (0, 0)
    return expm(G)[0, :].reshape(5, 5)


def annual_rain_dist(rain_mult: float = 1.0, shared_share: float = 0.25) -> np.ndarray:
    """Step 5: Return 2x2 annual precipitation trigger distribution over (r1, r2) in {0, 1}."""
    q = 0.02
    mu_base = -np.log(1.0 - q)
    mu1 = rain_mult * mu_base
    mu2 = rain_mult * mu_base
    cr = shared_share * min(mu1, mu2)

    p00 = np.exp(-(mu1 + mu2 - cr))
    p01 = np.exp(-mu1) - p00
    p10 = np.exp(-mu2) - p00
    p11 = max(1.0 - p00 - p10 - p01, 0.0)
    return np.array([[p00, p01], [p10, p11]], dtype=float)


def convolve_capped_term(P_ann: np.ndarray, years: int = 3) -> np.ndarray:
    """Step 7: Convolve annual 100-state distribution over `years` with cap (4, 4, 1, 1)."""
    P_term = P_ann.copy()
    nonzero_ann = [
        (*idx, float(P_ann[idx]))
        for idx in np.ndindex(P_ann.shape)
        if P_ann[idx] > 0.0
    ]

    for _ in range(years - 1):
        P_next = np.zeros_like(P_term)
        for idx1 in np.ndindex(P_term.shape):
            p1 = float(P_term[idx1])
            if p1 == 0.0:
                continue
            a1, b1, r1_1, r2_1 = idx1
            for a2, b2, r1_2, r2_2, p2 in nonzero_ann:
                na = min(a1 + a2, 4)
                nb = min(b1 + b2, 4)
                nr1 = max(r1_1, r1_2)
                nr2 = max(r2_1, r2_2)
                P_next[na, nb, nr1, nr2] += p1 * p2
        P_term = P_next

    return P_term


def compute_targets_from_dist(
    P_term: np.ndarray,
    eq_sub: float = 70e6,
    rain_sub: float = 10e6,
    threshold_T: float = 80e6,
):
    """Step 8: Compute the 5 focus targets from a 3-year capped distribution."""
    a_idx, b_idx, r1_idx, r2_idx = np.indices((5, 5, 2, 2))
    L1 = eq_sub * (a_idx / 4.0) + rain_sub * r1_idx
    L2 = eq_sub * (b_idx / 4.0) + rain_sub * r2_idx
    L = L1 + L2

    el = float(np.sum(P_term * L))
    both_pay = float(np.sum(P_term[(L1 > 0.0) & (L2 > 0.0)]))
    exceed_T = float(np.sum(P_term[L > threshold_T]))
    stop_loss = float(np.sum(P_term * np.maximum(L - threshold_T, 0.0)))
    both_exhausted = float(
        np.sum(P_term[(a_idx == 4) & (b_idx == 4) & (r1_idx == 1) & (r2_idx == 1)])
    )

    return {
        "el_usd": el,
        "both_pay": both_pay,
        "exceed_80m": exceed_T,
        "stop_loss_usd": stop_loss,
        "both_exhausted": both_exhausted,
    }


def simulate_monte_carlo(
    P_ann: np.ndarray,
    n_paths: int = 100_000,
    years: int = 3,
    eq_sub: float = 70e6,
    rain_sub: float = 10e6,
    threshold_T: float = 80e6,
    seed: int = 42,
):
    """Step 9 (Monte Carlo baseline): Invert cumulative annual distribution for 3-year paths."""
    rng = np.random.default_rng(seed)

    # Flatten the 100 annual states and build inverse-CDF lookup
    flat_probs = P_ann.ravel()
    flat_probs = flat_probs / np.sum(flat_probs)
    cdf = np.cumsum(flat_probs)
    cdf[-1] = 1.0

    # Precompute coordinates (a, b, r1, r2) for each of the 100 annual states
    coords = np.array(list(np.ndindex(P_ann.shape)), dtype=int)  # shape (100, 4)

    # Draw 3 uniforms per path and invert the annual CDF
    u = rng.random((n_paths, years))
    state_ids = np.searchsorted(cdf, u)
    sampled = coords[state_ids]  # shape (n_paths, years, 4)

    # Accumulate over 3 years and apply cap (4, 4, 1, 1)
    a_tot = np.minimum(np.sum(sampled[:, :, 0], axis=1), 4)
    b_tot = np.minimum(np.sum(sampled[:, :, 1], axis=1), 4)
    r1_tot = np.max(sampled[:, :, 2], axis=1)
    r2_tot = np.max(sampled[:, :, 3], axis=1)

    L1 = eq_sub * (a_tot / 4.0) + rain_sub * r1_tot
    L2 = eq_sub * (b_tot / 4.0) + rain_sub * r2_tot
    L = L1 + L2

    return {
        "el_usd": float(np.mean(L)),
        "both_pay": float(np.mean((L1 > 0.0) & (L2 > 0.0))),
        "exceed_80m": float(np.mean(L > threshold_T)),
        "stop_loss_usd": float(np.mean(np.maximum(L - threshold_T, 0.0))),
        "both_exhausted": float(
            np.mean((a_tot == 4) & (b_tot == 4) & (r1_tot == 1) & (r2_tot == 1))
        ),
    }


def evaluate_scenario(
    name: str,
    m: float = 1.0,
    rain_mult: float = 1.0,
    shared_share: float = 0.25,
    eq_sub: float = 70e6,
    rain_sub: float = 10e6,
    threshold_T: float = 80e6,
    mc_paths: int = 100_000,
    seed: int = 42,
):
    """Run both Exact Enumeration and Classical Monte Carlo for a scenario."""
    P_eq = annual_eq_dist(m=m)
    P_rain = annual_rain_dist(rain_mult=rain_mult, shared_share=shared_share)
    P_ann = P_eq[:, :, None, None] * P_rain[None, None, :, :]

    P_term = convolve_capped_term(P_ann, years=3)
    exact = compute_targets_from_dist(
        P_term, eq_sub=eq_sub, rain_sub=rain_sub, threshold_T=threshold_T
    )
    mc = simulate_monte_carlo(
        P_ann,
        n_paths=mc_paths,
        years=3,
        eq_sub=eq_sub,
        rain_sub=rain_sub,
        threshold_T=threshold_T,
        seed=seed,
    )
    return name, exact, mc


def format_row(label: str, r: dict) -> str:
    return (
        f"{label:<22} | "
        f"EL: ${r['el_usd']/1e6:6.2f}m | "
        f"BothPay: {r['both_pay']*100:6.3f}% | "
        f">80m: {r['exceed_80m']*100:6.3f}% | "
        f"StopLoss: ${r['stop_loss_usd']:10,.0f} | "
        f"BothExh: {r['both_exhausted']*100:7.4f}%"
    )


def main():
    configs = [
        ("adb-base", dict(m=1.0, rain_mult=1.0, shared_share=0.25)),
        ("adb-independent", dict(m=0.0, rain_mult=1.0, shared_share=0.0)),
        ("adb-common-shock", dict(m=2.0, rain_mult=1.0, shared_share=0.25)),
        ("adb-rain-stress", dict(m=1.0, rain_mult=2.0, shared_share=0.25)),
        (
            "adb-rain-cover",
            dict(m=1.0, rain_mult=1.0, shared_share=0.25, eq_sub=60e6, rain_sub=20e6),
        ),
    ]

    mc_paths = 100_000
    print(f"Exact Enumeration vs. Classical Monte Carlo ({mc_paths:,} paths)\n" + "=" * 95)
    for idx, (name, kwargs) in enumerate(configs):
        _, exact, mc = evaluate_scenario(name, mc_paths=mc_paths, seed=42 + idx, **kwargs)
        print(format_row(f"{name} [EXACT]", exact))
        print(format_row(f"{name} [MC]", mc))
        print("-" * 95)


if __name__ == "__main__":
    main()