"""
ocos_affect_spine_v2.py
==========================================================================
Computational spine for: "Arousal as competition, valence as drive."

REVISION (Biological Cybernetics, Dec 2026): fig4 adds route D,
   a lowering of gain, to test whether valence can mimic quenching.

REVISION NOTES vs v1
--------------------
1. Readout is now the PUBLISHED one: mean activation per node,
   A(n) = (1/M) sum_i [x_i]_+  (Sengupta et al. 2014, 2017, Fig. 3);
   rectification is required because unstimulated nodes are driven
   negative by the off-surround and would otherwise dominate the mean.
   This readout reproduces the published monotone limits (~5 items at
   beta=0.15, ~7 at beta=0.10) to within one item.
   not R = sum_i F(x_i). Both are reported; they are monotonically
   related, but A is the quantity the empirical papers used.
2. The organising quantity is the MONOTONIC RANGE n_max(beta): the
   largest n up to which A(n) increases with n. This is the published
   constraint ("if numerosity judgments are to be made based on the mean
   activation, then the mean activation should monotonically increase
   with numerosity"). Total quenching (beta_c) is its extreme limit.
3. beta values are taken from the empirically validated window of the
   2017 paper (0.03-0.08), NOT extrapolated to 0.11.
4. The decoder is a calibrated inverse of the neutral tuning curve,
   not an ad hoc proportional rescaling.
5. Noise is the published sigma = 0.03 and is used for the variance
   predictions.
6. RT correlate from the 2014 energy function is computed.
7. Notation: M = number of nodes (70); n = numerosity.
==========================================================================
"""
import numpy as np
import matplotlib.pyplot as plt

# ============================ CONFIG ======================================
M_NODES = 70          # network size (was called N in v1 -- collided with numerosity)
ALPHA = 2.2           # self-excitation
I0 = 0.33             # clamped input amplitude (Sengupta et al. 2014, fn.1 of 2017)
T_STIM = 5.0
T_TOTAL = 120.0
DT = 0.25
N_PLACE = 32          # random placements per cell
SIGMA_PUB = 0.03      # published noise sd

# Empirically validated beta window from Sengupta et al. (2017), fn. 2:
BETA_LOW_WINDOW = (0.03, 0.06)
BETA_HIGH_WINDOW = (0.06, 0.08)
BETA_NEUTRAL = 0.055
BETA_HI, BETA_LO = 0.075, 0.035     # centres of the published high/low windows
G_NEUTRAL = 1.00
G_POS, G_NEG = 1.15, 0.85

CONDITIONS = {
    "Neutral":    (BETA_NEUTRAL, G_NEUTRAL),
    "Threat":     (BETA_HI, G_NEG),
    "Excitement": (BETA_HI, G_POS),
    "Calm":       (BETA_LO, G_POS),
    "Boredom":    (BETA_LO, G_NEG),
}
PILOT_ORDER = ["Boredom", "Excitement", "Threat", "Calm"]  # most -> least underestimation


# ============================ CORE ========================================
def F(x):
    xp = np.clip(x, 0.0, None)
    return xp / (1.0 + xp)


def simulate(beta, g, n, alpha=ALPHA, shock_amp=0.0, shock_tau=3.0,
             sigma=0.0, P=N_PLACE, seed=0, want_rt=False, jitter=0.0):
    """Run the network. Returns dict with per-placement readouts."""
    rng = np.random.default_rng(seed)
    x = np.zeros((P, M_NODES))
    stim = np.zeros((P, M_NODES))
    for p in range(P):
        idx = rng.choice(M_NODES, size=n, replace=False)
        # jitter > 0: heterogeneous input amplitudes, which break the symmetry
        # of the stimulated population without adding ongoing noise
        stim[p, idx] = 1.0 + jitter * rng.standard_normal(n) if jitter > 0 else 1.0
    nsteps = int(round(T_TOTAL / DT))
    stim_steps = int(round(T_STIM / DT))
    sqdt = np.sqrt(DT)
    rt = np.zeros(P)
    for t in range(nsteps):
        Fx = F(x)
        S = Fx.sum(axis=1, keepdims=True)
        if t < stim_steps:
            I = (I0 + shock_amp * np.exp(-(t * DT) / shock_tau)) * stim
        else:
            I = 0.0
        dx = -x + g * (alpha * Fx - beta * (S - Fx)) + I
        if want_rt:
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.where(x > 1e-9, Fx / np.where(x > 1e-9, x, 1.0), 0.0)
            rt += ((1.0 - alpha * ratio ** 2) * dx ** 2).sum(axis=1) * DT
        x = x + DT * dx
        if sigma > 0.0:
            x = x + sigma * sqdt * rng.standard_normal(x.shape)
        np.clip(x, -5.0, 50.0, out=x)
    return {
        "A": np.clip(x, 0.0, None).sum(axis=1) / M_NODES,  # mean rectified activation
        "R": F(x).sum(axis=1),               # v1 readout, kept for comparison
        "k": (x > 0.10).sum(axis=1),         # number of surviving units
        "rt": rt,
    }


def A_mean(beta, g, n, **kw):
    return simulate(beta, g, n, **kw)["A"].mean()


# ============================ ANALYSIS ====================================
def monotonic_range(beta, g, nmax=45, sigma=0.0, P=16):
    """Largest n such that A(1..n) is strictly increasing."""
    prev = -np.inf
    last_good = 0
    for n in range(1, nmax + 1):
        a = simulate(beta, g, n, sigma=sigma, P=P)["A"].mean()
        if a <= prev:
            return last_good
        prev = a
        last_good = n
    return nmax


def analytic_betac(n, g):
    return (ALPHA - 1.0 / g) / (n - 1) if n > 1 else np.nan


def sim_betac(n, g, bscan=None, P=16):
    """beta at which the latched population de-latches (k drops below 1)."""
    if bscan is None:
        bscan = np.linspace(0.02, 0.40, 39)
    ks = np.array([simulate(b, g, n, P=P, seed=123)["k"].mean() for b in bscan])
    below = np.where(ks < 1.0)[0]
    if len(below) == 0:
        return np.nan
    i = below[0]
    if i == 0:
        return bscan[0]
    k0, k1 = ks[i - 1], ks[i]
    b0, b1 = bscan[i - 1], bscan[i]
    frac = (k0 - 1.0) / (k0 - k1) if k0 != k1 else 0.0
    return b0 + frac * (b1 - b0)


def build_decoder(beta, g, nmax, sigma=0.0, P=64, seed=7):
    """Neutral tuning curve A(n) over its monotone range; used for calibration."""
    ns = np.arange(1, nmax + 1)
    a = np.array([simulate(beta, g, int(n), sigma=sigma, P=P, seed=seed)["A"].mean()
                  for n in ns])
    return ns, a


def decode(a_values, ns_cal, a_cal):
    """Invert the calibrated neutral curve. Values below/above range clip."""
    return np.interp(a_values, a_cal, ns_cal.astype(float))


# ============================ FIGURES =====================================
def fig1_monotonic_range():
    print("\n[Fig 1] arousal contracts the monotonic range of the magnitude code")
    betas = np.array([0.02, 0.03, 0.04, 0.05, 0.055, 0.06, 0.07, 0.08,
                      0.10, 0.12, 0.14, 0.16])
    out = {}
    for g in [0.85, 1.00, 1.15]:
        out[g] = np.array([monotonic_range(b, g) for b in betas])
    print("   beta   n_max(g=0.85)  n_max(g=1.00)  n_max(g=1.15)   beta_c(n_max,g=1)")
    for i, b in enumerate(betas):
        nm = out[1.00][i]
        bc = analytic_betac(max(nm, 2), 1.0)
        print(f"   {b:.3f}      {out[0.85][i]:3d}            {nm:3d}"
              f"            {out[1.15][i]:3d}          {bc:.4f}")

    # tuning curves at three beta levels
    ns = np.arange(1, 31)
    curves = {b: np.array([A_mean(b, 1.0, int(n), P=16) for n in ns])
              for b in [0.03, 0.055, 0.08]}

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    for b, c in zip([0.03, 0.055, 0.08], ["#1f77b4", "#7f7f7f", "#d62728"]):
        axL.plot(ns, curves[b], "o-", ms=3.5, color=c, lw=2,
                 label=rf"$\beta$={b:.3f}")
        nm = monotonic_range(b, 1.0)
        axL.axvline(nm, color=c, ls=":", lw=1.2)
    axL.set_xlabel("numerosity $n$")
    axL.set_ylabel(r"mean activation $A=\frac{1}{M}\sum_i [x_i]_+$")
    axL.set_title("Tuning curves; dotted lines mark the monotone limit")
    axL.legend(fontsize=8); axL.grid(alpha=0.25)

    for g, c in zip([0.85, 1.00, 1.15], ["#8c564b", "#2ca02c", "#9467bd"]):
        axR.plot(betas, out[g], "o-", color=c, lw=2, label=f"g={g:.2f}")
    axR.axvspan(0.03, 0.08, color="grey", alpha=0.12)
    axR.text(0.055, axR.get_ylim()[1] * 0.92, "validated $\\beta$ window",
             ha="center", fontsize=8, color="0.35")
    axR.set_xlabel(r"lateral inhibition $\beta$ (arousal)")
    axR.set_ylabel(r"monotone limit $n_{\max}$")
    axR.set_title("Arousal contracts the range over which number is coded")
    axR.legend(title="gain $g$ (valence)", fontsize=8); axR.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig("fig1_monotonic_range.png", dpi=160)
    return betas, out, ns, curves


def fig2_boundary():
    print("\n[Fig 2] closed-form quenching boundary vs simulated de-latch")
    gs = [0.85, 1.00, 1.15, 1.30]
    ns = np.arange(5, 16)
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    sa, aa = [], []
    for c, g in zip(plt.cm.plasma(np.linspace(0.1, 0.8, len(gs))), gs):
        sim = np.array([sim_betac(int(n), g) for n in ns])
        ana = np.array([analytic_betac(int(n), g) for n in ns])
        sa += list(sim); aa += list(ana)
        ax.plot(ns, sim, "o", color=c, ms=6)
        ax.plot(ns, ana, "-", color=c, lw=2, label=f"g={g:.2f}")
    sa = np.array(sa); aa = np.array(aa)
    mae = np.nanmean(np.abs(sa - aa))
    r2 = 1 - np.nansum((sa - aa) ** 2) / np.nansum((sa - np.nanmean(sa)) ** 2)
    ax.set_xlabel("numerosity $n$"); ax.set_ylabel(r"quenching boundary $\beta_c$")
    ax.set_title(r"$\beta_c=(\alpha-1/g)/(n-1)$ (lines) vs simulation (points)")
    ax.legend(title="gain $g$ (valence)", fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig("fig2_boundary.png", dpi=160)
    print(f"   MAE = {mae:.4f} in beta ;  R^2 (1:1) = {r2:.4f}")
    return mae, r2


def fig3_conditions():
    print("\n[Fig 3] 2x2 affective conditions under two decoders")
    nmax_neu = monotonic_range(BETA_NEUTRAL, G_NEUTRAL)
    print(f"   neutral monotone range: n_max = {nmax_neu}")
    test_ns = np.arange(4, nmax_neu + 1)
    names = ["Threat", "Excitement", "Calm", "Boredom"]
    cols = {"Threat": "#d62728", "Excitement": "#ff7f0e",
            "Calm": "#2ca02c", "Boredom": "#1f77b4"}

    results = {}
    for key, label in [("A", "amplitude"), ("k", "population")]:
        ns_cal = np.arange(1, nmax_neu + 1)
        cal = np.array([simulate(BETA_NEUTRAL, G_NEUTRAL, int(n), sigma=SIGMA_PUB,
                                 P=64, seed=7)[key].mean() for n in ns_cal])
        means, sds = {}, {}
        for name in names:
            b, g = CONDITIONS[name]
            mu, sd = [], []
            for n in test_ns:
                v = simulate(b, g, int(n), sigma=SIGMA_PUB, P=200,
                             seed=int(n) * 17)[key].astype(float)
                est = np.interp(v, cal, ns_cal.astype(float))
                mu.append(est.mean() - n); sd.append(est.std())
            means[name] = np.array(mu); sds[name] = np.array(sd)
        m = {k: v.mean() for k, v in means.items()}
        T, E, C, B = m["Threat"], m["Excitement"], m["Calm"], m["Boredom"]
        results[key] = dict(label=label, means=means, sds=sds, m=m,
                            arousal=((T + E) - (C + B)) / 2,
                            valence=((E + C) - (T + B)) / 2,
                            inter=(T - B) - (E - C),
                            order=sorted(m, key=lambda k: m[k]))

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.6))
    axL, axM, axR = axes
    for nm in names:
        axL.plot(test_ns, results["A"]["means"][nm], "o-", color=cols[nm], lw=2, label=nm)
    axL.axhline(0, color="k", lw=0.8)
    axL.set_xlabel("numerosity $n$"); axL.set_ylabel("signed error (items)")
    axL.set_title("(A) Signed error, amplitude decoder")
    axL.legend(fontsize=8); axL.grid(alpha=0.25)

    for nm in names:
        axM.plot(test_ns, results["A"]["sds"][nm], "o-", color=cols[nm], lw=2, label=nm)
    axM.set_xlabel("numerosity $n$"); axM.set_ylabel("SD of estimate (items)")
    axM.set_title("(B) Response variability"); axM.legend(fontsize=8); axM.grid(alpha=0.25)

    w = 0.35
    xs = np.arange(2)
    for j, key in enumerate(["A", "k"]):
        r = results[key]
        axR.bar(xs[j] - w / 2, r["arousal"], w * 0.9, color="#d62728",
                label="arousal main" if j == 0 else None)
        axR.bar(xs[j] + w / 2, r["valence"], w * 0.9, color="#2ca02c",
                label="valence main" if j == 0 else None)
    axR.set_xticks(xs); axR.set_xticklabels(["amplitude\ndecoder", "population\ndecoder"])
    axR.axhline(0, color="k", lw=0.8)
    axR.set_ylabel("main effect (items)")
    axR.set_title("(C) Which effect dominates depends\non the decoder")
    axR.legend(fontsize=8); axR.grid(alpha=0.25, axis="y")
    fig.tight_layout(); fig.savefig("fig3_conditions.png", dpi=160)

    for key in ["A", "k"]:
        r = results[key]
        print(f"   -- {r['label']} decoder --")
        for k in names:
            print(f"      {k:11s} mean={r['m'][k]:+.2f}  meanSD={r['sds'][k].mean():.3f}")
        print(f"      arousal={r['arousal']:+.2f}  valence={r['valence']:+.2f}  "
              f"interaction={r['inter']:+.2f}  |v/a|={abs(r['valence']/r['arousal']):.2f}")
        print(f"      order: {r['order']}")
        print(f"      pilot: {PILOT_ORDER}  -> "
              f"{'MATCH' if r['order'] == PILOT_ORDER else 'MISMATCH'}")
    return results


def fig4_architecture():
    print("\n[Fig 4] architecture discrimination")
    ar = np.linspace(0.0, 1.0, 21)
    n_big, n_small = 12, 4
    bmax = 0.16
    gmin = 0.50   # revision: gain lowered from 1.0 to 0.5 (negative valence)

    # revision 2: routes are simulated with the published noise, so that
    # symmetric but transversally unstable states are not artificially preserved
    kw = dict(P=32, sigma=SIGMA_PUB, seed=5)
    def routeA(a, n): return A_mean(BETA_NEUTRAL + a * (bmax - BETA_NEUTRAL), 1.0, n, **kw)
    def routeB(a, n): return A_mean(BETA_NEUTRAL, 1.0, n, alpha=ALPHA * (1 + 0.6 * a), **kw)
    def routeC(a, n): return A_mean(BETA_NEUTRAL, 1.0, n, shock_amp=0.6 * a, **kw)
    def routeD(a, n): return A_mean(BETA_NEUTRAL, 1.0 - a * (1.0 - gmin), n, **kw)

    RA = np.array([routeA(a, n_big) for a in ar])
    RB = np.array([routeB(a, n_big) for a in ar])
    RC = np.array([routeC(a, n_big) for a in ar])
    RD = np.array([routeD(a, n_big) for a in ar])
    RAs = np.array([routeA(a, n_small) for a in ar])
    RDs = np.array([routeD(a, n_small) for a in ar])

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(12.2, 4.6))
    axL.plot(ar, RA, "-", lw=2.4, color="#2ca02c", label=r"A: arousal$\to\beta$")
    axL.plot(ar, RB, "--", lw=2.0, color="#1f77b4", label=r"B: arousal$\to\alpha$")
    axL.plot(ar, RC, ":", lw=2.6, color="#7f7f7f", label=r"C: arousal$\to$input shock")
    axL.plot(ar, RD, "-.", lw=2.0, color="#8c564b", label=r"D: gain $g$ lowered (1$\to$0.5)")
    axL.set_xlabel("modulation intensity"); axL.set_ylabel("$A$")
    axL.set_title(f"Large-$n$ readout ($n$={n_big}), with noise")
    axL.legend(fontsize=8); axL.grid(alpha=0.25)

    axR.plot(ar, RA / RA[0], "-", lw=2.4, color="#2ca02c", label=rf"$\beta$ raised, $n$={n_big}")
    axR.plot(ar, RAs / RAs[0], "-", lw=2.4, color="#9467bd", label=rf"$\beta$ raised, $n$={n_small}")
    axR.plot(ar, RD / RD[0], "-.", lw=2.0, color="#8c564b", label=f"$g$ lowered, $n$={n_big}")
    axR.plot(ar, RDs / RDs[0], "-.", lw=2.0, color="#e377c2", label=f"$g$ lowered, $n$={n_small}")
    axR.set_xlabel("modulation intensity"); axR.set_ylabel("$A$ (normalised to baseline)")
    axR.set_title(r"Selectivity for large $n$: $\beta$ versus $g$")
    axR.legend(fontsize=8); axR.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig("fig4_architecture.png", dpi=160)
    print(f"   A(n={n_big}): {RA[0]:.3f}->{RA[-1]:.3f} | B: {RB[0]:.3f}->{RB[-1]:.3f} "
          f"| C: {RC[0]:.3f}->{RC[-1]:.3f} | A(n={n_small}): {RAs[0]:.3f}->{RAs[-1]:.3f}")
    print(f"   D(n={n_big}): {RD[0]:.3f}->{RD[-1]:.3f} | D(n={n_small}): {RDs[0]:.3f}->{RDs[-1]:.3f}")
    for lab, v in [("A12", RA), ("A4", RAs), ("D12", RD), ("D4", RDs)]:
        print(f"   {lab} normalised:", " ".join(f"{a:.2f}:{x/v[0]:.2f}" for a, x in zip(ar[::2], v[::2])))
    return RA, RB, RC, RAs, RD, RDs


def fig5_reaction_time():
    print("\n[Fig 5] RT correlate (2014 energy function) under arousal")
    ns = np.arange(1, 17)
    rts = {}
    for b in [BETA_LO, BETA_NEUTRAL, BETA_HI]:
        # revision 2: heterogeneous input (5% jitter) lets symmetry-breaking occur;
        # ongoing noise is not used because the correlate would accumulate it over T
        rts[b] = np.array([simulate(b, 1.0, int(n), P=32, jitter=0.05, seed=9,
                                    want_rt=True)["rt"].mean() for n in ns])
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    for b, c in zip([BETA_LO, BETA_NEUTRAL, BETA_HI],
                    ["#1f77b4", "#7f7f7f", "#d62728"]):
        ax.plot(ns, rts[b], "o-", color=c, lw=2, label=rf"$\beta$={b:.3f}")
    ax.set_xlabel("numerosity $n$"); ax.set_ylabel("RT correlate (a.u.)")
    ax.set_title("Arousal is predicted to raise enumeration RT at large $n$")
    ax.legend(fontsize=8); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig("fig5_rt.png", dpi=160)
    for b in [BETA_LO, BETA_NEUTRAL, BETA_HI]:
        print(f"   beta={b:.3f}: RT(n=4)={rts[b][3]:.3f}  RT(n=8)={rts[b][7]:.3f}  "
              f"RT(n=12)={rts[b][11]:.3f}")
    return ns, rts


# ============================ FIG 6 =======================================
def _state(beta, g, n, P=200, seed=0, sigma_noise=SIGMA_PUB):
    rng = np.random.default_rng(seed)
    x = np.zeros((P, M_NODES)); stim = np.zeros((P, M_NODES))
    for p in range(P):
        stim[p, rng.choice(M_NODES, size=int(n), replace=False)] = 1.0
    nsteps = int(round(T_TOTAL / DT)); ss = int(round(T_STIM / DT)); sq = np.sqrt(DT)
    for t in range(nsteps):
        Fx = F(x); S = Fx.sum(axis=1, keepdims=True)
        I = I0 * stim if t < ss else 0.0
        x = x + DT * (-x + g * (ALPHA * Fx - beta * (S - Fx)) + I)
        if sigma_noise > 0:
            x = x + sigma_noise * sq * rng.standard_normal(x.shape)
        np.clip(x, -5.0, 50.0, out=x)
    return x


def norm_readout(x, sigma):
    """Per-unit divisive normalisation (Reynolds-Heeger form).
    sigma -> 0   : pure count of active units      (gain-invariant)
    sigma  = 1   : the published F(x) = x/(1+x)
    sigma -> inf : raw rectified amplitude         (gain-sensitive)"""
    xp = np.clip(x, 0.0, None)
    return (xp / (sigma + xp)).sum(axis=1)


def fig6_normalisation_sweep():
    print("\n[Fig 6] divisive normalisation sets the arousal/valence exchange rate")
    nmax = monotonic_range(BETA_NEUTRAL, G_NEUTRAL)
    ns_cal = np.arange(1, nmax + 1)
    test = np.arange(4, nmax + 1)
    names = ["Threat", "Excitement", "Calm", "Boredom"]
    cal_states = {int(n): _state(BETA_NEUTRAL, G_NEUTRAL, int(n), P=64, seed=7)
                  for n in ns_cal}
    cond_states = {nm: {int(n): _state(*CONDITIONS[nm], int(n), P=200, seed=int(n) * 17)
                        for n in test} for nm in names}
    sigmas = np.array([0.02, 0.05, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0])
    ar, va = [], []
    for sg in sigmas:
        cal = np.array([norm_readout(cal_states[int(n)], sg).mean() for n in ns_cal])
        m = {}
        for nm in names:
            m[nm] = float(np.mean([
                (np.interp(norm_readout(cond_states[nm][int(n)], sg),
                           cal, ns_cal.astype(float)) - n).mean() for n in test]))
        T, E, C, B = m["Threat"], m["Excitement"], m["Calm"], m["Boredom"]
        ar.append(((T + E) - (C + B)) / 2); va.append(((E + C) - (T + B)) / 2)
        print(f"   sigma={sg:6.2f}  arousal={ar[-1]:+6.2f}  valence={va[-1]:+6.2f}  "
              f"|v/a|={abs(va[-1]/ar[-1]):.2f}")
    ar = np.array(ar); va = np.array(va)

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(12.2, 4.6))
    axL.semilogx(sigmas, ar, "o-", lw=2.2, color="#d62728", label="arousal main effect")
    axL.semilogx(sigmas, va, "o-", lw=2.2, color="#2ca02c", label="valence main effect")
    axL.axvline(1.0, color="0.4", ls="--", lw=1.2)
    axL.text(1.05, axL.get_ylim()[1] * 0.75, "published\n$F(x)=x/(1+x)$",
             fontsize=8, color="0.35")
    axL.axhline(0, color="k", lw=0.8)
    axL.set_xlabel(r"normalisation semi-saturation $\sigma$")
    axL.set_ylabel("main effect (items)")
    axL.set_title("Normalisation strength sets the two main effects")
    axL.legend(fontsize=8); axL.grid(alpha=0.25)

    axR.semilogx(sigmas, np.abs(va / ar), "o-", lw=2.2, color="#1f77b4")
    axR.axhline(1.0, color="k", lw=0.8, ls=":")
    axR.axvline(1.0, color="0.4", ls="--", lw=1.2)
    axR.set_xlabel(r"normalisation semi-saturation $\sigma$")
    axR.set_ylabel(r"|valence| / |arousal|")
    axR.set_title("strong normalisation $\\leftarrow$   $\\rightarrow$ no normalisation")
    axR.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig("fig6_normalisation.png", dpi=160)
    return sigmas, ar, va


# ============================ STABILITY (revision 2) ======================
def beta_perp(k, g, alpha=ALPHA):
    """Loss of transverse stability of the symmetric k-node state:
    g*(alpha - beta*(k-1))**2 = alpha + beta (bisection)."""
    if k < 2: return np.nan
    lo, hi = 1e-6, (alpha - 1.0 / g) / (k - 1)
    f = lambda b: g * (alpha - b * (k - 1)) ** 2 - (alpha + b)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    return 0.5 * (lo + hi)


def beta_mono(k, g, alpha=ALPHA):
    """Turnover of A ~ k*(g*B - 1): monotone coding up to k = (g*alpha-1)/(2*g*beta) + 1/2."""
    return (g * alpha - 1.0) / (g * (2 * k - 1))


def k_perp(beta, g, alpha=ALPHA):
    """Largest symmetric state that is transversally stable (capacity)."""
    return 1.0 + (alpha - np.sqrt((alpha + beta) / g)) / beta


def fig_stability():
    print("\n[Fig stability] existence vs stability of the latched state")
    out = {}
    # (A) n = 12 sweep, with and without noise
    n0 = 12
    bs = np.round(np.arange(0.03, 0.1625, 0.005), 4)
    k0, k1, a0, a1 = [], [], [], []
    for b in bs:
        r0 = simulate(b, 1.0, n0, sigma=0.0, P=16, seed=3)
        r1 = simulate(b, 1.0, n0, sigma=SIGMA_PUB, P=32, seed=3)
        k0.append(r0["k"].mean()); k1.append(r1["k"].mean())
        a0.append(r0["A"].mean()); a1.append(r1["A"].mean())
    out["sweep12"] = dict(beta=bs.tolist(), k_noisefree=k0, k_noise=k1, A_noisefree=a0, A_noise=a1)
    for b, x, y in zip(bs, k0, k1):
        print(f"   n=12 beta={b:.3f}  k(noise-free)={x:5.1f}  k(noise)={y:5.1f}")
    # (B) onset of fragmentation under noise vs analytic boundaries, n = 5..20
    ns = np.arange(5, 21)
    onset = []
    for n in ns:
        grid = np.arange(0.005, 0.40, 0.0025)
        ob = np.nan
        for b in grid:
            if b > beta_perp(int(n), 1.0) * 1.6: break
            if simulate(b, 1.0, int(n), sigma=SIGMA_PUB, P=32, seed=int(n))["k"].mean() < n - 0.5:
                ob = b; break
        onset.append(ob)
    bp = [beta_perp(int(n), 1.0) for n in ns]; bm = [beta_mono(int(n), 1.0) for n in ns]
    bc = [analytic_betac(int(n), 1.0) for n in ns]
    out["onset"] = dict(n=ns.tolist(), onset=onset, beta_perp=bp, beta_mono=bm, beta_c=bc)
    on = np.array(onset); bpa = np.array(bp)
    print("   fragmentation onset / beta_perp:", np.round(on / bpa, 3).tolist())
    # (C) monotone limit: simulation (as Fig 1) vs closed form
    betas = np.array([0.02, 0.03, 0.04, 0.05, 0.055, 0.06, 0.07, 0.08, 0.10, 0.12, 0.14, 0.16])
    nm_sim = {g: [monotonic_range(b, g) for b in betas] for g in [0.85, 1.00, 1.15]}
    nm_ana = {g: [(g * ALPHA - 1) / (2 * g * b) + 0.5 for b in betas] for g in [0.85, 1.00, 1.15]}
    sim_all = np.concatenate([nm_sim[g] for g in nm_sim]); ana_all = np.concatenate([nm_ana[g] for g in nm_ana])
    ok = sim_all < 45
    mae = float(np.mean(np.abs(sim_all[ok] - ana_all[ok])))
    out["nmax"] = dict(beta=betas.tolist(), sim={str(g): v for g, v in nm_sim.items()},
                       closed_form={str(g): v for g, v in nm_ana.items()}, mae_items=mae)
    print(f"   n_max closed form vs simulation: MAE = {mae:.2f} items over {ok.sum()} cells")
    print("   capacity k_perp at beta=0.15,0.10,0.04,0.01:",
          [round(k_perp(b, 1.0), 2) for b in [0.15, 0.10, 0.04, 0.01]])

    fig, (a, b_, c) = plt.subplots(1, 3, figsize=(16.5, 4.6))
    a.plot(bs, k0, "o-", ms=3, color="0.5", lw=1.5, label="noise-free, symmetric input")
    a.plot(bs, k1, "o-", ms=3, color="#d62728", lw=2, label=r"with noise ($\sigma$=0.03)")
    for v, ls, lab in [(beta_mono(n0, 1), ":", r"$\beta_m$ (turnover of $A$)"),
                       (beta_perp(n0, 1), "--", r"$\beta_\perp$ (loss of stability)"),
                       (analytic_betac(n0, 1), "-.", r"$\beta_c$ (loss of existence)")]:
        a.axvline(v, color="k", ls=ls, lw=1.1, label=lab)
    a.set_xlabel(r"inhibition $\beta$"); a.set_ylabel("surviving units $k$")
    a.set_title(f"(A) $n$={n0}: fragmentation, not quenching"); a.legend(fontsize=7.5); a.grid(alpha=.25)
    b_.plot(ns, bm, ":", color="k", lw=1.5, label=r"$\beta_m(n)$")
    b_.plot(ns, bp, "--", color="k", lw=1.5, label=r"$\beta_\perp(n)$")
    b_.plot(ns, bc, "-.", color="k", lw=1.5, label=r"$\beta_c(n)$")
    b_.plot(ns, onset, "o", color="#d62728", ms=5, label="simulated onset of fragmentation")
    b_.set_xlabel("numerosity $n$"); b_.set_ylabel(r"inhibition $\beta$")
    b_.set_title("(B) Three boundaries ($g$=1)"); b_.legend(fontsize=8); b_.grid(alpha=.25)
    for g, col in zip([0.85, 1.00, 1.15], ["#8c564b", "#2ca02c", "#9467bd"]):
        sv = np.array(nm_sim[g], float); sv[sv >= 45] = np.nan
        c.plot(betas, sv, "o", color=col, ms=5, label=f"simulated, g={g:.2f}")
        bb = np.linspace(0.02, 0.16, 100)
        c.plot(bb, (g * ALPHA - 1) / (2 * g * bb) + 0.5, "-", color=col, lw=1.4)
    c.set_xlabel(r"inhibition $\beta$"); c.set_ylabel(r"monotone limit $n_{\max}$")
    c.set_title(r"(C) $n_{\max}=(g\alpha-1)/(2g\beta)+1/2$ (lines)"); c.legend(fontsize=8); c.grid(alpha=.25)
    c.set_ylim(0, 45)
    fig.tight_layout(); fig.savefig("fig10_stability.png", dpi=160); plt.close(fig)
    import json
    json.dump(out, open("stability_numbers.json", "w"), indent=1, default=float)
    return out


def main():
    print("=" * 72)
    print("OCOS AFFECT SPINE v2 -- aligned to Sengupta et al. (2014, 2017)")
    print(f"M={M_NODES} alpha={ALPHA} I0={I0} T={T_TOTAL} dt={DT} "
          f"placements={N_PLACE} sigma={SIGMA_PUB}")
    print("=" * 72)
    fig1_monotonic_range()
    fig2_boundary()
    fig3_conditions()
    fig4_architecture()
    fig5_reaction_time()
    fig6_normalisation_sweep()
    fig_stability()
    print("\nSaved fig1..fig6 and fig10_stability.")


if __name__ == "__main__":
    main()
