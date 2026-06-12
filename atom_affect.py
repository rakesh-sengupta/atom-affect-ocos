"""
ocos_affect_spine.py
==========================================================================
Computational spine for the reframed paper:

    "Affect reparameterizes a shared magnitude system."

It generates the five figures (+ a consolidated console report) that make the
argument, all from the published OCOS dynamics with NO parameters tuned to
reproduce a desired ordering. Run:

    python3 ocos_affect_spine.py

Each figure is written as a PNG in the working directory and the console
report prints every number you would cite. Paste the console output back for
checking.

--------------------------------------------------------------------------
Dynamics (Sengupta et al. 2014, 2017):
    dx_i/dt = -x_i + g[ alpha F(x_i) - beta sum_{j!=i} F(x_j) ] + I_i + eps
    F(x) = x/(1+x) for x>0 else 0
Activation readout (the "steady-state activation" of the source papers):
    R = sum_i F(x_i)
Behavioural decoder (relative bias x N, exactly as in the source papers):
    signed_error(cond, N) = N * (R_cond(N) - R_neutral(N)) / R_neutral(N)
    (>0 overestimation, <0 underestimation)
--------------------------------------------------------------------------

WHAT EACH FIGURE CLAIMS
  Fig 1  Arousal (beta) graded-suppresses small N and threshold-collapses
         large N: two regimes, one parameter.
  Fig 2  The collapse boundary has a closed form, beta_c=(alpha-1/g)/(n-1),
         that matches the simulated de-latch (this is the analytic contour
         that DOES track -- it replaces the failed sign-flip overlay).
  Fig 3  The 2x2 affective conditions and their signed-error ordering, with
         a printed main-effect / interaction decomposition and an explicit
         comparison to the pilot ordering. *** This is the honesty test: it
         shows whether the minimal beta/g extension reproduces the pilot's
         crossover or only an arousal main effect. ***
  Fig 4  Adding activation noise turns the hard collapse into a stochastic
         switching zone -> a variance peak localized to large N near beta_c
         (an independent, additive-account-free prediction).
  Fig 5  Foil falsification (replaces the old rigged constraint C5): a single
         affective knob (alpha-only; input-shock) cannot generate a
         valence x arousal interaction by construction; the beta/g routing can.
==========================================================================
"""

import numpy as np
import matplotlib.pyplot as plt

# ============================ CONFIG ======================================
RNG_SEED   = 7
N_NODES    = 70          # network size (source-paper value)
ALPHA0     = 2.2         # baseline self-excitation
BETA0      = 0.07        # baseline / neutral lateral inhibition
G0         = 1.00        # baseline gain
I_AMP      = 0.33        # stimulus input amplitude
T_STIM     = 5.0         # stimulus on-duration (time units)
T_TOTAL    = 120.0       # total integration time
DT         = 0.25        # Euler step
N_PLACE    = 16          # parallel stimulus placements per noiseless cell
ACT_THR    = 0.10        # x>ACT_THR counts as an active (latched) node

# ---- Affective condition -> (beta, g) mapping (DECLARED, NOT TUNED) -------
# Orthogonal 2x2: arousal sets beta, valence sets g, independently. This is
# the design assumption under test; change it here to probe alternatives.
BETA_HI, BETA_LO = 0.11, 0.04     # high / low arousal
G_POS,   G_NEG   = 1.15, 0.85     # positive / negative valence
CONDITIONS = {                    # name: (beta, g, valence_sign, arousal_sign)
    "Neutral":    (BETA0,   G0,   0,  0),
    "Threat":     (BETA_HI, G_NEG, -1, +1),   # negative, high arousal
    "Excitement": (BETA_HI, G_POS, +1, +1),   # positive, high arousal
    "Calm":       (BETA_LO, G_POS, +1, -1),   # positive, low  arousal
    "Boredom":    (BETA_LO, G_NEG, -1, -1),   # negative, low  arousal
}
# Pilot ordering, most -> least underestimation (from the registered report):
PILOT_ORDER = ["Boredom", "Excitement", "Threat", "Calm"]

EST_RANGE  = np.arange(5, 13)     # estimation range used for condition stats
N_RANGE    = np.arange(1, 13)


# ============================ CORE ========================================
def F(x):
    xp = np.clip(x, 0.0, None)
    return xp / (1.0 + xp)


def simulate(beta=BETA0, g=G0, n=5, alpha=ALPHA0, shock_amp=0.0, shock_tau=3.0,
             noise_sigma=0.0, P=N_PLACE, clamp=False, seed=0):
    """
    Run P parallel placements of an n-dot stimulus and return the per-run
    activation readout R = sum_i F(x_i) at plateau (length-P array).

    arch knobs:
      beta, g, alpha : standard OCOS parameters.
      shock_amp      : transient input boost  shock_amp*exp(-t/shock_tau)
                       added to stimulus nodes during T_STIM (Architecture C).
      noise_sigma    : SD of per-step activation noise (Euler-Maruyama).
      clamp          : if True, hold stimulus input on for the whole run.
    """
    rng = np.random.default_rng(seed)
    x = np.zeros((P, N_NODES))
    stim = np.zeros((P, N_NODES))
    for p in range(P):
        stim[p, rng.choice(N_NODES, size=n, replace=False)] = 1.0

    nsteps = int(round(T_TOTAL / DT))
    stim_steps = int(round(T_STIM / DT))
    sqdt = np.sqrt(DT)

    for t in range(nsteps):
        Fx = F(x)
        S = Fx.sum(axis=1, keepdims=True)
        on = clamp or (t < stim_steps)
        if on:
            boost = shock_amp * np.exp(-(t * DT) / shock_tau)
            I = (I_AMP + boost) * stim
        else:
            I = 0.0
        x = x + DT * (-x + g * (alpha * Fx - beta * (S - Fx)) + I)
        if noise_sigma > 0.0:
            x = x + noise_sigma * sqdt * rng.standard_normal(x.shape)
        np.clip(x, -5.0, 50.0, out=x)

    return F(x).sum(axis=1)               # length-P array of readouts


def R_mean(**kw):
    return simulate(**kw).mean()


def active_count(beta, g, n, **kw):
    rng = np.random.default_rng(123)
    x = np.zeros((N_PLACE, N_NODES))
    stim = np.zeros((N_PLACE, N_NODES))
    for p in range(N_PLACE):
        stim[p, rng.choice(N_NODES, size=n, replace=False)] = 1.0
    nsteps = int(round(T_TOTAL / DT)); stim_steps = int(round(T_STIM / DT))
    for t in range(nsteps):
        Fx = F(x); S = Fx.sum(axis=1, keepdims=True)
        I = I_AMP * stim if t < stim_steps else 0.0
        x = x + DT * (-x + g * (ALPHA0 * Fx - beta * (S - Fx)) + I)
        np.clip(x, -5.0, 50.0, out=x)
    return (x > ACT_THR).sum(axis=1).mean()


def analytic_betac(n, g):
    """Closed-form de-latch boundary: gB=1 with B=alpha-beta(n-1), k=n."""
    return (ALPHA0 - 1.0 / g) / (n - 1) if n > 1 else np.nan


def sim_betac(n, g, bscan=None):
    """Smallest beta at which the active population fully de-latches (k<1)."""
    if bscan is None:
        bscan = np.linspace(0.02, 0.40, 39)
    ks = np.array([active_count(b, g, n) for b in bscan])
    below = np.where(ks < 1.0)[0]
    if len(below) == 0:
        return np.nan
    i = below[0]
    if i == 0:
        return bscan[0]
    k0, k1 = ks[i - 1], ks[i]; b0, b1 = bscan[i - 1], bscan[i]
    frac = (k0 - 1.0) / (k0 - k1) if k0 != k1 else 0.0
    return b0 + frac * (b1 - b0)


# ============================ FIGURES =====================================
def fig1_suppression_collapse():
    print("\n[Fig 1] suppression & collapse  (R vs beta by N, g=1.0)")
    betas = np.linspace(0.01, 0.16, 31)
    Rcurves = {n: np.array([R_mean(beta=b, g=1.0, n=n) for b in betas])
               for n in N_RANGE}
    fig, ax = plt.subplots(figsize=(7.0, 5.2))
    cmap = plt.cm.viridis(np.linspace(0, 0.9, 6))
    for c, n in zip(cmap, [2, 4, 6, 8, 10, 12]):
        ax.plot(betas, Rcurves[n], color=c, lw=2, label=f"N={n}")
    ax.axvspan(0.01, 0.15, color="grey", alpha=0.08)
    ax.set_xlabel(r"lateral inhibition $\beta$ (arousal)")
    ax.set_ylabel(r"estimation activation $R=\sum_i F(x_i)$")
    ax.set_title("Arousal suppresses small N, collapses large N")
    ax.legend(fontsize=8, ncol=2); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig("fig1_suppression_collapse.png", dpi=150)
    for n in [4, 8, 12]:
        print(f"   N={n:2d}: R(0.02)={Rcurves[n][2]:.3f}  R(0.10)="
              f"{Rcurves[n][np.argmin(abs(betas-0.10))]:.3f}  "
              f"R(0.16)={Rcurves[n][-1]:.3f}")
    return Rcurves


def fig2_analytic_boundary():
    print("\n[Fig 2] analytic collapse boundary vs simulated de-latch")
    gs = [0.90, 1.00, 1.10, 1.30]
    ns = np.arange(5, 13)
    fig, ax = plt.subplots(figsize=(7.4, 5.4))
    cols = plt.cm.plasma(np.linspace(0.1, 0.8, len(gs)))
    sim_all, ana_all = [], []
    for c, g in zip(cols, gs):
        sim = np.array([sim_betac(n, g) for n in ns])
        ana = np.array([analytic_betac(n, g) for n in ns])
        sim_all += list(sim); ana_all += list(ana)
        ax.plot(ns, sim, "o", color=c, ms=7)
        ax.plot(ns, ana, "-", color=c, lw=2, label=f"g={g:.2f}")
    sim_all = np.array(sim_all); ana_all = np.array(ana_all)
    mae = np.nanmean(np.abs(sim_all - ana_all))
    ss_res = np.nansum((sim_all - ana_all) ** 2)
    ss_tot = np.nansum((sim_all - np.nanmean(sim_all)) ** 2)
    r2 = 1 - ss_res / ss_tot
    ax.set_xlabel("numerosity N"); ax.set_ylabel(r"collapse boundary $\beta_c$")
    ax.set_title(r"$\beta_c=(\alpha-1/g)/(n-1)$ (lines) vs simulated de-latch (points)")
    ax.legend(title="gain g (valence)"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig("fig2_analytic_boundary.png", dpi=150)
    print(f"   MAE = {mae:.4f} beta-units ;  R^2(1:1) = {r2:.4f}")
    return mae, r2


def fig3_conditions_interaction():
    print("\n[Fig 3] 2x2 affective conditions: signed error + interaction")
    # neutral baseline per N
    Rneut = {n: R_mean(beta=BETA0, g=G0, n=n) for n in N_RANGE}
    SE = {}      # condition -> array of signed error over EST_RANGE
    for name, (b, g, _, _) in CONDITIONS.items():
        if name == "Neutral":
            continue
        se = []
        for n in EST_RANGE:
            Rc = R_mean(beta=b, g=g, n=n)
            se.append(n * (Rc - Rneut[n]) / Rneut[n])
        SE[name] = np.array(se)

    mean_se = {k: v.mean() for k, v in SE.items()}
    # rank most -> least underestimation (most negative first)
    model_order = sorted(mean_se, key=lambda k: mean_se[k])
    # 2x2 effect decomposition (on mean signed error)
    T, E, C, B = (mean_se["Threat"], mean_se["Excitement"],
                  mean_se["Calm"], mean_se["Boredom"])
    arousal_main = ((T + E) - (C + B)) / 2.0
    valence_main = ((E + C) - (T + B)) / 2.0
    interaction  = (T - B) - (E - C)     # arousal effect within neg minus within pos

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(12.0, 4.8))
    cols = {"Threat": "#d62728", "Excitement": "#ff7f0e",
            "Calm": "#2ca02c", "Boredom": "#1f77b4"}
    for name in ["Threat", "Excitement", "Calm", "Boredom"]:
        axL.plot(EST_RANGE, SE[name], "o-", color=cols[name], lw=2, label=name)
    axL.axhline(0, color="k", lw=0.8)
    axL.set_xlabel("numerosity N"); axL.set_ylabel("signed error (dots, vs neutral)")
    axL.set_title("Signed error by condition (estimation range)")
    axL.legend(fontsize=8); axL.grid(alpha=0.25)

    names = ["Threat", "Excitement", "Calm", "Boredom"]
    axR.bar(names, [mean_se[n] for n in names],
            color=[cols[n] for n in names])
    axR.axhline(0, color="k", lw=0.8)
    axR.set_ylabel("mean signed error, N>=5 (dots)")
    axR.set_title("Condition means")
    for i, n in enumerate(names):
        axR.text(i, mean_se[n], f"{mean_se[n]:+.2f}", ha="center",
                 va="bottom" if mean_se[n] >= 0 else "top", fontsize=9)
    fig.tight_layout(); fig.savefig("fig3_conditions_interaction.png", dpi=150)

    print("   mean signed error (N>=5):")
    for k in names:
        print(f"      {k:11s} {mean_se[k]:+.3f}")
    print(f"   arousal main effect = {arousal_main:+.3f}")
    print(f"   valence main effect = {valence_main:+.3f}")
    print(f"   interaction         = {interaction:+.3f}  "
          f"(|interaction|/|arousal_main| = "
          f"{abs(interaction)/max(abs(arousal_main),1e-9):.2f})")
    print(f"   model ordering (most->least underestimation): {model_order}")
    print(f"   pilot ordering                              : {PILOT_ORDER}")
    match = "MATCH" if model_order == PILOT_ORDER else "*** MISMATCH ***"
    print(f"   ordering comparison: {match}")
    return mean_se, dict(arousal=arousal_main, valence=valence_main,
                         interaction=interaction, order=model_order, match=match)


def fig4_noise_variance():
    print("\n[Fig 4] noise: softened boundary + variance peak (200 trials)")
    betas = np.linspace(0.02, 0.18, 17)
    sigma = 0.025                          # source-paper noise level
    P = 200
    fig, (axM, axV) = plt.subplots(1, 2, figsize=(12.0, 4.8))
    out = {}
    for n, col in [(6, "#1f77b4"), (10, "#d62728")]:
        means, vars_ = [], []
        for b in betas:
            r = simulate(beta=b, g=1.0, n=n, noise_sigma=sigma, P=P, seed=n)
            means.append(r.mean()); vars_.append(r.var())
        means = np.array(means); vars_ = np.array(vars_)
        out[n] = (means, vars_)
        axM.plot(betas, means, "o-", color=col, lw=2, label=f"N={n}")
        axV.plot(betas, vars_, "o-", color=col, lw=2, label=f"N={n}")
        bpk = betas[int(np.argmax(vars_))]
        print(f"   N={n:2d}: variance peak at beta={bpk:.3f} "
              f"(analytic beta_c={analytic_betac(n,1.0):.3f})")
    for ax, ttl, yl in [(axM, "Mean readout (noisy)", "mean R"),
                        (axV, "Trial-to-trial variance", "var(R)")]:
        ax.set_xlabel(r"$\beta$ (arousal)"); ax.set_ylabel(yl)
        ax.set_title(ttl); ax.legend(fontsize=8); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig("fig4_noise_variance.png", dpi=150)
    return out


def fig5_foil_falsification():
    print("\n[Fig 5] foil falsification: can each architecture make an interaction?")
    # affect levels: arousal in {-1,+1}, valence in {-1,+1} for the 2x2.
    cond2x2 = {"Threat": (-1, +1), "Excitement": (+1, +1),
               "Calm": (+1, -1), "Boredom": (-1, -1)}   # (valence, arousal)
    Nlist = EST_RANGE

    def interaction_for(readout_fn):
        m = {}
        Rneut = {n: readout_fn(0, 0, n) for n in Nlist}
        for name, (val, aro) in cond2x2.items():
            se = [Nn * (readout_fn(val, aro, Nn) - Rneut[Nn]) / Rneut[Nn]
                  for Nn in Nlist]
            m[name] = np.mean(se)
        return (m["Threat"] - m["Boredom"]) - (m["Excitement"] - m["Calm"])

    # Architecture A: arousal->beta, valence->g
    def A(val, aro, n):
        b = BETA0 + aro * (BETA_HI - BETA0 if aro > 0 else BETA0 - BETA_LO)
        g = G0 + val * (G_POS - G0 if val > 0 else G0 - G_NEG)
        return R_mean(beta=b, g=g, n=n)

    # Architecture B: single knob alpha, ADDITIVE in (valence, arousal); beta,g fixed
    def B(val, aro, n):
        alpha = ALPHA0 * (1.0 + 0.18 * aro + 0.18 * val)   # additive => no interaction
        return R_mean(beta=BETA0, g=G0, n=n, alpha=alpha)

    # Architecture C: transient input shock, ADDITIVE amplitude; beta,g,alpha fixed
    def C(val, aro, n):
        amp = 0.20 * (1.0 + 0.5 * aro + 0.5 * val)         # additive => no interaction
        return R_mean(beta=BETA0, g=G0, n=n, shock_amp=max(amp, 0.0))

    iA, iB, iC = interaction_for(A), interaction_for(B), interaction_for(C)
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    names = ["A: beta&g", "B: alpha-only", "C: input-shock"]
    vals = [iA, iB, iC]
    ax.bar(names, np.abs(vals), color=["#2ca02c", "#999999", "#999999"])
    ax.set_ylabel("|valence x arousal interaction| (dots)")
    ax.set_title("Only the two-knob beta/g routing yields an interaction")
    for i, v in enumerate(vals):
        ax.text(i, abs(v), f"{v:+.3f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout(); fig.savefig("fig5_foil_falsification.png", dpi=150)
    print(f"   interaction  A(beta&g)={iA:+.4f}  B(alpha)={iB:+.4f}  C(shock)={iC:+.4f}")
    return iA, iB, iC


# ============================ MAIN ========================================
def main():
    print("=" * 70)
    print("OCOS AFFECT SPINE  --  consolidated figure + report generator")
    print(f"N_NODES={N_NODES} alpha0={ALPHA0} beta0={BETA0} "
          f"g0={G0} I={I_AMP} T={T_TOTAL} dt={DT} placements={N_PLACE}")
    print("Condition -> (beta, g):")
    for k, v in CONDITIONS.items():
        print(f"   {k:11s} beta={v[0]:.3f} g={v[1]:.2f}")
    print("=" * 70)

    fig1_suppression_collapse()
    fig2_analytic_boundary()
    fig3_conditions_interaction()
    fig4_noise_variance()
    fig5_foil_falsification()

    print("\nSaved: fig1_suppression_collapse.png, fig2_analytic_boundary.png,")
    print("       fig3_conditions_interaction.png, fig4_noise_variance.png,")
    print("       fig5_foil_falsification.png")
    print("=" * 70)


if __name__ == "__main__":
    main()
