"""revision_sim.py -- simulations added in revision (Biological Cybernetics).

The sensitivity-based Selection Algorithm needs the true numerosity n. This
script evaluates readouts that need no selection, and a conditional
two-stage model in which selection is made from a coarse cue.

  linear      : fixed bank of the three networks, fixed linear readout of the
                three activations onto n (Reviewer 1's proposal, literally).
  loglin      : same bank, fixed linear readout onto log n.
  ml          : same bank, fixed maximum-likelihood (template) readout.
  cue         : two-stage model. The published selection rule is applied to a
                coarse cue n_cue = n * exp(b + w * xi), xi ~ N(0,1)
                (Verma & Sengupta 2023, Fig. 6, first route); the selected
                network is read with its own decoder F_beta^{-1}. Only the
                statistical properties of the cue are modelled.
  oracle      : the published rule applied to the true n (reference only).
  history     : rule applied to the previous trial's estimate
                (Sengupta et al. 2017).
  comparison  : pairwise comparison of activations (Sengupta et al. 2014),
                read by the network selected from a cue to the reference.

Arousal is applied after selection, either additively (beta + d) or
proportionally (beta * (1 + a)); valence scales g. No decoder is ever
recalibrated under an affective condition. Reported responses are the
decoder output bounded below at 1 item; the unbounded decision variable is
also stored.

Noise: Euler-Maruyama, dx = f(x) dt + sigma dW with sigma = 0.03, so the
per-step standard deviation at dt = 0.25 is sigma * sqrt(dt) = 0.015.
Dynamics and parameters are those of sel_sim.py.
"""
import json
import numpy as np
import matplotlib.pyplot as plt

M = 70; ALPHA = 2.2; I0 = 0.33; T_STIM = 5.0; T_TOT = 250.0; DT = 0.25; SIG = 0.03
INVENTORY = [0.01, 0.04, 0.15]
NS = np.arange(1, 51)
P = 96
OUT = {"P": P}


def F(x):
    xp = np.clip(x, 0., None); return xp / (1. + xp)


def MA(beta, g, n, P=P, seed=0, noise=SIG, dt=DT):
    """Mean rectified activation per placement (identical to sel_sim.py)."""
    rng = np.random.default_rng(seed)
    x = np.zeros((P, M)); stim = np.zeros((P, M))
    for p in range(P): stim[p, rng.choice(M, size=int(n), replace=False)] = 1.
    ns = int(round(T_TOT / dt)); ss = int(round(T_STIM / dt)); sq = np.sqrt(dt)
    for t in range(ns):
        Fx = F(x); S = Fx.sum(axis=1, keepdims=True)
        I = I0 * stim if t < ss else 0.
        x = x + dt * (-x + g * (ALPHA * Fx - beta * (S - Fx)) + I)
        if noise > 0: x = x + noise * sq * rng.standard_normal(x.shape)
        np.clip(x, -5., 50., out=x)
    return np.clip(x, 0., None).sum(axis=1) / M


def bank(add=0.0, scale=1.0, g=1.0, seed0=0):
    """Activations of the three fixed networks: array [n, placement, network].
    Realised inhibition is beta * scale + add."""
    out = np.zeros((len(NS), P, len(INVENTORY)))
    for i, n in enumerate(NS):
        for j, b in enumerate(INVENTORY):
            out[i, :, j] = MA(b * scale + add, g, int(n), seed=seed0 + 100 * int(n))
    return out


# ---------------------------------------------------------------- calibration
print("calibration ...", flush=True)
CAL = bank(seed0=11)
mu = CAL.mean(1)


def mono_span(v):
    best = (0, 1); i = 0
    while i < len(v) - 1:
        j = i
        while j < len(v) - 1 and v[j + 1] > v[j]: j += 1
        if j - i > best[1] - best[0]: best = (i, j)
        i = max(j + 1, i + 1)
    return best[0] + 1, best[1] + 1


fits = {}
for j, b in enumerate(INVENTORY):
    lo, hi = mono_span(mu[:, j])
    sl, ic = np.polyfit(mu[lo - 1:hi, j], NS[lo - 1:hi], 1)
    fits[b] = (sl, ic, lo, hi)
    print(f"  beta={b:.2f}: monotone {lo}..{hi}")


def sensitivity(b, n):
    j = INVENTORY.index(b); c = mu[:, j]
    return (c[min(n, 49)] - c[n - 2]) / 2.0 if n >= 2 else c[1] - c[0]


def rule(v):
    """Published selection rule, applied to a value v (true n or a cue)."""
    v = int(np.clip(np.rint(v), 1, 50))
    ok = [b for b in INVENTORY if fits[b][2] <= v <= fits[b][3]] or INVENTORY
    return max(ok, key=lambda b: sensitivity(b, v))


RULE = {int(n): rule(n) for n in NS}
OUT["selection_by_n"] = {str(k): v for k, v in RULE.items()}
OUT["monotone_spans"] = {str(b): fits[b][2:] for b in INVENTORY}


def Finv(b, a):
    sl, ic, _, _ = fits[b]; return sl * a + ic


Xc = CAL.reshape(-1, 3); yc = np.repeat(NS, P); Xa = np.c_[Xc, np.ones(len(Xc))]
W_LIN = np.linalg.lstsq(Xa, yc, rcond=None)[0]
W_LOG = np.linalg.lstsq(Xa, np.log(yc), rcond=None)[0]
VAR = CAL.var(1).mean(0) + 1e-9
OUT["readout_weights"] = {"linear": W_LIN.tolist(), "loglin": W_LOG.tolist()}


def dec_lin(A): return np.c_[A, np.ones(len(A))] @ W_LIN
def dec_loglin(A): return np.exp(np.c_[A, np.ones(len(A))] @ W_LOG)


def dec_ml(A):
    ll = -(((A[:, None, :] - mu[None]) ** 2) / VAR).sum(2)
    return NS[ll.argmax(1)].astype(float)


# ---------------------------------------------------------------- test sets
CONDS = {"neutral": dict(), "db01": dict(add=0.01), "db02": dict(add=0.02), "db04": dict(add=0.04),
         "prop025": dict(scale=1.25), "prop1": dict(scale=2.0),
         "g085": dict(g=0.85), "g115": dict(g=1.15)}
TEST = {}
for k, kw in CONDS.items():
    print(f"test set {k} ...", flush=True)
    TEST[k] = bank(seed0=5000, **kw)


def estimates(cond, kind, w=0.25, bias=0.0, seed=1):
    """Decision variable (unbounded) per [n, placement]."""
    T = TEST[cond]; rng = np.random.default_rng(seed)
    est = np.zeros((len(NS), P))
    for i, n in enumerate(NS):
        A = T[i]
        if kind == "oracle":
            b = RULE[int(n)]; est[i] = Finv(b, A[:, INVENTORY.index(b)])
        elif kind == "cue":
            cue = n * np.exp(bias + w * rng.standard_normal(P))
            for p in range(P):
                b = rule(cue[p]); est[i, p] = Finv(b, A[p, INVENTORY.index(b)])
        elif kind == "linear": est[i] = dec_lin(A)
        elif kind == "loglin": est[i] = dec_loglin(A)
        elif kind == "ml": est[i] = dec_ml(A)
    return est


def resp(e): return np.maximum(e, 1.0)            # reported response, at least 1 item
def err(e): return resp(e).mean(1) - NS           # mean signed error of responses


KINDS = ["oracle", "cue", "linear", "loglin", "ml"]
SHOW = [1, 2, 4, 6, 10, 14, 20, 30, 40, 50]
DV = {k: {c: estimates(c, k) for c in CONDS} for k in KINDS}
for kind in KINDS:
    print(f"\n== {kind} (responses) ==   n: " + " ".join(f"{s:6d}" for s in SHOW))
    for c in CONDS:
        e = err(DV[kind][c])
        print(f"   {c:8s} " + " ".join(f"{e[s - 1]:+6.1f}" for s in SHOW))
OUT["signed_error"] = {k: {c: [round(float(x), 2) for x in err(DV[k][c])] for c in CONDS} for k in KINDS}
OUT["dv_mean_minus_n"] = {k: {c: [round(float(x), 2) for x in DV[k][c].mean(1) - NS] for c in CONDS} for k in KINDS}
clipped = {k: {c: float((DV[k][c] < 1).mean()) for c in CONDS} for k in KINDS}
OUT["share_clipped"] = clipped
print("\nshare of responses bounded at 1:", {k: {c: round(v, 3) for c, v in d.items() if v > 0} for k, d in clipped.items()})

# ---------------------------------------------------------------- trial-level accuracy (neutral)
rng_c = np.random.default_rng(7)
CUE_ALONE = NS[:, None] * np.exp(0.25 * rng_c.standard_normal((len(NS), P)))


def metrics(e, lo, hi):
    r = resp(e)[lo - 1:hi]; n = NS[lo - 1:hi, None]
    d = r - n
    return dict(mean_abs_bias=float(np.abs(d.mean(1)).mean()), MAE=float(np.abs(d).mean()),
                RMSE=float(np.sqrt((d ** 2).mean())), SD=float(r.std(1).mean()),
                exact=float((np.rint(r) == n).mean()))


BANDS = [(1, 4), (5, 12), (13, 50)]
acc = {}
for k in KINDS + ["cue_alone"]:
    e = CUE_ALONE if k == "cue_alone" else DV[k]["neutral"]
    acc[k] = {f"{lo}-{hi}": metrics(e, lo, hi) for lo, hi in BANDS}
OUT["accuracy_neutral"] = acc
print("\ntrial-level accuracy, neutral (MAE / RMSE / SD / exact):")
for k in acc:
    print(f"   {k:10s} " + "  ".join(f"[{b}] {v['MAE']:.2f}/{v['RMSE']:.2f}/{v['SD']:.2f}/{v['exact']:.2f}"
                                       for b, v in acc[k].items()))

# monotonicity of neutral mean responses, with standard errors
mono = {}
for k in KINDS:
    r = resp(DV[k]["neutral"]); m = r.mean(1); se = r.std(1) / np.sqrt(P)
    dec = [(int(i + 1), int(i + 2), round(float(m[i] - m[i + 1]), 2),
            bool(m[i] - m[i + 1] > 1.96 * np.hypot(se[i], se[i + 1])))
           for i in range(49) if m[i + 1] < m[i]]
    mono[k] = dec
OUT["monotonicity_neutral"] = mono
print("\nneutral decreases (n, n+1, size, significant):", mono)

# ---------------------------------------------------------------- cue sweep and cue bias
WS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
sweep = {"neutral_mae_bias": [], "db01": {n: [] for n in [4, 14, 30, 50]}}
for w in WS:
    e0 = err(estimates("neutral", "cue", w=w, seed=3)); e1 = err(estimates("db01", "cue", w=w, seed=3))
    sweep["neutral_mae_bias"].append(float(np.abs(e0[:40]).mean()))
    for n in [4, 14, 30, 50]: sweep["db01"][n].append(float(e1[n - 1]))
OUT["cue_sweep"] = {"w": WS, "neutral_mean_abs_bias_n1_40": sweep["neutral_mae_bias"],
                    "db01": {str(k): v for k, v in sweep["db01"].items()},
                    "cv_of_cue": [float(np.sqrt(np.exp(w ** 2) - 1)) for w in WS]}
print("\ncue sweep:", {k: v for k, v in OUT["cue_sweep"].items()})
bias = {}
for bb in [-0.2, 0.0, 0.2]:
    bias[str(bb)] = {c: [round(float(x), 2) for x in err(estimates(c, "cue", bias=bb, seed=4))] for c in ["neutral", "db01"]}
OUT["cue_bias"] = bias
print("\ncue bias (signed error at n=4,5,12,13,14,30,50):")
for bb, d in bias.items():
    for c, v in d.items():
        print(f"   b={bb:5s} {c:8s} " + " ".join(f"{v[n - 1]:+5.1f}" for n in [4, 5, 12, 13, 14, 30, 50]))

# ---------------------------------------------------------------- relative error profiles
REL_C = ["db01", "db02", "prop025", "prop1", "g085", "g115"]
rel = {k: {c: err(DV[k][c]) / NS for c in REL_C} for k in ["cue", "loglin", "linear", "ml"]}
OUT["relative_error"] = {k: {c: [round(float(x), 3) for x in v] for c, v in d.items()} for k, d in rel.items()}
for k in ["cue", "loglin"]:
    print(f"\nrelative error ({k}): ranges n<=4 | n>=13")
    for c in REL_C:
        v = rel[k][c]
        print(f"   {c:8s} {v[:4].min():+.2f}..{v[:4].max():+.2f} | {v[12:].min():+.2f}..{v[12:].max():+.2f}")

# ---------------------------------------------------------------- history-based selection
rng = np.random.default_rng(11)


def seq_2017(T=4000):
    Pswitch = [0.10, 0.15, 0.22, 0.32, 0.46, 0.68, 1.0]; s = []; typ = 0; run = 0
    for t in range(T):
        if t > 0 and rng.random() < Pswitch[min(run, 6)]: typ = 1 - typ; run = 0
        run += 1
        s.append((int(rng.choice([1, 2, 3, 4, 5, 6])) if typ == 0 else int(rng.choice([24, 26, 28, 30, 32, 34])), typ))
    return s


def run_history(seq, cond):
    T = TEST[cond]; prev = None; rows = []
    for n, typ in seq:
        A = T[n - 1, rng.integers(P)]
        b = rule(prev) if prev is not None else RULE[n]
        nh = max(Finv(b, A[INVENTORY.index(b)]), 1.0); rows.append((n, typ, nh, b)); prev = nh
    return rows


hist = {}
for cond in ["neutral", "db01"]:
    r = run_history(seq_2017(), cond)
    typ = np.array([x[1] for x in r]); e = np.array([x[2] - x[0] for x in r])
    sw = np.r_[False, typ[1:] != typ[:-1]]
    hist[cond] = {"small_nonswitch": float(e[(typ == 0) & ~sw].mean()),
                  "small_switch": float(e[(typ == 0) & sw].mean()),
                  "large_nonswitch": float(e[(typ == 1) & ~sw].mean()),
                  "large_switch": float(e[(typ == 1) & sw].mean()),
                  "share_large_read_at_0.15": float(np.mean([x[3] == 0.15 for x in r[1:] if x[1] == 1]))}
    print(f"\nhistory ({cond}):", {k: round(v, 2) for k, v in hist[cond].items()})
OUT["history_2017_design"] = hist

# ---------------------------------------------------------------- comparison readout (cue-selected network)
PAIRS = [(3, 4), (8, 10), (12, 15), (24, 30), (32, 40), (40, 50)]
comp = {}
rngc = np.random.default_rng(21)
for cond in ["neutral", "db01", "g085"]:
    T = TEST[cond]; comp[cond] = []
    for r_, t_ in PAIRS:
        cues = r_ * np.exp(0.25 * rngc.standard_normal(P))          # cue to the reference display
        js = [INVENTORY.index(rule(c)) for c in cues]
        a = np.array([T[r_ - 1, p, js[p]] for p in range(P)])          # reference, network j_p
        corr = []
        for p in range(P):                                               # each pairing read by the same network
            corr.append((T[t_ - 1, :, js[p]] > a[p]).mean())
        comp[cond].append(float(np.mean(corr)))
    print(f"comparison {cond:8s}", " ".join(f"{r_}v{t_}:{p:.2f}" for (r_, t_), p in zip(PAIRS, comp[cond])))
OUT["comparison"] = {"pairs": PAIRS, **comp}

# ---------------------------------------------------------------- time-step convergence
conv = {}
for b in INVENTORY:
    nsub = [1, 2, 4, 8, 12, 16, 24, 32, 40, 50]
    curves = {dt: np.array([MA(b, 1.0, n, P=48, seed=900 + n, dt=dt).mean() for n in nsub]) for dt in [0.25, 0.125, 0.0625]}
    ref = curves[0.0625]
    conv[str(b)] = {str(dt): float(np.max(np.abs(curves[dt] - ref) / ref)) for dt in [0.25, 0.125]}
OUT["dt_convergence_max_rel_diff_vs_0.0625"] = conv
print("\ndt convergence (max relative difference in A vs dt=0.0625):", conv)

json.dump(OUT, open("revision_numbers.json", "w"), indent=1)

# ================================================================ FIGURES
C3 = {0.15: "#d62728", 0.04: "#2ca02c", 0.01: "#1f77b4"}
DCOL = {0.0: "#333333", 0.01: "#ff7f0e", 0.02: "#d62728", 0.04: "#7f0000"}

# Fig: two-stage (cue-guided) model
fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(16.5, 4.6))
for b in INVENTORY[::-1]:
    jj = INVENTORY.index(b); lo, hi = fits[b][2], fits[b][3]
    a1.plot(NS, mu[:, jj], "-", color=C3[b], lw=1.2, alpha=.45)
    a1.plot(NS[lo - 1:hi], mu[lo - 1:hi, jj], "o-", color=C3[b], ms=3, lw=2,
            label=rf"$\beta$={b:.2f} (monotone {lo}--{hi})")
a1.set_xlabel("numerosity $n$"); a1.set_ylabel("mean activation $A$")
a1.set_title("(A) Each inhibition strength codes one range"); a1.legend(fontsize=8); a1.grid(alpha=.25)
for c, d in [("neutral", 0.0), ("db01", 0.01), ("db02", 0.02), ("db04", 0.04)]:
    a2.plot(NS, err(DV["cue"][c]), "o-", ms=2.5, color=DCOL[d], lw=1.8, label=rf"$\Delta\beta$={d:.2f}")
a2.plot(NS, err(DV["oracle"]["db01"]), "--", color="0.55", lw=1.2, label=r"$\Delta\beta$=0.01, selection from true $n$")
a2.axhline(0, color="k", lw=.8); a2.set_xlabel("numerosity $n$"); a2.set_ylabel("signed error of response (items)")
a2.set_title("(B) Arousal displaces $\\beta$ from its cue-selected value"); a2.legend(fontsize=8); a2.grid(alpha=.25)
for n, c in zip([4, 14, 30, 50], ["#9467bd", "#2ca02c", "#ff7f0e", "#d62728"]):
    a3.plot(WS, sweep["db01"][n], "o-", color=c, lw=2, label=f"$n$={n}, $\\Delta\\beta$=0.01")
a3b = a3.twinx(); a3b.plot(WS, sweep["neutral_mae_bias"], "s--", color="0.4", lw=1.4)
a3b.set_ylabel("neutral mean |bias|, $n\\leq40$ (grey)", color="0.35"); a3b.set_ylim(0, 6)
a3.axhline(0, color="k", lw=.8); a3.set_xlabel("cue noise $w$ (log-scale SD of the cue)")
a3.set_ylabel("signed error (items)"); a3.set_title("(C) Robustness to the precision of the cue")
a3.legend(fontsize=8, loc="center left", bbox_to_anchor=(0.0, 0.42)); a3.grid(alpha=.25)
fig.tight_layout(); fig.savefig("fig7_selection.png", dpi=160); plt.close(fig)

# Fig: error profiles across set size
fig, (b1, b2, b3) = plt.subplots(1, 3, figsize=(16.5, 4.6), sharey=True)
sty = {"db01": ("#ff7f0e", "-", r"arousal $\beta+0.01$"), "db02": ("#d62728", "-", r"arousal $\beta+0.02$"),
       "prop025": ("#ff7f0e", ":", r"arousal $1.25\,\beta$"), "prop1": ("#d62728", ":", r"arousal $2\,\beta$"),
       "g085": ("#2ca02c", "--", "valence $g$=0.85"), "g115": ("#17becf", "--", "valence $g$=1.15")}
panels = [(b1, "cue", ["db01", "db02", "g085", "g115"], "(A) Two-stage model, additive arousal"),
          (b2, "cue", ["db01", "prop025", "prop1", "g085"], "(B) Two-stage model, additive vs proportional"),
          (b3, "loglin", ["db01", "db02", "g085", "g115"], "(C) Fixed bank, log-linear readout")]
for ax, k, cs, ttl in panels:
    for c in cs:
        col, ls, lab = sty[c]; ax.plot(NS, 100 * rel[k][c], ls, color=col, lw=2, label=lab)
    ax.axhline(0, color="k", lw=.8); ax.set_xlabel("numerosity $n$"); ax.set_title(ttl)
    ax.grid(alpha=.25); ax.set_ylim(-100, 130); ax.legend(fontsize=8)
b1.set_ylabel("relative error, $100(\\hat n-n)/n$ (%)")
fig.tight_layout(); fig.savefig("fig8_signature.png", dpi=160); plt.close(fig)

# Fig: readouts that need no selection, and the comparison readout
fig, (c1, c2, c3) = plt.subplots(1, 3, figsize=(16.5, 4.6))
KC = {"linear": ("#e377c2", "-", "fixed bank, linear onto $n$"), "loglin": ("#9467bd", "-", "fixed bank, linear onto $\\log n$"),
      "ml": ("#8c564b", "-", "fixed bank, max. likelihood"), "cue": ("#1f77b4", "--", "two-stage (cue, $w$=0.25)")}
for k, (col, ls, lab) in KC.items():
    c1.plot(NS, err(DV[k]["neutral"]), ls, color=col, lw=1.8, label=lab)
    c2.plot(NS, err(DV[k]["db01"]), ls, color=col, lw=1.8, label=lab)
for ax, t in [(c1, "(A) Neutral state"), (c2, r"(B) Arousal, $\beta+0.01$")]:
    ax.axhline(0, color="k", lw=.8); ax.set_xlabel("numerosity $n$"); ax.set_ylabel("signed error of response (items)")
    ax.set_title(t); ax.grid(alpha=.25)
c1.set_ylim(-8, 8); c1.legend(fontsize=8)
xs = np.arange(len(PAIRS)); wd = 0.27
for o, (cond, col, lab) in enumerate([("neutral", "0.4", "neutral"), ("db01", "#ff7f0e", r"arousal $\beta+0.01$"),
                                       ("g085", "#2ca02c", "valence $g$=0.85")]):
    c3.bar(xs + (o - 1) * wd, comp[cond], wd * 0.95, color=col, label=lab)
c3.axhline(0.5, color="k", lw=.8, ls=":"); c3.set_xticks(xs)
c3.set_xticklabels([f"{a} vs {b}" for a, b in PAIRS], fontsize=8)
c3.set_ylabel("P(larger set judged larger)"); c3.set_ylim(0, 1.05)
c3.set_title("(C) Comparison readout (cue-selected network)"); c3.legend(fontsize=8, loc="lower left"); c3.grid(alpha=.25, axis="y")
fig.tight_layout(); fig.savefig("fig9_readouts.png", dpi=160); plt.close(fig)
print("\nsaved fig7_selection.png, fig8_signature.png, fig9_readouts.png, revision_numbers.json")
