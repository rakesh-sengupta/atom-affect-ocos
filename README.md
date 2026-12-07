# Code for "Arousal as competition, valence as drive"

Python 3 with `numpy` and `matplotlib` (tested with numpy 1.26, matplotlib 3.8).
All random number generators are seeded, so every run reproduces the stored
figures and numbers exactly. Run each script from the directory where the
figures should be written, then copy the PNG files into `figures/`.

| Script | Run time | Writes | Manuscript |
|---|---|---|---|
| `ocos_affect_spine_v2.py` | ~15 min | `fig1_monotonic_range.png` | Fig. 3 (monotone range) |
| | | `fig2_boundary.png` | Fig. 4 (existence boundary, noise-free) |
| | | `fig10_stability.png`, `stability_numbers.json` | Fig. 5 (existence vs stability, closed-form monotone limit) |
| | | `fig3_conditions.png` | Fig. 9 (two-by-two design) |
| | | `fig6_normalisation.png` | Fig. 10 (normalisation) |
| | | `fig4_architecture.png` | Fig. 11 (routings, with noise) |
| | | `fig5_rt.png` | Fig. 12 (latency correlate) |
| `revision_sim.py` | ~10 min | `fig9_readouts.png` | Fig. 6 (selection-free readouts; comparison readout) |
| | | `fig7_selection.png` | Fig. 7 (two-stage, cue-guided model) |
| | | `fig8_signature.png` | Fig. 8 (error profiles; additive vs proportional arousal) |
| | | `revision_numbers.json` | Table 1 and every value quoted in Sections 2.5 and 3.3 to 3.6 |
| `sel_sim.py` | ~20 s | `fig7_selection.png` (old version) | selection from the true n; reference only, not used for predictions |

Figure numbers follow the order in which the figures appear in the compiled
manuscript; Figs. 1 and 2 are diagrams. Figure 13 (the affective plane) is drawn in TikZ from closed-form
expressions and needs no script.

Notes
- Noise is additive diffusion integrated by Euler-Maruyama:
  `x += dt*f(x) + sigma*sqrt(dt)*N(0,1)` with `sigma = 0.03`, so the per-step
  standard deviation at `dt = 0.25` is 0.015.
- `revision_sim.py` reports responses bounded below at one item; the unbounded
  decision variable is stored under `dv_mean_minus_n` in `revision_numbers.json`.
- Logs of the runs used for the manuscript: `revision_sim_output.log`,
  `spine_revision_output.log`.
