# Reliability frontiers of Hyperloop levitation stability

Code and results of the paper

> Y.-G. Wu, B.-R. Peng, *Reliability frontiers and failure pathways of Hyperloop levitation stability on a periodically supported guideway*, submitted to Reliability Engineering & System Safety.

An electromagnetically levitated vehicle with PD control moves over a periodically supported beam. The code decides for every pair of control gains whether the levitation is stable, treats the position of the stability boundary as a random capacity, and computes *reliability frontiers*: the largest proportional gains that meet a target reliability index when the parameters of the vehicle and of the guideway are uncertain.

## Contents

| Folder | Contents |
|---|---|
| `code/` | all scripts; `code/legacy/` holds the Hill solver, the finite-element beam model and the nonlinear transient model that the scripts build on |
| `results/` | packed results behind every figure, table and number of the paper (about 110 MB) |
| `figures/` | created by `make_all_figures.py` |

## Quick start

Python 3.10 or later; CPU only. The results were produced with Python 3.14, NumPy 2.5, SciPy 1.18 and Matplotlib 3.11.

```
pip install -r requirements.txt
cd code
python make_all_figures.py                      # all figures of the paper and Fig. S1, into ../figures (about half a minute)
python summarize_results.py ../results          # every number of the results section, with its meaning (about 10 s)
```

The output of the second script is stored in `results/summary_M075.txt` for comparison. The figures use Times New Roman where it is installed and a metric-compatible font elsewhere.

The label `M075` in the file names marks the result set of the paper (uniform payload, vehicle mass within ±7.5 %).

## How the code is organised

| Module | Task |
|---|---|
| `prob_stability.py` | Hill determinant, tracking of its branches, signed count of crossings: number of unstable Floquet exponents and mechanism for every gain pair (Section 3) |
| `build_gamma_table.py`, `gamma_fast.py` | compliances of the guideway for one set of guideway parameters and one speed; `gamma_fast.tube` is the equivalent beam of the steel tube |
| `reliability.py` | random variables (Table 3) and the boundary position `Kp*(Kd)`, i.e. the limit state (Section 5) |
| `surrogate.py`, `frontier_analysis.py` | quadratic surrogate of the boundary position, frontiers as quantiles, Sobol' indices, tail importance |
| `actuator.py`, `two_mass.py` | lagging amplifier and current command; vehicle with a secondary suspension |
| `fe_floquet.py` | independent finite-element Floquet model used for verification |
| `results.py`, `pooled_best.py`, `pack_results.py`, `figstyle.py` | file names, best available estimates, packing, figure style |

Every script starts with a description of its purpose, arguments, inputs and outputs.

## Where the results of the paper come from

| Part of the paper | Scripts |
|---|---|
| Section 3, Fig. 3, Supplement S1, S2: classifier and its verification | `check_convergence.py`, `validate_fe_floquet.py`, `check_speeds.py`, `check_time_domain.py`, `check_damping_model.py`, `fe_check_guideways.py`, `check_tail_speeds.py`, `check_soft_fe.py`, `check_jump_test.py`, `check_low_crossings.py`, `support_variability.py` |
| Section 5.6, Supplement S7: accuracy of the probabilities, FORM, cost | `run_mc.py`, `tail_check.py`, `check_pooled_direct.py`, `form_check.py`, `make_fig_mc_convergence.py` (Fig. S1) |
| Section 6.1, Fig. 5: vehicle level | `run_speed_frontier.py`, `screen_vehicle_vars.py`, `vehicle_covC.py` |
| Section 6.2, Fig. 6: failure pathways | `run_mechanism_map.py` |
| Section 6.3, Figs. 1 and 7, Table 4, Supplement S4, S6: guideway level | `run_double_loop.py`, `run_double_loop_direct.py`, `analyse_double_loop.py`, `analyse_double_loop_direct.py`, `bootstrap_double_loop.py`, `sensitivity_reweight.py`, `pooled_tail_mis.py`, `pooled_direct_mis.py`, `pooled_map.py`, `cov_sensitivity_mis.py`, `joint_cov.py`, `covC_pooled.py`, `combined_checks.py`, `conditional_tail.py`, `extra_checks.py` |
| Section 6.4, Fig. 8, Supplement S12: frontiers updated with measurements | `measurement_update.py`; exact identification: `value_of_information_mis.py` (uses functions of `value_of_information.py`) |
| Section 6.5, Fig. 9: speed | the double loops at `V/Vc = 0.3` and `1.25` |
| Section 6.6, Fig. 10, Table 5: choice of the gains | `design_margins.py`, `optimum_ratio.py`, `speed_range_nominal.py` |
| Section 6.7, Supplement S6, S8: small gains, lag, current command | `run_lowgain.py`, `analyse_lowgain.py`, `run_actuator.py`, `analyse_actuator.py`, `actuator_summary.py`, `check_actuator*.py` |
| Section 6.8, Fig. 11, Supplement S10, S11: acceleration and evacuated tube | `run_speedrange.py`, `analyse_speedrange.py`, `run_tube.py`, `analyse_tube.py`, `check_tube*.py`, `check_grid_effect.py`, `tables_range_tube.py` |
| Section 6.9, Fig. 12: nonlinear model | `nonlinear_check.py` |
| Section 7.2, Supplement S9: secondary suspension | `run_twomass.py`, `analyse_twomass.py`, `check_twomass.py` |

The figures are drawn by the scripts `make_fig_*.py`; `render_scene.py` renders the scene of Fig. 1(a).

## Repeating the computations

The packed results are enough for the figures and for all numbers. The files of the single guideway samples (about 10 GB) are not included; the commands below compute them again. Every sample has its own file, so that an interrupted run continues where it stopped. Work on a copy of `results/` if the published files are to be kept. The run times are for a desktop computer with the given number of processes.

```
cd code
set OMP_NUM_THREADS=1                    (Linux, macOS: export OMP_NUM_THREADS=1)

# nominal guideway
python build_gamma_table.py ../results/gamma_table_v080.npz 0.8
python run_tables.py ../results
python run_mc.py ../results/gamma_table_v080.npz ../results/mc_v080_table2_M075.npz 2000
python run_mechanism_map.py ../results/gamma_table_v080.npz ../results/mechanism_map_v080_M075.npz 2000 8
python run_speed_frontier.py ../results 0p80          (also 0p30, 1p25, and "0p80 normalM")

# two double loops per speed: 200 samples of Table 3 and 400 samples with larger scatter (about 30 min per 200 samples, 8 processes)
python run_double_loop.py ../results 200 8 2026 M075
python run_double_loop.py ../results 400 8 3031 M075_tailIS ks=0.45,zeta=0.70,rhoA=0.10
python run_double_loop.py ../results 200 8 2026 M075_v030 "" 0.3
python run_double_loop.py ../results 400 8 3031 M075_v030_tailIS ks=0.45,zeta=0.70,rhoA=0.10 0.3
python run_double_loop.py ../results 200 8 2026 M075_v125 "" 1.25
python run_double_loop.py ../results 400 8 3031 M075_v125_tailIS ks=0.45,zeta=0.70,rhoA=0.10 1.25
    then for every label:  python analyse_double_loop.py ../results <label>   and   python pack_results.py ../results <label>
python pooled_tail_mis.py ../results 300 baseline,tailIS          (also with a last argument v030 or v125)

# rows on which the instability mechanism switches: direct simulation in both loops (1-2 h, 8 processes)
python run_double_loop_direct.py ../results 200 8 500 2026 M075
python run_double_loop_direct.py ../results 400 8 500 3031 M075_tailIS ks=0.45,zeta=0.70,rhoA=0.10 0.8 tip
python run_double_loop_direct.py ../results 200 8 500 2026 M075_v030 "" 0.3 v030
python run_double_loop_direct.py ../results 200 8 500 3031 M075_v030_tailIS ks=0.45,zeta=0.70,rhoA=0.10 0.3 v030
python analyse_double_loop_direct.py ../results 1000 M075
python pooled_direct_mis.py ../results v080                       (also v030)

# extensions (22 processes)
python run_lowgain.py ../results v080 22                          (also v030, v125; about 10 min each), then analyse_lowgain.py
python run_actuator.py ../results v080 22                         (also v030, v125; about 20 min each), then analyse_actuator.py
python run_twomass.py ../results v080 22                          (also v030, v125), then analyse_twomass.py
python conditional_tail.py ../results run 22                      (about 1 h)
python run_speedrange.py ../results 22                            (about 40 min), then analyse_speedrange.py
set RESS_TUBE=vacuum                     (Linux, macOS: export RESS_TUBE=vacuum; without it: tube without the pre-stress)
python run_tube.py ../results 22                                  (about 15 min), then analyse_tube.py

# nonlinear transient model
python nonlinear_check.py legacy ../results 12000 1000 8
```

Scripts that evaluate the packed samples and need no classifier runs, for example `design_margins.py`, `measurement_update.py`, `pooled_tail_mis.py`, `pooled_direct_mis.py`, `optimum_ratio.py`, `cov_sensitivity_mis.py`, `form_check.py` and `make_fig_mc_convergence.py`, can be started directly.

## Data from other sources

- `results/Karel_hr.csv` contains the stability boundaries of Fig. 2 of van Leijden et al. (2026), read from the published figure with `redigitise_karel.py`. Please cite the original paper when using them.
- `results/gpu_fig4_192_compact.npz` contains the time-domain finite-element simulations on the 16 × 12 gain grid. They were computed on a GPU; `python check_time_domain.py ../results run 12` repeats twelve of them with the CPU model in `code/legacy/finite_mission_transient.py`.

The model of the coupled system follows van Leijden et al. (2026), and the names `karel_*.py` refer to that work; the implementation here is independent.

## Citation and licence

If you use the code or the results, please cite the paper (see `CITATION.cff`). The code and the results are released under the MIT licence (`LICENSE`).