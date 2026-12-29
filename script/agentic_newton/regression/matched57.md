# Matched control, historical retention and a fresh-agent trial

Local simulation on MEL06271D, 16 December 2026. The [review page](../../../logs/device_regression/matched57-20261216/index.html)
links each third-person recording and its evidence. The [audit](../../../logs/device_regression/matched57-20261216/results.json)
holds all 57 baseline rows. See the [protocol](README.md) for scope and commands.

## Task retention

| Cohort | Physical passes | Device checks passed | Checked cases |
|---|---:|---:|---:|
| G1 Newton | 6 | 11 | 13 |
| Vega Wuji | 23 | 23 | 23 |
| HALO | 20 | 21 | 21 |
| Total | 49 | 55 | 57 |

The audit re-decoded 21,222 spectator frames and verified every task, seed, supplied goal kind, Vega clip and HALO role. The 57 occurrences include repeated door bootstraps. Their 53 distinct task, seed and role combinations are not independent trials. Earlier simulation builds and the changed recording protocol preclude attributing all losses to the devices. HALO uses historical privileged scene inputs for simulation-only evaluation.

The scripts that ran without a stored habit retained 36/43 wins. Candidate validations retained 7/7, and active workflows retained 6/7. These groups cover different tasks. Registering a candidate after alignment is not execution of a saved workflow. A fresh workspace can still run a fully scripted controller.

| Case | Observed loss |
|---|---|
| 2 · bimanual | Both alignment checks passed. Only the second object was on target. |
| 4 · shelf | Released off the mat, 2.559 m centre error. |
| 6 · doorway | Released on the mat, lying on its side. |
| 7 · slalom | Retry refused at 138.9 mm start error. No lift. |
| 8 · moving target | Released off the mat, 319 mm centre error. |
| 10 · drawer | Opened 263 mm. Retry refused at 74.6 mm start error. No lift. |
| 11 · multi-table | One robot fall. This case had also failed in a later historical evaluation. |
| 41 · dexterous transport | Grasp confirmed, then object dropped. A pre-motion state-read timeout was archived and the same case retried without changing the prior store. |

The two refusals used a 40 mm limit. They establish which attempts were blocked. The outcomes without those checks are unknown. Six other failed cases passed their local checks. The task judge remains necessary.

## Matched G1 local pick and place

All three seed-0 runs passed, with zero falls. The controller-only recording took 84.48 simulated seconds at 64.0 mm error. The earlier six-device pilot took 119.08 s at 66.6 mm. Baseline case 5 repeated with devices and took 81.84 s at 54.7 mm. Recording cadence was identical. The initial pair used an 8,000-tick ceiling and all 13 G1 baselines used 12,000. None of the three hit its ceiling. This spread cannot isolate the latency cost of the checks.

## Fresh-agent pilot outside the 57

A frozen gpt-6.3-astra agent proposed subgoals on G1 moving-target seed 0. It received the task, bounded skills, the preceding intent and the current episode's onboard observations. Five devices were available, with no habit service, no saved prior, no whole-task program and no automatic placement retargeting. Low-level skills and calibrated perception were supplied.

A duplicate tick field interrupted the first attempt before the model could act on a pad observation. The [corrected attempt](../../../logs/device_regression/matched57-20261216/fresh-retry/audit.json)
started empty, issued ten decisions, used seven pad measurements and passed at 55.3 mm with no fall. It redirected **between walks**. No model call was issued in motion.

* At tick 4,377 the pad estimate changed by 185 mm. The next reading was another 192 mm away, failing the 55 mm agreement check. At tick 4,414 the walk ended. This left 37 ticks or 0.74 simulated seconds, spanning 1.363 wall seconds. Ten measured CLI calls took 4.046–5.937 wall seconds with a 4.818 s median.
* The second walk had a single conflicting reading with 29.449 wall seconds left. The missing confirmation also suppressed this request. Faster inference alone would leave that failure mode intact.

The successful placement is evidence of within-episode adaptation using supplied skills. In-motion replanning, improvement across episodes and hardware performance remain unverified. Pilot testing stopped at this result.

The output directory keeps the original and resumed HALO manifests, the initial and corrected adapter hashes, recording hashes, and the native renderer before the optional agent entry point was added. The controller branch received the same arguments throughout. No robot hardware was involved.
