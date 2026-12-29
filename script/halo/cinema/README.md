# HALO offline cinema (Phase 1: look-dev)

Simulation-only offline rendering. These scripts read a recorded
`trajectory_50hz.npz` (opt-in through `HALO_RECORD_TRAJECTORY`). Perception,
control and habits never read it.

| Step | Script | Python |
| --- | --- | --- |
| 1 | `export_mujoco.py world <traj> <build>`: room meshes, prop boxes, robot rest frames and meshes | kinex-sim HALO env |
| 2 | `export_mujoco.py parity <traj> <build>/parity_mujoco.npz`: MuJoCo reference image and silhouettes | kinex-sim HALO env |
| 3 | `stage.py <traj> <build>`: `stage.usdc`, `bindings.npz` and `stage_summary.json` | ImitationLab `isaaclab` env (pxr) |
| 4 | `render.py parity\|bench\|hero <traj> <build> ...`: ovrtx PathTracing | ImitationLab `isaaclab` env (ovrtx only) |
| 5 | `agx.py <in.npz> <out.png> [--depth d.png]`: AgX view, dither, blowout and banding checks | Blender 4.2 bundled Python (OCIO) |
| 6 | `report.py parity\|contact ...`: parity composite and finger penetration | ImitationLab `isaaclab` env |

`shots.py` holds the cameras: physical 36 × 20.25 mm gate, one EV100 for all
shots, and an exposure f-stop equal to the lens f-stop. Robot links are driven
by the recorded MJCF body poses through a fixed per-link correction found by ICP
against the MJCF visual meshes (residual 0 mm). There is no FK and no mimic-joint
reconstruction.

## Phase 2: full-episode film and AR cognition HUD (`05_dex_tactile_reaim/reaim_1`)

| Step | Script | Python |
| --- | --- | --- |
| 7 | `film_plan.py <traj> <build> <out>/frames.jsonl`: stride-2 (25 fps) camera plan, 50 mm wide / 85 mm medium blend, zero-phase smoothing with 0.5 s look-ahead, macro cutaway activity; exact K and T_world_cam per frame | ImitationLab `isaaclab` env |
| 8 | `export_mujoco.py film_masks <traj> <frames.jsonl> <dir>`: G1-only silhouette per film frame (HUD occluder) | kinex-sim HALO env |
| 9 | `render.py compare <traj> <build> <dir>` + `report.py mode_compare ...`: render-mode comparison sheet | as above |
| 10 | `render_film.py <traj> <build> <frames.jsonl> <dir> --mode rtpt --steps 1 --no-dof --pass main\|macro`: ovrtx HdrColor + DistanceToImagePlaneSD per frame; HDR staged for `agx.py watch` (verified PNG, then the npz is deleted); depth kept as 16-bit mm PNG | ImitationLab `isaaclab` env |
| 11 | `hud_data.py data ...` / `hud_data.py occluders ...`: HUD state from onboard records only; G1-only occluder depth | ImitationLab `isaaclab` env |
| 12 | `hud/hud_render.mjs` with `hud/hud.html`: deterministic `setFrame(i)` page, headless Chrome over raw CDP | Node >= 22, no packages |
| 13 | `finalize.py encode\|manifest ...`: libx264 crf 16 / preset slow / yuv420p, `ffprobe.json`, `manifest.json` | ImitationLab `isaaclab` env |

Notes from the measurements:

- `step()` returns before the GPU finishes; time a frame through the CPU readback (`map`).
- Switching ovrtx between two render products costs about 8 s, so main and macro render as separate passes.
- Real-Time Path-Tracing with the post-process DoF leaves ragged halos at in-focus silhouettes (f/2.8 and f/8); the film renders with DoF off.
- The first render of each product compiles shaders (about 30-70 s); later frames take 0.5 s (RTPT, 1 step, 1080p).
- `rendermode` tokens in ovrtx 0.6.0: `PathTracing`, `Real-Time Path-Tracing`, `Minimal`.
