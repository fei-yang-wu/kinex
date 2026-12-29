"""No model calls. Enforce the boundary between onboard diagnostics and offline scoring."""
import json

import pytest
import rsi_loop


def test_diagnosis_uses_only_matching_onboard_hud(tmp_path):
    trace, out = tmp_path / "trace", tmp_path / "out"
    seed = trace / "episodes/pick/seed1.json"
    seed.parent.mkdir(parents=True)
    executive = dict(executive_success=False, message="miss", duration_s=1, wall_s=2, grounder_calls=3,
                     slip_arrests=0, fresh_frame_invariant=dict(checks=1, all_ok=True))
    seed.write_text(json.dumps(dict(episode_id="ep", task="pick", seed=1, grounder="local",
                                    executive=executive, evaluation={"judge": {"sim_only": True}})))
    videos = trace / "videos/pick"
    videos.mkdir(parents=True)
    spectator = videos / "seed1_third_person.mp4"
    spectator.touch()
    with pytest.raises(FileNotFoundError):
        rsi_loop.stage_trace(trace, out)
    hud = videos / "seed1_vlm_hud.mp4"
    hud.touch()
    bundle = json.loads(rsi_loop.stage_trace(trace, out).read_text())
    assert bundle["onboard_hud"] == str(hud)
    assert not {"keyframes", "sim_only_judge", "evaluation"} & bundle.keys()
    for extra in ({"sim_only_judge": {}}, {"keyframes": ["frame.png"]}, {"onboard_hud": str(spectator)}):
        with pytest.raises(ValueError):
            rsi_loop._onboard_frames(dict(bundle, **extra), out)
