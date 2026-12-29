// Called only after the simulator has stopped. Compare to the object at
// acquisition time, before the hands moved it, never its terminal position.
function landmarks(prefix, belief, field, key) {
  return (ep, samples) => {
    if (!ep.perception_stats) return
    const delta = s => Math.abs(s.scene.time_s - ep.observation_s)
    const ref = samples.reduce((a, b) => delta(a) < delta(b) ? a : b).scene
    const error = (xyz, name) => 100 * Math.hypot(...xyz.map((v, i) => v - ref.objects[name].position_m[i]))
    // The judge's object position is the *terminal* centre. Recover both visual
    // estimates from the persisted episode beliefs that fed the actions.
    const beliefs = Object.fromEntries(ep.final.episode.beliefs.map(b => [b.key, b.value]))
    ep[`perceived_${prefix}_xyz`] = beliefs[belief][field]
    ep.target_xyz = beliefs['target.place'].target_xyz
    ep[`${prefix}_est_err_cm`] = error(ep[`perceived_${prefix}_xyz`], key)
    ep.target_est_err_cm = error(ep.target_xyz, 'target_pad')
    ep.reference_s = ref.time_s
    ep.cov_trace_before = ep.perception_stats.cov_trace_before
    ep.cov_trace_after = ep.perception_stats.cov_trace_after
  }
}

export const evaluate = landmarks('box', 'box.pick', 'box_xyz', 'carry_box')
const dexLandmarks = landmarks('obj', 'dex.pick', 'obj_xyz', 'dex_object')

// The tactile estimate is compared with the object when the grasp was
// confirmed, before the lift: the scene sample nearest the snapshot time.
export function evaluateDex(ep, samples) {
  dexLandmarks(ep, samples)
  if (!ep.perception_stats) return
  const beliefs = Object.fromEntries(ep.final.episode.beliefs.map(b => [b.key, b.value]))
  const obj = beliefs['dex.pick']
  // The persisted object belief is the fused one; score vision on its own.
  if (obj.vision_xyz) {
    ep.perceived_obj_xyz = obj.vision_xyz
    const ref = nearest(samples, ep.reobservation?.time_s ?? ep.observation_s)
    ep.obj_est_err_cm = error(obj.vision_xyz, ref.objects.dex_object.position_m)
  }
  if (ep.vision_initial_xyz)
    ep.obj_est_err_initial_cm = error(ep.vision_initial_xyz, nearest(samples, ep.observation_s).objects.dex_object.position_m)
  ep.cov_trace_after_vision = ep.cov_trace_after_vision ?? ep.cov_trace_after
  if (!ep.contact) return
  const ref = nearest(samples, ep.contact.contact_time_s)
  const truth = ref.objects.dex_object.position_m
  ep.contact_reference_s = ref.time_s
  ep.tactile_est_err_cm = error(ep.contact.object_center_fk, truth)
  ep.fused_est_err_cm = error(ep.contact.fused_xyz, truth)
}

function nearest(samples, t) {
  return samples.reduce((a, b) => Math.abs(a.scene.time_s - t) < Math.abs(b.scene.time_s - t) ? a : b).scene
}

function error(xyz, truth) {
  return 100 * Math.hypot(...xyz.map((v, i) => v - truth[i]))
}
