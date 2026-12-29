// Vision-driven pick-and-place missions shared by the box and the five-finger
// showcases. A spec names the landmarks, stages, programs and tolerances.
import assert from 'node:assert/strict'
import { join } from 'node:path'
import { harden, match, motionStage, observe, persist, programs, resetMemory, savePlan, verdict } from './showcase.mjs'

const direct = programs + 'stage.py'
const door = { role: 'chain', skill: 'door', domain: 'halo.door', habit_id: 'halo-door' }

export const box = {
  skill: 'box-pick-place', prior: 'box-pick-place', entry: programs + 'halo_pick_place.py',
  observer: 'observe_rgbd.py', perceive: 'perceive_box_rgbd', localTask: 'halo/pick-place-local',
  object: ['box.pick', 'box_xyz'], airborne: 'airborne_bilateral_s', tolerance: [.12, .16],
  name: 'Bimanual visual transfer', tags: ['halo', 'rgbd'],
  applies_when: 'Orange box and cyan pad localized from RGB-D within the transfer guard',
  evidence: ['Sustained bilateral support above source', 'Settled box on target after release'],
  stages: ['pick_box', 'place_box'], label: 'camera_head/rgbd + camera_chest/rgbd',
}

export const dex = {
  skill: 'dex-pick-place', prior: 'dex-grasp', entry: programs + 'halo_dex_pick_place.py',
  observer: 'observe_dex_rgbd.py', perceive: 'perceive_dex_rgbd', localTask: 'halo/dex-pick-place',
  object: ['dex.pick', 'obj_xyz'], airborne: 'airborne_opposed_s', tolerance: [.10, .14],
  name: 'Inspire RH56 five-finger visual transfer', tags: ['halo', 'rgbd', 'inspire'],
  applies_when: 'Coral object and cyan pad localized from RGB-D within the grasp guard',
  evidence: ['Opposed thumb and four-finger hold above source', 'Settled upright on target after finger release'],
  stages: ['dex_pick', 'dex_place'], label: 'camera_head/rgbd + camera_chest/rgbd (dex)',
}

async function learn(spec, call, ep, beliefs) {
  const [belief, field] = spec.object
  const obj = beliefs[belief]
  const pad = beliefs['target.place']
  const mean = [obj[field][2], pad.target_xyz[2], obj.robot_dist_m, pad.robot_dist_m]
  // One measured source geometry, with explicit transfer tolerances in metres.
  const sd = [.035, .035, .25, .45]
  const covariance = sd.map((s, i) => sd.map((_, j) => i === j ? s*s : 0))
  const common = { domain: ep.domain, tags: spec.tags, source_episodes: [ep.id], applies_when: spec.applies_when,
    notes: 'Guard on source heights and initial planar ranges. Distances may change during transport.' }
  const { priors_revision } = await call('belief.inspect', {})
  await call('belief.save_prior', { revision: priors_revision, prior: {
    ...common, id: spec.prior, prior_data: { mean, covariance }, confidence: .5,
  } })
  const { registry_revision } = await call('habit.inspect', {})
  await call('habit.register', { registry_revision, habit: {
    ...common, id: ep.habit_id, entry: spec.entry, name: spec.name,
    guards: [{ prior_id: spec.prior, keys: [belief, 'target.place'] }],
    required_capabilities: ['camera_head.image', 'camera_head.depth', 'camera_chest.image',
      'camera_chest.depth', 'g1.robot_state', 'g1.execute_skill', 'world.now'],
  } })
}

async function plan(spec, call, ep, revision) {
  const reuse = ep.role === 'source' ? undefined : ep.habit_id
  const [pick, place] = spec.stages
  const sequence = [
    [spec.perceive, 'Three RGB-D observations localized in world coordinates'],
    [pick, spec.evidence[0], reuse, spec.object[0]],
    [place, spec.evidence[1], reuse, 'target.place'],
    ['verify_mission', 'Strict physical judge pass'],
  ]
  const invariants = ['zero falls', 'no drops']
  if (ep.role === 'chain') {
    sequence.unshift(['observe_doorway', 'Fused doorway geometry'],
      ['traverse_doorway', 'Crossing beyond x = 5.2 m', door.habit_id, 'door.geometry'])
    invariants.push('door / wall < 1 N')
  }
  const nodes = sequence.map(([id, expected_evidence, habit_id, key], i) => ({
    id, title: id.replaceAll('_', ' '), depends_on: i ? [sequence[i-1][0]] : [],
    expected_evidence, habit_id, preconditions: key ? [key] : [], invariants,
  }))
  return savePlan(call, ep, revision, nodes)
}

async function perceive(spec, call, dir) {
  const read = () => call('exec', { file: programs + spec.observer,
    args: { out_png: join(dir, 'observation.png') } }, spec.label)
  let result = await read()
  for (const yaw_rad of [.5, .6]) {
    if (!result.missing) break
    // A bounded leftward sweep into the room, independent of fixture positions.
    const turn = await call('exec', { file: direct, args: { subtask: 'turn_to', yaw_rad } })
    // A yaw tolerance miss can still expose the full silhouettes.
    assert.ok(turn.status === 'succeeded' || (turn.stage_result?.yaw_rad != null && !turn.stage_result.judge.falls))
    result = await read()
  }
  assert.ok(!result.missing, 'Incomplete camera observation: ' + result.missing)
  const stats = result.perception_stats
  assert.ok(stats.frames === 3 && stats.cov_trace_before > stats.cov_trace_after)
  return result
}

// The isolated out-of-tube check: a hypothetical object 30 cm above the
// perceived one must interrupt the habit before any motion goal.
async function probe(spec, call, ep, habit, beliefs) {
  const phase = () => call('exec', { python: `import asyncio
from kinex import device, finish
async def main():
    g1 = device("g1")
    robot, scene = await g1.service("robot_state")(), await g1.service("scene_state")()
    finish(dict(phase=robot["phase"], stages=len(scene["stage_history"]), time_s=robot["time_s"]))
asyncio.run(main())` }, 'g1.robot_state')
  const before = await phase()
  const xyz = beliefs[spec.object[0]][spec.object[1]]
  const result = await call('exec', { file: habit.entry,
    args: { subtask: spec.stages[0], habit_id: habit.id, probe_xyz: [xyz[0], xyz[1], xyz[2] + .3] } },
  'guard probe (outside tube)')
  const after = await phase()
  assert.equal(result.status, 'surprise')
  assert.equal(result.guard.surprise.reason, 'outside_tube')
  assert.equal(result.stage_result, null)
  assert.equal(after.stages, before.stages)
  assert.equal(after.phase, 'idle')
  ep.probe = { status: result.status, reason: result.guard.surprise.reason, m2: result.guard.m2,
    tau2: result.guard.tau2, motion_goals: after.stages - before.stages, phase: after.phase }
}

// Tactile closure for a five-finger pick: record each attempt, persist a
// re-observed object belief, and fuse a confirmed grasp into the BeliefGraph.
async function touch(call, ep, result, evidence, revision) {
  const attempts = result.attempts ?? [{ attempt: 1, grasp_event: evidence?.grasp_event }]
  ep.grasp_attempts = attempts.map(({ reobserve, ...a }) => ({ ...a,
    reobserved_xyz: reobserve?.derived_beliefs?.['dex.pick']?.obj_xyz }))
  ep.grasp_event = evidence?.grasp_event ?? null
  ep.tactile_reaim_attempts = attempts.filter(a => a.event === 'TACTILE_REAIM').length
  if (result.refreshed) {
    revision = await persist(call, ep, result.refreshed, revision)
    ep.reobservation = { time_s: result.refreshed.time_s, perception_stats: result.refreshed.perception_stats }
  }
  ep.contact_confirmed = false
  if (ep.grasp_event !== 'GRASP_CONFIRMED') return revision
  const fused = await call('exec', { file: programs + 'observe_contact.py', args: { tactile: evidence.tactile } },
    'belief.observe_contact')
  assert.equal(fused.contact.contact_confirmed, true)
  assert.ok(fused.contact.cov_trace_after_tactile < fused.contact.cov_trace_after_vision)
  Object.assign(ep, { contact: fused.contact, contact_confirmed: true,
    cov_trace_after_vision: fused.contact.cov_trace_after_vision,
    cov_trace_after_tactile: fused.contact.cov_trace_after_tactile })
  return persist(call, ep, fused, revision)
}

export function transfer(spec) {
  return async function mission(ep, live, call, capabilities, dir) {
    const chain = ep.role === 'chain'
    const local = ep.task === spec.localTask
    const { episodeRevision, graphRevision, scene } = chain ? await observe(call, ep, true) : await resetMemory(call, ep.id)
    const update = await plan(spec, call, ep, graphRevision)
    if (chain) {
      await update('observe_doorway', 'done', scene.derived_beliefs['door.geometry'])
      const active = await match(call, door, capabilities)
      assert.equal(active?.status, 'active')
      await update('traverse_doorway', 'running')
      const crossing = await motionStage(call, ep, 'traverse_doorway', () => call('exec', { file: active.entry,
        args: { habit_id: active.id, subtask: 'sidewalk', finish: false } }))
      assert.ok(ep.posture.at(-1).after.allowed, 'Unexpected stance after doorway')
      assert.equal(crossing.status, 'succeeded')
      assert.ok(crossing.stage_result.end_x_m > 5.2)
      ep.door_guard = crossing.guard
      await update('traverse_doorway', 'done', crossing.stage_result)
    }

    await update(spec.perceive, 'running')
    const visual = await perceive(spec, call, dir)
    if (chain) assert.ok(visual.pelvis.position_m[0] > 5.2)
    const beliefs = visual.derived_beliefs
    if (spec === dex) ep.vision_initial_xyz = beliefs[spec.object[0]][spec.object[1]]
    ep.perception_stats = visual.perception_stats
    ep.observation_s = visual.time_s
    let revision = await persist(call, ep, visual, episodeRevision)
    await update(spec.perceive, 'done', { time_s: visual.time_s, nodes: visual.belief_graph_summary })
    let habit
    if (ep.role !== 'source') {
      habit = await match(call, ep, capabilities, spec.prior)
      assert.ok(habit, 'No eligible transfer habit')
      ep.habit_used = habit.id
      ep.habit_status_used = habit.status
      if (spec === dex && ep.role === 'held_out_promote') await probe(spec, call, ep, habit, beliefs)
    }
    let failed = false
    const [belief, field] = spec.object
    for (const subtask of spec.stages) {
      await update(subtask, 'running')
      const pick = subtask === spec.stages[0]
      const args = habit ? { subtask, local, finish: !pick, habit_id: habit.id }
        : pick ? { subtask, [field]: beliefs[belief][field] }
          : { subtask, local, target_xyz: beliefs['target.place'].target_xyz, finish: true }
      if (habit && pick && ep.perturb_lateral_m) {
        args.perturb_lateral_m = ep.perturb_lateral_m
        args.out_png = join(dir, 'reobservation.png')
      }
      const result = await motionStage(call, ep, subtask, () => call('exec', { file: habit?.entry ?? direct, args }))
      if (habit) {
        assert.equal(result.version, habit.version)
        ep.guard = result.guard
        ep.guard_m2 = result.guard.m2
      }
      const evidence = result.stage_result ?? result.guard
      const ok = ep.posture.at(-1).after.allowed && result.status === 'succeeded' && evidence.success === true &&
        (pick ? evidence.judge.lifted : evidence.judge.placed_on_target)
      if (spec === dex && pick) revision = await touch(call, ep, result, evidence, revision)
      if (spec === dex && !pick) ep.slip_arrests = evidence?.tactile?.reflex?.slip_arrests ?? null
      await update(subtask, ok ? 'done' : 'failed', evidence)
      if (!ok) {
        failed = true
        if (result.status === 'surprise' || (pick && !evidence.falls))
          await call('exec', { file: direct, args: { subtask: 'finish' } })
        break
      }
    }
    if (!failed) await update('verify_mission', 'running')
    const judge = await verdict(call, ep, live, failed)
    if (!failed) await update('verify_mission', judge.passed ? 'done' : 'failed', judge)
    if (ep.passed) {
      assert.ok(ep.lifted && ep.placed_on_target && !ep.dropped && ep[spec.airborne] >= .2)
      assert.ok(ep.target_error_m <= spec.tolerance[local ? 0 : 1])
      if (!habit) await learn(spec, call, ep, beliefs)
    }
    if (habit) await harden(call, ep, habit)
  }
}
