// Simulation-only check with privileged scoring in a disposable workspace. Requires kinex-sim and a Kinex Jazzy
// Python project (KINEX_PYTHON_PROJECT defaults to the Phase 4 workspace).
import assert from 'node:assert/strict'
import { execFile } from 'node:child_process'
import { copyFile, mkdir, mkdtemp, readdir, readFile, rm, symlink } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { promisify } from 'node:util'

import { haloDevices, withKinex } from './halo/runtime.mjs'

const run = promisify(execFile)
const repo = resolve(import.meta.dirname, '..')
const simulator = resolve(repo, '../kinex-sim')
const python = resolve(process.env.KINEX_PYTHON_PROJECT ?? join(simulator, '.workspaces/halo-door/.kinex/python'))
const entry = '.kinex/programs/habits/halo_door.py'
const domain = 'halo.door'
const tags = ['doorway', 'g1']
const id = 'halo-door'
const priorId = 'door-geometry'
const clearance = 'door.clearance'
const steps = ['observe_doorway', 'traverse_doorway', 'verify_exit']
const abort = new AbortController()
const scratch = await mkdtemp(join(tmpdir(), 'kinex-halo-'))
const directory = join(scratch, 'workspace')
const workspace = join(directory, '.kinex')
process.env.KINEX_CONFIG_DIR = join(scratch, 'config')
process.env.PYTHONDONTWRITEBYTECODE = '1'
process.env.KINEX_SIM_PROJECT = simulator

async function sim(...args) {
  const { stdout } = await run('kinex-sim', [...args, '--json'], { cwd: simulator })
  return JSON.parse(stdout)
}

async function episode(seed, verify) {
  abort.signal.throwIfAborted()
  const live = await sim('launch', 'halo/door', '--seed', String(seed), '--execution-mode', 'stepped', '--detach')
  try {
    assert.equal(live.task, 'halo/door')
    assert.equal(live.state, 'ready')
    assert.ok(Number.isInteger(live.domain_id))
    // setup refuses to overwrite profiles. Keep the plugin stores and programs.
    if (seed === 1) {
      await rm(join(workspace, 'workspace.yaml'))
      await rm(join(workspace, 'devices'), { recursive: true })
    }
    const exported = await sim('setup', live.task, '--seed', String(seed), '--directory', directory,
      '--domain-id', String(live.domain_id))
    assert.equal(exported.loaded, true)
    assert.equal(exported.task, live.task)
    assert.equal(exported.robot, 'halo/g1')
    assert.equal(exported.seed, seed)
    assert.equal(exported.workspace, workspace)
    assert.deepEqual((await readdir(join(workspace, 'devices'))).sort(), haloDevices)
    if (seed === 0) await symlink(python, join(workspace, 'python'), 'dir')
    return await withKinex({ live, seed, directory, python, abort }, verify)
  } finally {
    const stopped = await sim('stop', live.id)
    assert.equal(stopped.running, false)
    assert.equal(stopped.state, 'stopped')
  }
}

function plan(episodeId, heldOut) {
  const evidence = ['Fused door and pelvis poses in world coordinates', 'Pelvis beyond x = 5.2 m', 'Strict physical judge pass']
  return {
    task_id: episodeId, objective: 'Walk through the doorway without a fall or contact with the leaf or wall',
    nodes: steps.map((name, i) => ({
      id: name, title: name.replaceAll('_', ' '), depends_on: i ? [steps[i - 1]] : [],
      preconditions: i === 1 ? [clearance] : [], invariants: ['zero falls', 'door and wall contact below 1 N'],
      expected_evidence: evidence[i], ...(heldOut && i === 1 ? { habit_id: id } : {}),
    })),
  }
}

async function observe({ call, live, seed }) {
  const memory = await call('belief.inspect', {})
  const graph = await call('task_graph.inspect', {})
  assert.deepEqual(memory.beliefs, [])
  assert.deepEqual(graph.nodes, [])
  const saved = await call('task_graph.save', { revision: graph.revision, graph: plan(live.id, seed === 1) })
  assert.deepEqual(saved.ready_nodes, [steps[0]])
  const python = await readFile(join(import.meta.dirname, 'halo/observe_doorway.py'), 'utf8')
  const pose = await call('exec', { python })
  const { start_m, pelvis_xyzw, ...geometry } = pose
  for (const q of [geometry.orientation_xyzw, pelvis_xyzw]) {
    assert.equal(q.length, 4)
    assert.ok(Math.abs(Math.hypot(...q) - 1) < 1e-6)
  }
  assert.ok(start_m[0] < 4.6 && geometry.gap_m > 0)
  await call('belief.upsert', { revision: memory.episode_revision, belief: {
    key: 'door.geometry', kind: 'env', source: live.id, frame: 'world', value: geometry,
    stamp_s: Date.now() / 1000, confidence: 1,
  } })
  const next = await call('task_graph.record_evidence', { revision: saved.revision, node_id: steps[0], evidence: pose })
  assert.deepEqual(next.ready_nodes, [steps[1]])
  return { geometry, revision: next.revision }
}

const sourceMotion = `import asyncio
from kinex import device, finish

async def main():
    goal = device("g1").action("execute_skill")(skill="door")
    await goal
    finish({"status": goal.status})

asyncio.run(main())`

const exitCheck = `import asyncio
from kinex import device, finish, world

async def main():
    state = await device("g1").service("robot_state")()
    verdict = await device("world").service("judge")()
    finish({"pelvis": state["pelvis"], "time_s": (await world.now()).time_s, "judge": verdict})

asyncio.run(main())`

async function verifyExit({ call, live, seed }, revision) {
  const { pelvis, time_s, judge } = await call('exec', { python: exitCheck })
  console.log(JSON.stringify({ seed, time_s, judge }))
  assert.ok(time_s > 0 && pelvis.position_m[0] > 5.2)
  assert.equal(pelvis.position_m[0], judge.end_x_m)
  assert.equal(judge.metrics.standing_at_end, true)
  assert.equal(judge.passed, true)
  assert.equal(judge.falls, 0)
  assert.ok(Number.isFinite(judge.door_or_wall_contact_max_N) && judge.door_or_wall_contact_max_N >= 0 && judge.door_or_wall_contact_max_N < 1)
  const { episodes } = await sim('judge', live.id)
  assert.equal(episodes.length, 1)
  const [record] = episodes
  assert.ok(record.done && record.success && record.reason === 'success')
  assert.equal(record.seed, seed)
  assert.equal(record.task, 'door')
  assert.equal(record.time_s, time_s)
  for (const [key, value] of Object.entries(judge)) assert.deepEqual(record[key], value, key)
  const moved = await call('task_graph.record_evidence', { revision, node_id: steps[1], evidence: { pelvis, time_s } })
  assert.deepEqual(moved.ready_nodes, [steps[2]])
  await call('task_graph.record_evidence', { revision: moved.revision, node_id: steps[2], evidence: judge })
  const graph = await call('task_graph.inspect', {})
  assert.deepEqual(graph.nodes.map(n => n.id), steps)
  assert.deepEqual(graph.nodes[2].evidence, judge)
  assert.deepEqual(graph.nodes.map(n => n.status), ['done', 'done', 'done'])
  return graph
}

async function checkHabit(call, status) {
  const state = await call('habit.inspect', {})
  assert.equal(state.habits.length, 1)
  const [habit] = state.habits
  assert.equal(habit.id, id)
  assert.equal(habit.version, 1)
  assert.equal(habit.status, status)
  console.log(`habit=${habit.id} version=${habit.version} status=${status}`)
  return state
}

async function learn(ctx) {
  const { call, live } = ctx
  const { geometry, revision } = await observe(ctx)
  const motion = await call('exec', { python: sourceMotion })
  assert.equal(motion.status, 'succeeded')
  await verifyExit(ctx, revision)

  const applies_when = 'HALO doorway with hinge and leaf-to-jamb gap inside the source geometry guard'
  const source_episodes = [live.id]
  const memory = await call('belief.inspect', {})
  assert.deepEqual(memory.beliefs.map(b => b.value), [geometry])
  // A single success supplies a reference, not an empirical covariance. Use
  // explicit tolerances for the fixed hinge (3 cm) and variable opening (12 cm).
  const prior_data = {
    skill: 'door', mean_m: [...geometry.hinge_m.slice(0, 2), geometry.gap_m],
    covariance_m2: [[.03 ** 2, 0, 0], [0, .03 ** 2, 0], [0, 0, .12 ** 2]],
  }
  await call('belief.save_prior', { revision: memory.priors_revision, prior: {
    id: priorId, domain, tags, applies_when, prior_data, source_episodes, confidence: .5,
    notes: 'One successful traversal. Covariance encodes chosen geometry tolerances.',
  } })
  await mkdir(dirname(join(directory, entry)), { recursive: true })
  await copyFile(join(import.meta.dirname, 'halo/halo_door.py'), join(directory, entry))
  const registry = await call('habit.inspect', {})
  await call('habit.register', { registry_revision: registry.registry_revision, habit: {
    id, domain, tags, name: 'Guarded HALO doorway traversal', entry, source_episodes, applies_when,
    required_capabilities: ['g1.robot_state', 'g1.scene_state', 'g1.execute_skill', 'world.wait', 'world.judge'],
    guards: [{ prior_id: priorId, precondition: clearance }],
  } })
  await checkHabit(call, 'candidate')
  return { prior_data, source_episodes, open_deg: geometry.open_deg }
}

async function validate(ctx, source) {
  const { call, live, capabilities } = ctx
  const priorFile = join(workspace, 'belief/priors.json')
  const bytes = await readFile(priorFile)
  const memory = await call('belief.inspect', {})
  assert.deepEqual(memory.beliefs.map(b => b.source), source.source_episodes)
  await call('belief.reset_episode', { revision: memory.episode_revision, episode_id: live.id })
  assert.deepEqual(await readFile(priorFile), bytes)
  const previous = await call('task_graph.inspect', {})
  await call('task_graph.reset', { revision: previous.revision })
  const { geometry, revision } = await observe(ctx)
  assert.notEqual(geometry.open_deg, source.open_deg)
  console.log(`priors unchanged, opening ${source.open_deg} -> ${geometry.open_deg} degrees`)
  const { priors } = await call('belief.query_priors', { domain, tags })
  assert.equal(priors.length, 1)
  assert.equal(priors[0].id, priorId)
  assert.deepEqual(priors[0].source_episodes, source.source_episodes)
  assert.deepEqual(priors[0].prior_data, source.prior_data)
  const match = { domain, tags, available_capabilities: capabilities }
  assert.deepEqual((await call('habit.match', match)).habits, [])
  const { habits, registry_revision } = await call('habit.match', { ...match, include_candidates: true })
  assert.equal(habits.length, 1)
  const [candidate] = habits
  assert.equal(candidate.entry, entry)
  assert.equal(candidate.status, 'candidate')
  assert.equal(candidate.version, 1)
  assert.ok(!candidate.source_episodes.includes(live.id))
  const motion = await call('exec', { file: candidate.entry })
  assert.equal(motion.guard?.status, 'done', JSON.stringify(motion))
  assert.deepEqual(motion.guard.result, [...geometry.hinge_m.slice(0, 2), geometry.gap_m])
  assert.equal(motion.version, candidate.version)
  assert.equal(motion.status, 'succeeded')
  const graph = await verifyExit(ctx, revision)
  const { outcomes_revision } = await call('habit.inspect', {})
  const outcome = {
    habit_id: id, version: candidate.version, episode_id: live.id,
    outcome: 'success', held_out: true, stamp_s: Date.now() / 1000,
  }
  await call('habit.record_outcome', { outcomes_revision, outcome })
  const history = JSON.parse(await readFile(join(workspace, 'habit/outcomes.json'), 'utf8'))
  assert.deepEqual(history.outcomes, [outcome])
  await call('habit.promote', { id, registry_revision })
  const active = await checkHabit(call, 'active')
  assert.deepEqual((await call('habit.match', match)).habits.map(h => h.id), [id])
  await contradict(call, graph, active, match)
}

async function contradict(call, graph, active, match) {
  // Counterfactual observation, using the same guard and no third motion.
  const probe = await call('exec', { file: entry, args: { probe_clearance_m: .02 } })
  console.log(JSON.stringify({ injected_clearance_m: .02, probe }))
  assert.equal(probe.status, 'surprise')
  assert.equal(probe.surprise.reason, 'outside_tube')
  const { m2, threshold } = probe.surprise.diagnostic
  assert.ok(m2 > threshold ** 2)
  const demote_reason = 'outside_tube at 0.02 m injected doorway clearance'
  await call('habit.demote', { id, registry_revision: active.registry_revision, demote_reason })
  const demoted = await checkHabit(call, 'demoted')
  assert.equal(demoted.habits[0].demote_reason, demote_reason)
  assert.deepEqual((await call('habit.match', { ...match, include_candidates: true })).habits, [])
  await call('task_graph.invalidate', { precondition: clearance, revision: graph.revision })
  const after = await call('task_graph.inspect', {})
  assert.deepEqual(after.nodes.map(n => n.status), ['done', 'stale', 'stale'])
  assert.deepEqual(after.nodes[0], graph.nodes[0])
  assert.equal(after.nodes[1].habit_id, id)
  assert.deepEqual(after.nodes.map(n => n.id), steps)
  assert.deepEqual(after.nodes.map(n => n.invariants), graph.nodes.map(n => n.invariants))
  assert.ok(after.nodes.slice(1).every(n => !Object.hasOwn(n, 'evidence')))
  assert.deepEqual(after.ready_nodes, [])
  console.log('graph=done,stale,stale upstream evidence and invariants preserved')
}

for (const signal of ['SIGINT', 'SIGTERM']) process.once(signal, () => abort.abort())
try {
  const { stdout } = await run('git', ['status', '-sb', '--', 'packages/core'], { cwd: repo })
  console.log(stdout.trim())
  const source = await episode(0, learn)
  await episode(1, ctx => validate(ctx, source))
  console.log('PASS 2/2 live HALO traversals and 1/1 injected surprise')
} finally {
  await rm(scratch, { recursive: true, force: true })
}
