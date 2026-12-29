import assert from 'node:assert/strict'
import { execFile, spawn } from 'node:child_process'
import { once } from 'node:events'
import { appendFile, cp, mkdir, readFile, readdir, rm, symlink, writeFile } from 'node:fs/promises'
import { basename, join, resolve } from 'node:path'
import { createInterface } from 'node:readline'
import { promisify } from 'node:util'
import { setTimeout as delay } from 'node:timers/promises'
import { withKinex } from './runtime.mjs'

const repo = resolve(import.meta.dirname, '../..')
const simulator = resolve(repo, '../kinex-sim')
const python = resolve(process.env.KINEX_PYTHON_PROJECT ?? join(simulator, '.workspaces/halo-door/.kinex/python'))
const scripts = import.meta.dirname
const run = promisify(execFile)
process.env.KINEX_SIM_PROJECT = simulator
process.env.PYTHONDONTWRITEBYTECODE = '1'

const skills = {
  door: { prior: 'door-geometry', key: 'door.geometry', stage: 'sidewalk', node: 'traverse_doorway',
    vector: b => [...b.hinge_m.slice(0, 2), b.gap_m], sigma: [.03, .03, .12] },
  sit: { prior: 'chair-approach', key: 'chair.approach', stage: 'sit', node: 'sit_in_armchair',
    vector: b => [b.chair_m[2], b.robot_dist_m], sigma: [.04, 1] },
  push: { prior: 'box-push', key: 'box.push', stage: 'push_box', node: 'push_box',
    vector: b => [b.box_m[2], b.robot_dist_m], sigma: [.04, 1] },
}
export const programs = '.kinex/programs/habits/'
const judgePython = `import asyncio
from kinex import device, finish, world
async def main():
    verdict = await device("world").service("judge")()
    finish(dict(judge=verdict, time_s=(await world.now()).time_s))
asyncio.run(main())`

async function sim(...args) {
  const { stdout } = await run('kinex-sim', [...args, '--json'], { cwd: simulator, timeout: 150000 })
  return JSON.parse(stdout)
}

async function initialize(root, directory, workspace, marker) {
  await mkdir(root, { recursive: true })
  const files = await readdir(root)
  if (files.length) {
    assert.ok(files.includes(marker), 'Refusing to clear an unrelated directory: ' + root)
    await rm(root, { recursive: true })
    await mkdir(root)
  }
  await writeFile(join(root, marker), 'Kinex HALO showcase\n')
  await mkdir(workspace, { recursive: true })
  await symlink(python, join(workspace, 'python'), 'dir')
  await cp(join(scripts, 'habits'), join(directory, programs), { recursive: true })
}

async function snapshot(workspace) {
  async function store(file, key) {
    try {
      return JSON.parse(await readFile(join(workspace, file + '.json'), 'utf8'))
    } catch (error) {
      if (error.code !== 'ENOENT') throw error
      return { revision: 0, [key]: [] }
    }
  }
  return {
    episode: await store('belief/episode', 'beliefs'), priors: await store('belief/priors', 'priors'),
    graph: await store('task-graph/graph', 'nodes'), registry: await store('habit/registry', 'habits'),
    outcomes: await store('habit/outcomes', 'outcomes'),
  }
}

// Head-camera inset modes: rgbd annotates the box transfer, dex the five-finger one.
const markers = { rgbd: '.halo-locomanip', dex: '.halo-dex' }

function poller(live, dir, pip) {
  const prefix = join(python, '.pixi/envs/default')
  const child = spawn('bash', ['-c',
    'source "$1/setup.bash" && source "$2/ros/install/local_setup.bash" && exec "$1/bin/python" "$3" "$4" "$5"',
    'halo', prefix, python, join(scripts, 'telemetry.py'), dir, pip || 'basic'], {
    env: { ...process.env, ROS_DOMAIN_ID: String(live.domain_id) }, stdio: ['ignore', 'pipe', 'inherit'],
  })
  const clock = { time: null }
  const lines = createInterface({ input: child.stdout })
  lines.on('line', line => {
    if (!Number.isFinite(Number(line))) return
    clock.time = Number(line)
    clock.origin ??= Date.now() - clock.time * 1000
  })
  const exit = once(child, 'exit')
  return {
    clock,
    async ready() {
      for (let i = 0; i < 400 && clock.time === null && child.exitCode === null; i++) await delay(50)
      assert.notEqual(clock.time, null, 'ROS telemetry failed to start')
    },
    async stop() {
      await writeFile(join(dir, '.stop'), '')
      const [code] = await exit
      await rm(join(dir, '.stop'))
      assert.equal(code, 0, 'telemetry failed')
    },
  }
}

function recorded(call, dir, clock, workspace) {
  let lastTime = 0
  return async (tool, input, label) => {
    const action = label ?? (tool === 'exec' ? basename(input.file) : tool.split('.')[1])
    const { python, ...input_summary } = input
    async function log(result_summary, sim_t_s = clock.time, wall_ms = Date.now(), name = action) {
      lastTime = Math.max(lastTime, sim_t_s)
      const event = { wall_ms, sim_t_s: lastTime, tool: tool.split('.')[0], action: name, input_summary, result_summary, ...await snapshot(workspace) }
      await appendFile(join(dir, 'events.jsonl'), JSON.stringify(event) + '\n')
    }
    if (tool === 'exec') await log({ pending: true })
    try {
      const value = await call(tool, input)
      if (value.attempts) {
        // Each grasp attempt, its tactile verdict and any re-aim, on the sim clock.
        for (const a of value.attempts) {
          await log({ guard: a.attempt === 1 ? value.guard : undefined, pending: true }, a.start_s, a.start_wall_ms,
            `g1.execute_skill(${input.args.subtask} #${a.attempt})`)
          if (a.attempt < value.attempts.length || a.grasp_event !== 'GRASP_CONFIRMED')
            await log({ attempt: a }, a.time_s, undefined, 'tactile.' + (a.grasp_event ?? a.status))
          if (a.event === 'TACTILE_REAIM')
            await log({ reaim: a, guard: a.guard }, a.reobserve.time_s, undefined, 'tactile.TACTILE_REAIM')
        }
      } else if (value.start_s !== undefined)
        await log({ guard: value.guard, pending: true }, value.start_s, value.start_wall_ms,
          'g1.execute_skill(' + input.args.subtask + ')')
      await log(value, value.time_s)
      return value
    } catch (error) {
      await log({ error: error.message })
      throw error
    }
  }
}

export async function resetMemory(call, episode_id) {
  const memory = await call('belief.inspect', {})
  const reset = await call('belief.reset_episode', { revision: memory.episode_revision, episode_id })
  const graph = await call('task_graph.inspect', {})
  const empty = await call('task_graph.reset', { revision: graph.revision })
  return { episodeRevision: reset.revision, graphRevision: empty.revision }
}

export async function persist(call, ep, scene, revision) {
  for (const [key, value] of Object.entries(scene.derived_beliefs)) {
    const belief = { key, value, kind: 'env', frame: 'world', confidence: 1, source: ep.id, stamp_s: Date.now() / 1000 }
    revision = (await call('belief.upsert', { revision, belief })).revision
  }
  return revision
}

export async function observe(call, ep, doorOnly = false) {
  const { episodeRevision, graphRevision } = await resetMemory(call, ep.id)
  const scene = await call('exec', { python: await readFile(join(scripts, 'observe_scene.py'), 'utf8'),
    args: { door_only: doorOnly } }, 'observe_scene')
  assert.equal('halo/' + scene.skill, ep.task)
  const next = await persist(call, ep, scene, episodeRevision)
  return { scene, graphRevision, episodeRevision: next }
}

function stages(ep, scene) {
  const spec = skills[ep.skill]
  const main = { id: spec.node, subtask: spec.stage, key: spec.key,
    habit_id: ep.role === 'source' ? undefined : ep.habit_id }
  if (ep.task === 'halo/door-goto')
    return [main, { id: 'approach_human', subtask: 'go_to_human', key: 'human.target' }]
  if (ep.task === 'halo/crouch-sit') {
    const under = scene.derived_beliefs['table.clearance'].recommended_subtask
    return [{ id: 'pass_under_table', subtask: under, key: 'table.clearance' }, main]
  }
  return [main]
}

async function plan(call, ep, scene, revision, motions) {
  const sequence = [{ id: 'observe_scene' }, ...motions, { id: 'verify_mission' }]
  const invariants = ['zero falls']
  if (scene.objects.door) invariants.push('door / wall < 1 N')
  if (scene.objects.table) invariants.push('table < 1 N')
  const nodes = sequence.map(({ id, key, subtask, habit_id }, i) => ({
    id, title: id.replaceAll('_', ' '), depends_on: i ? [sequence[i - 1].id] : [],
    preconditions: key ? [key] : [], invariants, habit_id,
    expected_evidence: subtask ? 'Measured stage result for ' + subtask
      : i === 0 ? 'Fused world poses' : 'Strict world judge pass',
  }))
  return savePlan(call, ep, revision, nodes)
}

export async function savePlan(call, ep, revision, nodes) {
  const saved = await call('task_graph.save', { revision, graph: { task_id: ep.id, objective: ep.task, nodes } })
  return async (node_id, status, evidence) => {
    const change = status === 'done' ? { evidence }
      : { status, note: evidence ? JSON.stringify(evidence) : undefined }
    const result = await call(status === 'done' ? 'task_graph.record_evidence' : 'task_graph.update_node', { ...change, revision: saved.revision, node_id })
    saved.revision = result.revision
  }
}

async function learn(call, ep, scene) {
  const spec = skills[ep.skill]
  const mean = spec.vector(scene.derived_beliefs[spec.key])
  const covariance = spec.sigma.map((s, i) => spec.sigma.map((_, j) => i === j ? s ** 2 : 0))
  const prior_data = { mean, covariance, subtask: spec.stage, source_passed: ep.passed }
  const common = { domain: ep.domain, tags: ['halo', ep.skill], source_episodes: [ep.id],
    applies_when: 'Observed ' + spec.key + ' within the source geometry guard',
    notes: 'Single-scene geometry with prescribed tolerances. Source strict pass = ' + ep.passed }
  const { priors_revision } = await call('belief.inspect', {})
  await call('belief.save_prior', { revision: priors_revision,
    prior: { ...common, id: spec.prior, prior_data, confidence: ep.passed ? .5 : .2 } })
  const { registry_revision } = await call('habit.inspect', {})
  await call('habit.register', { registry_revision, habit: {
    ...common, id: ep.habit_id, name: 'HALO ' + ep.skill, entry: programs + 'halo_' + ep.skill + '.py',
    guards: [{ prior_id: spec.prior, key: spec.key }],
    required_capabilities: ['g1.scene_state', 'g1.execute_skill', 'world.now', 'world.wait'],
  } })
}

export async function match(call, ep, capabilities, prior = skills[ep.skill].prior) {
  const { priors } = await call('belief.query_priors', { domain: ep.domain })
  assert.equal(priors[0]?.id, prior)
  const validation = ['held_out_promote', 'diagnostic'].includes(ep.role)
  const { habits } = await call('habit.match', { domain: ep.domain,
    available_capabilities: capabilities, include_candidates: validation })
  const habit = habits.find(h => h.id === ep.habit_id)
  if (habit) assert.equal(habit.status, validation ? 'candidate' : 'active')
  return habit
}

export async function harden(call, ep, habit) {
  const { registry_revision, outcomes_revision } = await call('habit.inspect', {})
  const surprise = ep.guard?.status === 'surprise'
  const outcome = { habit_id: habit.id, version: habit.version, episode_id: ep.id,
    outcome: surprise ? 'surprise' : ep.passed ? 'success' : 'failed',
    held_out: true, stamp_s: Date.now() / 1000, surprise_reason: ep.guard?.surprise?.reason }
  await call('habit.record_outcome', { outcomes_revision, outcome })
  if (ep.passed && habit.status === 'candidate')
    await call('habit.promote', { registry_revision, id: habit.id })
}

export async function motionStage(call, ep, node, command) {
  const file = programs + 'posture.py'
  const height_m = node === 'sit_in_armchair' ? .48 : node === 'pass_under_table' ? .60 : .70
  const before = await call('exec', { file, args: { episode: ep.id, node, height_m } }, 'reserve posture')
  const check = { node, before }
  ;(ep.posture ??= []).push(check)
  assert.ok(before.allowed, 'No feasible stance for ' + node)
  const result = await command()
  check.after = await call('exec', { file, args: { plan_revision: before.plan.revision } }, 'observe posture')
  return result
}

async function mission(ep, live, call, capabilities) {
  const { scene, graphRevision } = await observe(call, ep)
  const motions = stages(ep, scene)
  const update = await plan(call, ep, scene, graphRevision, motions)
  await update('observe_scene', 'done', { time_s: scene.time_s, poses: scene.belief_graph_summary })
  const habit = ep.role === 'source' ? null : await match(call, ep, capabilities)
  const stage = (subtask, finish) => call('exec', { file: programs + 'stage.py', args: { subtask, finish } })
  let failed = false
  for (const motion of motions) {
    const { id, subtask, habit_id } = motion
    const finish = motion === motions.at(-1)
    if (habit_id && !habit) {
      ep.blocked = 'No eligible ' + habit_id
      await update(id, 'blocked', { reason: ep.blocked })
      await stage('finish', true)
      failed = true
      break
    }
    await update(id, 'running')
    const result = await motionStage(call, ep, id, () => habit_id
      ? call('exec', { file: habit.entry, args: { subtask, habit_id, finish } })
      : stage(subtask, finish))
    if (habit_id) {
      ep.habit_used = habit.id
      ep.habit_status_used = habit.status
      ep.guard = result.guard
      ep.guard_m2 = result.guard.m2
      assert.equal(result.version, habit.version)
    }
    const ok = ep.posture.at(-1).after.allowed && result.status === 'succeeded' && result.stage_result?.success === true
    const evidence = result.stage_result ?? result.guard
    await update(id, ok ? 'done' : 'failed', evidence)
    if (!ok) {
      failed = true
      if (result.status === 'surprise' || (!finish && !evidence?.falls)) await stage('finish', true)
      break
    }
  }
  if (!failed) await update('verify_mission', 'running')
  const judge = await verdict(call, ep, live, failed)
  if (!failed) await update('verify_mission', ep.passed ? 'done' : 'failed', judge)
  if (ep.role === 'source' && ep.passed) await learn(call, ep, scene)
  if (ep.habit_used) await harden(call, ep, habit)
}

export async function verdict(call, ep, live, failed) {
  const { judge, time_s } = await call('exec', { python: judgePython }, 'world.judge')
  const report = await sim('judge', live.id)
  const [record] = report.episodes
  assert.equal(record.seed, ep.seed)
  for (const [key, value] of Object.entries(judge)) assert.deepEqual(record[key], value, key)
  Object.assign(ep, judge, { sim_t_s: time_s, steps: record.step, judge_passed: judge.passed,
    passed: judge.passed && !failed })
  if (!ep.posture?.some(check => !check.after?.allowed)) assert.equal(ep.passed, judge.passed)
  if (ep.passed) {
    assert.equal(judge.falls, 0)
    assert.ok(judge.door_or_wall_contact_max_N < 1 && judge.table_contact_max_N < 1)
    if (ep.skill === 'sit') assert.ok(judge.hip_top_mean_N >= 100)
    if (ep.skill === 'push') assert.ok(judge.metrics.box_moved_m >= .3)
  }
  return judge
}

// pip: false, 'rgbd' or 'dex' (see markers).
export async function showcase(root, { pip = false, evaluate, resume } = {}) {
  const directory = join(root, 'workspace')
  const workspace = join(directory, '.kinex')
  const abort = new AbortController()
  const episodes = resume ?? []
  process.env.KINEX_CONFIG_DIR = join(root, 'config')
  for (const signal of ['SIGINT', 'SIGTERM']) process.once(signal, () => abort.abort())
  const marker = markers[pip] ?? '.halo-showcase'
  if (resume) {
    assert.equal(await readFile(join(root, marker), 'utf8'), 'Kinex HALO showcase\n')
    assert.deepEqual(await snapshot(workspace).then(s => s.registry), episodes.at(-1).final.registry)
  } else {
    await initialize(root, directory, workspace, marker)
  }
  if (pip && !resume) {
    for (const name of ['observe_rgbd.py', 'observe_dex_rgbd.py', 'rgbd.py', 'tactile.py', 'observe_contact.py'])
      await cp(join(scripts, name), join(directory, programs, name))
  }

  return async function trial(group, skill, task, seed, role, runMission = mission) {
    abort.signal.throwIfAborted()
    const id = group + '/' + role + '_' + seed
    const dir = join(root, id)
    const raw = join(dir, 'raw_video')
    const ep = { id, task: 'halo/' + task, seed, role, skill, domain: 'halo.' + skill, habit_id: 'halo-' + skill,
      habit_used: null, guard_m2: null, raw_mp4: join(raw, 'third_person.mp4'),
      hud_mp4: (!pip || skill !== 'door') && ['chain', 'held_out_promote', 'unseen', 'reaim'].includes(role) ? join(dir, 'hud.mp4') : null }
    console.log('Launching', id)
    await mkdir(dir, { recursive: true })
    // Replace only exported profiles. The same workspace owns all plugin revisions.
    await rm(join(workspace, 'workspace.yaml'), { force: true })
    await rm(join(workspace, 'devices'), { recursive: true, force: true })
    const live = await sim('launch', ep.task, '--seed', String(seed), '--execution-mode', 'realtime',
      '--record', raw, '--record-rate', '25', '--record-size', '960x540',
      '--record-views', 'third_person', '--detach')
    ep.run_id = live.id
    try {
      assert.equal(live.state, 'ready')
      const poll = poller(live, dir, pip)
      try {
        const exported = await sim('setup', ep.task, '--seed', String(seed), '--domain-id', String(live.domain_id),
          '--directory', directory)
        assert.ok(exported.loaded && exported.workspace === workspace)
        await poll.ready()
        ep.origin_ms = poll.clock.origin
        await withKinex({ live, seed, directory, python, abort }, ({ call, capabilities }) =>
          runMission(ep, live, recorded(call, dir, poll.clock, workspace), capabilities, dir))
      } finally {
        await poll.stop()
      }
    } catch (error) {
      ep.error = error.message
      throw error
    } finally {
      const stopped = await sim('stop', live.id)
      assert.equal(stopped.running, false)
      ep.final = await snapshot(workspace)
      ep.habit_status_after = ep.final.registry.habits.find(h => h.id === ep.habit_id)?.status ?? null
      if (ep.sim_t_s) {
        const samples = (await readFile(join(dir, 'telemetry.jsonl'), 'utf8')).trim().split('\n').map(JSON.parse)
        const end = samples.find(t => t.sim_t_s >= ep.sim_t_s) ?? samples.at(-1)
        ep.wall_s = (end.wall_ms - ep.origin_ms) / 1000
        ep.rtf = ep.sim_t_s / ep.wall_s
        if (evaluate) evaluate(ep, samples)
      }
      episodes.push(ep)
      await writeFile(join(root, 'summary.json'), JSON.stringify({ episodes, final: ep.final }, null, 2) + '\n')
    }
    console.log(id, JSON.stringify({ passed: ep.passed, sim: ep.sim_t_s, wall: ep.wall_s, falls: ep.falls,
      door_N: ep.door_or_wall_contact_max_N, table_N: ep.table_contact_max_N, hip_N: ep.hip_top_mean_N,
      habit: ep.habit_status_after, m2: ep.guard_m2 }))
    return ep
  }

}

export async function render(root, script) {
  const renderer = spawn('/usr/bin/python3', [join(scripts, script), root], { stdio: 'inherit' })
  const [code] = await once(renderer, 'exit')
  assert.equal(code, 0, 'HUD composition failed')
  console.log('Showcase:', root)
}
