// One frozen, stateless inference per decision. The only externally provided state
// is the instruction, agent-authored intent and this episode's Kinex observations.
import assert from 'node:assert/strict'
import { execFile, execFileSync, spawn } from 'node:child_process'
import { promisify } from 'node:util'
import { once } from 'node:events'
import { appendFile, copyFile, mkdir, mkdtemp, readFile, rm, symlink, writeFile } from 'node:fs/promises'
import { join, resolve } from 'node:path'
import { tmpdir } from 'node:os'
import { createInterface } from 'node:readline'

const here = import.meta.dirname
const repo = resolve(here, '../../..')
const sim = resolve(repo, '../kinex-sim')
const model = 'gpt-6.3-astra'
const directory = resolve(process.argv[2])
const replay = process.argv[3] === '--reference-replay'
const semantic = process.argv[3] === '--sam3'
const task = semantic && process.argv[4] ? process.argv[4] : 'g1_newton/async-moving-target'
assert.ok(['g1_newton/async-moving-target', 'g1_newton/locomanip-clutter-pick'].includes(task))
assert.ok(replay || semantic || !process.argv[3] || process.argv[3] === '--check', 'unknown run mode')
if (replay) assert.ok(process.argv[4], 'supply archived decisions.jsonl')
const episode = 'fresh-' + Date.now()
const workspace = join(directory, '.kinex')
const project = process.env.KINEX_PYTHON_PROJECT || join(sim, '.workspaces/halo-door/.kinex/python')
process.env.KINEX_CONFIG_DIR = join(directory, 'config')
process.env.ROS_AUTOMATIC_DISCOVERY_RANGE = 'LOCALHOST'
process.env.PYTHONDONTWRITEBYTECODE = '1'
const { createKinexRuntime } = await import('@kinex/core')
const runtime = createKinexRuntime({ directory, settings: { python: { provider: 'ros-jazzy' } } })
const actions = ['inspect_item', 'pick', 'locate_pad', 'approach', 'inspect_pad', 'place', 'hold']
const schema = { type: 'object', additionalProperties: false, properties: {
  remaining_subgoals: { type: 'array', items: { type: 'string', enum: actions }, minItems: 1, maxItems: 8 },
  pad_revision: { type: 'integer' },
  evidence: { type: 'string' },
}, required: ['remaining_subgoals', 'pad_revision', 'evidence'] }
if (semantic) {
  for (const field of ['item_prompt', 'destination_prompt']) {
    schema.properties[field] = { type: 'string', minLength: 1, maxLength: 90 }
    schema.required.push(field)
  }
}
const instructions = `You direct a simulated mobile manipulator. Use only the supplied observations.
No tools. Propose the remaining subgoal chain. Only the first action is committed before review.
Give one sentence of observable evidence for the decision. Work from the episode's measurements.
inspect_item searches the head RGB-D view for the instructed item.
pick approaches, grasps, checks contacts and lifts an observed item.
locate_pad searches for the specified pad, turning or exploring as needed.
approach walks while holding the item toward a stand-off point facing an observed pad.
inspect_pad samples nearby pad geometry. A scan may turn and displace the robot.
place performs the final local reach, lower, release and retreat at the chosen pad estimate.
hold ends the trial without further action. The available actions constrain the FIRST subgoal.
Pad revisions are observations. Choose one by its integer revision for approach and place.
Use 0 if there is no pad observation. Distances are metres. Local control tracks the same pad as it moves.
If a walk is in flight, choose approach to continue tracking that pad,
or hold to stop. You may change the rest of the plan. No other task strategy is supplied.` +
  (semantic ? `
Supply a short visible noun phrase for each SAM 3 query. item_prompt describes the object to pick.
destination_prompt describes the placement surface. You may refine these after a missed detection.` : '')
async function decide(observation) {
  const cwd = await mkdtemp(join(tmpdir(), 'kinex-decision-'))
  try {
    await writeFile(join(cwd, 'choice.json'), JSON.stringify(schema))
    const command = ['exec', '-m', model, '--sandbox', 'read-only', '--ephemeral', '--ignore-user-config',
      '--skip-git-repo-check', '-c', 'project_doc_max_bytes=0', '-c', 'model_reasoning_effort="low"',
      ...['memories', 'shell_tool', 'apps', 'plugins', 'multi_agent'].flatMap(f => ['--disable', f]),
      '--json', '--output-schema', 'choice.json', '-o', 'answer.json', instructions + '\n' + JSON.stringify(observation)]
    const begin = Date.now()
    const pending = promisify(execFile)('codex', command, { cwd, timeout: 60000, maxBuffer: 1024 * 1024 })
    pending.child.stdin.end()
    const { stdout } = await pending
    const end = Date.now()
    const events = stdout.trim().split('\n').map(JSON.parse)
    for (const e of events) if (e.item) assert.ok(['agent_message', 'reasoning'].includes(e.item.type),
      'Unexpected tool use during fresh inference')
    assert.ok(events.some(e => e.type === 'turn.completed'))
    const decision = JSON.parse(await readFile(join(cwd, 'answer.json')))
    return { decision, begin, end, model }
  } finally {
    await rm(cwd, { force: true, recursive: true })
  }
}
const file = '.kinex/programs/episode.py'
// Serialize Kinex programs only. Model inference has its own transport lane.
let tail = Promise.resolve()
function service(request) {
  const next = tail.then(() => execute(request))
  tail = next.catch(() => {})
  return next
}
async function execute(request) {
  const v = await runtime.tools.call('exec', { file, args: { ...request, episode } },
    { directory, sessionID: episode, ask: async ({ permission }) => assert.equal(permission, 'python_tool') })
  if (v.isError) throw new Error(v.output)
  return JSON.parse(v.output).result
}
let last = null
async function respond(request) {
  if (request.stage !== 'decide') return service(request)
  const moving = request.observation.walk_in_flight
  const state = await service({ ...request, stage: moving ? 'preview' : 'sense' })
  assert.equal(state.episode_id, episode)
  assert.equal(state.priors_revision, 0)
  const input = { instruction: request.instruction, available: request.available, previous_intent: last,
    observations: state.beliefs.filter(b => b.key.startsWith('sample.')).map(b => b.value) }
  if (moving) input.observations.push(request.observation)
  const reply = replay ? { decision: request.recorded_decision, input } : { ...await decide(input), input }
  const [action] = reply.decision.remaining_subgoals
  const revision = reply.decision.pad_revision
  const accepted = request.available.includes(action) && (!['approach', 'place'].includes(action) ||
    request.visible_revisions.includes(revision))
  if (!accepted) return { ...reply, allowed: false }
  if (moving) {
    return { ...reply, allowed: true }
  }
  return commit(request, reply, state)
}
async function commit(request, reply, state) {
  const saved = await service({ stage: 'intent', chain: reply.decision.remaining_subgoals,
    observation_revision: state.episode_revision, pad_revision: reply.decision.pad_revision, objective: request.instruction })
  last = reply.decision
  return { ...reply, allowed: true, graph_revision: saved.revision, belief_revision: state.episode_revision }
}

async function run() {
  const args = replay ? [join(here, 'replay_base.py'), directory, resolve(process.argv[4])] :
    [join(here, 'fresh_native.py'), directory, ...(semantic ? ['--sam3', task] : [])]
  const child = spawn(join(sim, 'simulators/g1_newton/native.sh'), args,
    { cwd: sim, stdio: ['ignore', 'inherit', 'inherit', 'pipe', 'pipe'] })
  const exit = once(child, 'exit')
  let failure
  async function serve(channel, moving) {
    for await (const line of createInterface({ input: channel })) {
      const request = JSON.parse(line)
      let result
      try {
        assert.equal(Boolean(request.observation?.walk_in_flight && request.stage === 'decide'), moving)
        result = await respond(request)
      } catch (error) {
        failure ??= error
        result = { allowed: false, error: String(error.message).slice(0, 500) }
      }
      await appendFile(join(directory, 'decisions.jsonl'), JSON.stringify({ episode, request, result }) + '\n')
      console.log(request.stage, request.observation?.tick, result.decision ?? result.allowed, result.error ?? '')
      channel.write(JSON.stringify(result) + '\n')
    }
    channel.end()
  }
  await Promise.all([serve(child.stdio[3], false), serve(child.stdio[4], true)])
  assert.equal((await exit)[0], 0)
  if (failure) throw failure
}

try {
  await mkdir(directory)
  await runtime.profiles.writeManifest({ identity: { id: 'fresh', name: 'One episode', kind: 'other' } })
  const names = ['perception', 'belief', 'geometry', 'planner', 'execution', 'task_graph']
  execFileSync('python3', [join(repo, 'experimental/provision.py'), workspace,
    '--loaded', '--domain-id', '93', '--devices', ...names])
  if (semantic) {
    execFileSync('python3', [join(repo, 'experimental/sam3_device.py'), 'attach', '--workspace', workspace])
    names.push('sam3')
  }
  await symlink(resolve(project), join(workspace, 'python'), 'dir')
  await mkdir(join(workspace, 'programs'), { recursive: true })
  await copyFile(join(here, 'episode.py'), join(directory, file))
  const live = await runtime.devices.warmLoaded()
  await Promise.all(live.map(d => d.ready))
  assert.deepEqual(live.map(d => d.device.name).sort(), names.sort())
  await writeFile(join(directory, 'protocol.json'), JSON.stringify({ episode, model: replay ? null : model,
    mode: replay ? 'offline_reference' : 'fresh', devices: names,
    instructions, schema, task, seed: 0, grounding: semantic ? 'sam3_rgbd' : 'palette' }, null, 2))
  if (process.argv[3] === '--check') {
    const test = await respond({ stage: 'decide', instruction: 'Transport self-test. Hold.',
      observation: { tick: 0, last: 'start' }, available: ['hold'], visible_revisions: [] })
    assert.equal(test.allowed, true)
    assert.equal(test.decision.remaining_subgoals[0], 'hold')
    assert.equal(test.input.observations.length, 1)
    const done = await service({ stage: 'outcome', evidence: { stationary: true }, reached: true, graph_revision: test.graph_revision })
    assert.equal(done.nodes[0].status, 'done')
    const pad = { tick: 1, revision: 1, centre_m: [2, 0, .8], pixels: 240, face: 0 }
    const initial = await service({ stage: 'sense', observation: { pad_observations: [pad] } })
    const intent = await service({ stage: 'intent', chain: ['approach'], objective: 'track',
      pad_revision: 1, observation_revision: initial.episode_revision })
    const common = { graph_revision: intent.revision, pad_revision: 1 }
    const plan = { ...common, stage: 'base_plan', offset_m: .8,
      ground: { base_xy_m: [0, 0], yaw_rad: 0, occupied_xy_m: [], cell_m: .05 },
      limits: { radius_m: .4, forward_m_s: .4, lateral_m_s: .16, backward_m_s: .22,
        yaw_rad_s: .48, forward_steer_rad: .2, max_step_m: .55, max_turn_rad: .8, settle_s: .4 } }
    const old = await service(plan)
    for (const [tick, revision] of [[10, 2], [25, 3]]) {
      const detection = await service({ ...common, stage: 'track', tick,
        observation: { ...pad, tick, revision, centre_m: [2, .4, .8] } })
      assert.equal(detection.status, revision === 2 ? 'candidate' : 'confirmed')
    }
    const cancel = await service({ ...common, stage: 'base_cancel', plan_revision: old.plan.revision, reason: 'moved' })
    assert.equal(cancel.event, 'cancelled')
    const update = await service({ ...common, stage: 'publish_track', tick: 25, new_revision: 3 })
    const next = await service({ ...plan, pad_revision: 3 })
    assert.equal(next.plan.context.intent_revision, old.plan.context.intent_revision)
    assert.equal(next.plan.context.belief_revision, update.belief_revision)
    assert.ok(next.plan.context.belief_revision > old.plan.context.belief_revision)
    assert.notDeepEqual(next.command, old.command)
    await service({ ...common, stage: 'base_cancel', plan_revision: next.plan.revision, reason: 'done' })
    console.log('Isolated transport, perception and replanning check passed')
  } else {
    await run()
  }
} finally {
  await runtime.dispose()
}
