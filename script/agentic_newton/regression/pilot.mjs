// One local simulation seed, with a new Kinex workspace each time. No external ROS robot profiles.
import assert from 'node:assert/strict'
import { execFileSync, spawn } from 'node:child_process'
import { once } from 'node:events'
import { appendFile, copyFile, mkdir, readFile, symlink, writeFile } from 'node:fs/promises'
import { join, resolve } from 'node:path'
import { createInterface } from 'node:readline'

const here = import.meta.dirname
const repo = resolve(here, '../../..')
const sim = resolve(repo, '../kinex-sim')
const demo = process.argv[2] === '--check'
const batch = process.argv[2] === '--case'
assert.ok(demo || batch || process.argv[2] === '--live', 'Use --check, --live or --case followed by a new output path')
const id = Number(process.argv[4])
const cases = JSON.parse(await readFile(join(repo, 'experimental/tests/regression_cases.json'))).cases
const spec = batch ? cases[id - 1] : { task: 'g1_newton/pick-place-local', seed: 0 }
const backend = spec?.task.split('/')[0]
assert.ok(['g1_newton', 'vega_wuji'].includes(backend), 'Expected a G1 or Vega manifest row (1-based)')
const robot = backend === 'g1_newton' ? 'g1' : 'vega'
const name = robot + '_' + spec.task.split('/')[1].replaceAll('-', '_')
const options = { robot, task: spec.task, seed: spec.seed, name,
  sample_every: robot === 'g1' ? 2 : 25, fps: robot === 'g1' ? 25 : 6,
  rtpt_steps: 1, max_steps: batch && robot === 'g1' ? 12000 : 8000 }
const directory = resolve(process.argv[3])
await mkdir(directory)
const workspace = join(directory, '.kinex')
const project = process.env.KINEX_PYTHON_PROJECT || join(sim, '.workspaces/halo-door/.kinex/python')
process.env.KINEX_CONFIG_DIR = join(directory, 'config')
process.env.ROS_AUTOMATIC_DISCOVERY_RANGE = 'LOCALHOST'
process.env.PYTHONDONTWRITEBYTECODE = '1'
const { createKinexRuntime } = await import('@kinex/core')
const runtime = createKinexRuntime({ directory, settings: { python: { provider: 'ros-jazzy' } } })
const episode = (demo ? 'fixture-' : name.replaceAll('_', '-') + '-seed' + spec.seed + '-') + Date.now()
const file = '.kinex/programs/check_slide.py'
const events = []
async function dispatch(request) {
  const value = await runtime.tools.call('exec', { file, args: { ...request, episode } },
    { directory, sessionID: episode, ask: async ({ permission }) => assert.equal(permission, 'python_tool') })
  if (value.isError) throw new Error(value.output)
  const result = JSON.parse(value.output).result
  const row = { episode, request, result }
  events.push(row)
  await appendFile(join(directory, 'devices.jsonl'), JSON.stringify(row) + '\n')
  console.log(request.stage, result.allowed, result.feedback?.event ?? result.plan?.selected)
  return { allowed: result.allowed, plan_revision: result.plan?.revision, graph_revision: result.graph_revision }
}

async function fixture() {
  const start = [0, -.14, .89], goal = [0, 0, .875]
  const request = { stage: 'reserve', measured: start, start, goal, surface_z: .85, stamp_s: 1 }
  assert.equal((await dispatch(request)).allowed, false)
  const segment = await dispatch({ ...request, surface_z: .8, stamp_s: 2 })
  assert.ok(segment.allowed)
  const final = await dispatch({ ...segment, stage: 'observe', measured: [.01, 0, .875] })
  assert.ok(final.allowed)
  assert.equal(events.at(-1).result.habit_status, 'candidate')
}

async function live() {
  assert.ok(!process.env.VEGA_WUJI_SIM_ONLY_PRIVILEGED_EXPERT, 'Disable privileged expert')
  await writeFile(join(directory, 'request.json'), JSON.stringify({ id, spec, options }, null, 2))
  const child = spawn(join(sim, 'simulators', backend, 'native.sh'), [join(here, 'native.py'), directory],
    { cwd: sim, stdio: ['ignore', 'inherit', 'inherit', 'pipe'] })
  const exited = once(child, 'exit')
  let failure
  try {
    for await (const line of createInterface({ input: child.stdio[3] })) {
      const request = JSON.parse(line)
      let reply
      try {
        reply = await dispatch(request)
      } catch (err) {
        // A refused motion must still get its spectator recording and an explicit failed run.
        failure ??= err
        reply = { allowed: false }
      }
      child.stdio[3].write(JSON.stringify(reply) + '\n')
    }
  } finally {
    child.stdio[3].end()
  }
  const [code, signal] = await exited
  assert.equal(code, 0, 'native rollout failed, signal=' + signal)
  const meta = JSON.parse(await readFile(join(directory, name + '_meta.json')))
  assert.equal(meta.task, spec.task)
  assert.equal(meta.seed, spec.seed)
  const matched = !spec.clip || spec.clip === meta.measures.clip
  const check = !failure && events.length >= 2 && events.length % 2 === 0 && events.every(({request, result}, i) =>
    result.allowed && (i % 2 === 0 ? request.stage === 'reserve' && result.segment?.active :
      request.stage === 'observe' && result.habit_status === 'candidate' &&
      request.plan_revision === events[i - 1].result.plan.revision))
  const noFall = robot === 'g1' ? meta.measures.falls === 0 : meta.measures.fell === false
  const ok = check && matched && meta.passed && noFall
  await writeFile(join(directory, 'verdict.json'), JSON.stringify({ episode, check, matched, passed: ok,
    deviceError: failure?.message, meta }, null, 2))
  if (failure) throw failure
  assert.ok(ok, 'requires device evidence, no guard rejections and a strict simulation pass')
}

try {
  await runtime.profiles.writeManifest({ identity: { id: 'pilot', name: 'Local regression', kind: 'other' } })
  execFileSync('python3', [join(repo, 'experimental/provision.py'), workspace,
    '--loaded', '--domain-id', String(batch ? (robot === 'g1' ? 91 : 92) : 60 + process.pid % 35)])
  await symlink(resolve(project), join(workspace, 'python'), 'dir')
  await mkdir(join(workspace, 'programs'), { recursive: true })
  await copyFile(join(here, 'check_slide.py'), join(directory, file))
  const loaded = await runtime.devices.warmLoaded()
  await Promise.all(loaded.map(d => d.ready))
  assert.equal(loaded.length, 7)
  console.log(episode, loaded.map(d => d.device.name))
  await (demo ? fixture() : live())
} finally {
  await runtime.dispose()
}
