// Kinex-owned service hosts only, on localhost in a fresh workspace. No robot or simulator.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { mkdtemp, rm, symlink } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import path from 'node:path'

test('Kinex dispatches seven computational devices and fences stale segments', { timeout: 90000 }, async t => {
  const directory = await mkdtemp(path.join(tmpdir(), 'kinex-devices-'))
  const project = process.env.KINEX_PYTHON_PROJECT
  const workspace = path.join(directory, '.kinex')
  process.env.KINEX_CONFIG_DIR = path.join(directory, 'config')
  process.env.ROS_AUTOMATIC_DISCOVERY_RANGE = 'LOCALHOST'
  process.env.PYTHONDONTWRITEBYTECODE = '1'
  const { createKinexRuntime } = await import('@kinex/core')
  const runtime = createKinexRuntime({ directory, settings: { python: { provider: 'ros-jazzy' } } })
  t.after(async () => {
    await runtime.dispose()
    await rm(directory, { recursive: true, force: true })
  })
  await runtime.profiles.writeManifest({ identity: { id: 'test', name: 'Device integration', kind: 'other' } })
  execFileSync('python3', [path.resolve(import.meta.dirname, '../provision.py'), workspace,
    '--loaded', '--domain-id', String(60 + process.pid % 30)])
  const profiles = await runtime.devices.list()
  assert.deepEqual(profiles.map(d => d.name).sort(), ['belief', 'execution', 'geometry', 'habit', 'perception', 'planner', 'task_graph'])
  if (!project) return t.skip('profiles verified, set KINEX_PYTHON_PROJECT to a prepared Jazzy workspace for ROS')
  await symlink(path.resolve(project), path.join(workspace, 'python'), 'dir')
  assert.ok((await runtime.python.status()).present, 'requires a prepared Kinex Jazzy project')
  const loaded = await runtime.devices.warmLoaded()
  await Promise.all(loaded.map(d => d.ready))
  assert.equal(loaded.length, 7)
  async function run(body, args = {}) {
    const python = `import asyncio
from kinex import args, device, finish
async def main():
${body.trim().split('\n').map(line => '    ' + line).join('\n')}
finish(asyncio.run(main()))`
    const result = await runtime.tools.call('exec', { python, args }, { directory, sessionID: 'test', ask: async () => {} })
    assert.ok(!result.isError, result.output)
    return JSON.parse(result.output).result
  }
  assert.deepEqual(await run(`
b, h = await asyncio.gather(device("belief").service("reset_episode")(**args()),
                            device("habit").service("inspect")())
return [b["revision"], h["registry_revision"]]`, { revision: 0, episode_id: 'ep' }), [1, 0])
  assert.deepEqual(await run(`
from pathlib import Path
import cv2
import numpy as np
folder = Path(args()["folder"])
folder.mkdir()
v, u = np.mgrid[:50, :50]
mask = (abs(u-25) <= 9) & (abs(v-25) <= 9)
image = np.full((50,50,3), 110, np.uint8)
image[mask] = [32,86,201]
cv2.imwrite(str(folder/"001.png"), image)
mask_path = str(folder/"001-mask-0.png")
cv2.imwrite(mask_path, mask.astype(np.uint8)*255)
np.savez(folder/"001.npz", tick=1, depth_m=np.ones_like(u),
         surface_uv=np.column_stack([u.ravel(), v.ravel()]),
         surface_xyz=np.column_stack([.01*u.ravel(), .01*v.ravel(), np.full(u.size, .8)]))
frame = dict(episode_id="ep", capture="001", tick=1)
sample = await device("perception").service("localize")(**frame, entity="target", masks=[mask_path])
track = await device("belief").service("update_track")(episode_id="ep", entity="target",
    sample=sample, capture_s=.02, expires_s=.82)
support = await device("geometry").service("support_under")(**frame, centre_m=sample["centre"], radius_m=.04)
return [track["status"], track["expired"], support["verified"]]`,
  { folder: path.join(workspace, 'onboard') }), ['observed', false, true])
  assert.equal(await run(`
from kinex.lib import belief, habit
assert belief.read_episode()["episode_id"] == "ep"
await device("habit").service("register")(**args())
return habit.match_habits(include_candidates=True)[0]["status"]`, {
    registry_revision: 0, habit: { id: 'carry', name: 'carry', domain: 'pick', applies_when: 'held',
      entry: 'programs/carry.py', source_episodes: ['ep'] },
  }), 'candidate')
  const result = await run(`
assert (await device("belief").service("inspect")())["episode_revision"] == 1
await device("task_graph").service("save")(graph={"task_id":"ep", "nodes":[
    {"id":"carry","title":"Carry","expected_evidence":"measured position"}]}, revision=0)
observe = device("geometry").service("observe")
scene = dict(episode_id="ep", frame="local",
             observed={"min_m":[-2,-2,0],"max_m":[2,2,2]},
             obstacles={"post":{"min_m":[-.05,-.1,.5],"max_m":[.05,.1,1.5]}})
await observe(**scene, revision=0, stamp_s=1.)
token = await device("planner").service("snapshot")()
start, end = [-1,0,1], [1,0,1]
plan = await device("planner").service("plan")(expected=token["context"], node_id="carry",
    revision=0, half_extents_m=[.1,.1,.1], candidates={"direct":[start,end],"around":[start,[0,1,1],end]})
segment = await device("execution").service("submit")(plan_revision=plan["revision"],
    expected=token["context"], observed_start_m=start, tolerance_m=.02)
await observe(**scene, revision=1, stamp_s=2.)
return [plan["selected"], segment["active"]["segment_m"]]`)
  assert.deepEqual(result, ['around', [[-1,0,1],[0,1,1]]])
  assert.equal(await run(`
try:
    await device("execution").service("observe")(plan_revision=1, measured_end_m=[0,1,1])
except Exception as e:
    assert "stale" in str(e), str(e)
return (await device("execution").service("inspect")())["event"]`), 'invalidated')
})

test('HALO records evidence through Kinex exec in a workspace with inert robot profiles', { timeout: 90000 }, async t => {
  const python = process.env.KINEX_PYTHON_PROJECT
  if (!python) return t.skip('requires a prepared Kinex Jazzy project')
  const directory = await mkdtemp(path.join(tmpdir(), 'kinex-halo-devices-'))
  t.after(() => rm(directory, { recursive: true, force: true }))
  process.env.KINEX_CONFIG_DIR = path.join(directory, 'config')
  process.env.ROS_AUTOMATIC_DISCOVERY_RANGE = 'LOCALHOST'
  const { createKinexRuntime } = await import('@kinex/core')
  const { haloDevices, withKinex } = await import('../../script/halo/runtime.mjs')
  const { resetMemory, savePlan } = await import('../../script/halo/showcase.mjs')
  const live = { id: 'fixture', domain_id: 60 + process.pid % 30 }
  const runtime = createKinexRuntime({ directory })
  try {
    await runtime.profiles.writeManifest({ identity: { id: 'test', name: 'HALO fixture', kind: 'other' } })
    for (const name of haloDevices) {
      await runtime.profiles.writeDevice({ name, type: 'other', description: 'Unused test fixture', loaded: true,
        runtime: { domain_id: live.domain_id, nodes: [] }, operations: {} })
    }
  } finally {
    await runtime.dispose()
  }
  await symlink(path.resolve(python), path.join(directory, '.kinex/python'), 'dir')
  await withKinex({ live, seed: 0, directory, python, abort: new AbortController() }, async ({ call }) => {
    const { graphRevision } = await resetMemory(call, live.id)
    const update = await savePlan(call, { id: live.id, task: 'fixture' }, graphRevision,
      [{ id: 'observe', title: 'Observe', expected_evidence: 'position' }])
    await update('observe', 'running')
    await update('observe', 'done', { position_m: [0, 1, 2] })
    const graph = await call('task_graph.inspect')
    assert.equal(graph.nodes[0].status, 'done')
    assert.deepEqual(graph.nodes[0].evidence.position_m, [0, 1, 2])
  })
})
