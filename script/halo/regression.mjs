// Historical HALO trajectories and privileged scene profiles are simulation-only diagnostics.
// Preserve the original order, candidate registries and perturbation inside each independent suite.
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { copyFile, mkdir, readFile, rename, writeFile } from 'node:fs/promises'
import { join, resolve } from 'node:path'
import { evaluate, evaluateDex } from './score_visual.mjs'
import { showcase } from './showcase.mjs'
import { box, dex, transfer } from './transfer.mjs'

const root = resolve(process.argv[2])
await readFile(join(root, 'comparison.json'))
const { cases } = JSON.parse(await readFile(resolve(import.meta.dirname, '../../experimental/tests/regression_cases.json')))
const suites = {
  halo_dex_showcase: { pip: 'dex', evaluate: evaluateDex, spec: dex },
  halo_locomanip_showcase: { pip: 'rgbd', evaluate, spec: box },
  halo_realtime_showcase: {},
}
const suite = process.argv[3]
assert.ok(Object.hasOwn(suites, suite))
const { spec, ...options } = suites[suite]
const folder = join(root, suite)
// An interrupted pre-motion read has no skill result. Keep its full evidence, and
// only resume from previously verified rows with unchanged source/prior history.
const completed = new Set()
if (process.argv[4] === '--resume-read-timeout') {
  const summary = join(folder, 'summary.json')
  const { episodes } = JSON.parse(await readFile(summary))
  const failed = episodes.pop()
  assert.ok(failed.error?.includes('TimeoutError') && failed.error.includes('robot_state'))
  assert.ok(!failed.posture && failed.judge_passed === undefined && !failed.habit_used)
  const previous = episodes.at(-1).final
  for (const k of ['registry', 'priors', 'outcomes']) assert.deepEqual(failed.final[k], previous[k])
  const expected = cases.filter(c => c.suite === suite)
  for (const [i, ep] of episodes.entries()) {
    assert.equal(ep.id, expected[i].case)
    const saved = JSON.parse(await readFile(join(folder, ep.id, 'verified.json')))
    assert.equal(saved.run, ep.run_id)
    completed.add(ep.id)
  }
  assert.equal(failed.id, expected[episodes.length].case)
  assert.match(failed.run_id, /^[a-f0-9]+$/)
  const backup = join(folder, 'interrupted', failed.run_id)
  await mkdir(join(folder, 'interrupted'), { recursive: true })
  await mkdir(backup)
  await copyFile(summary, join(backup, 'summary.json'))
  await rename(join(folder, failed.id), join(backup, 'trial'))
  await writeFile(join(backup, 'interruption.json'), JSON.stringify({
    case: failed.id, run: failed.run_id, reason: 'robot_state timeout before motion',
    video: 'trial/raw_video/third_person.mp4',
  }, null, 2))
  options.resume = episodes
} else {
  await mkdir(folder) // Refuse to replace a previous workspace.
}
process.env.ROS_AUTOMATIC_DISCOVERY_RANGE = 'LOCALHOST'
const trial = await showcase(folder, options)
for (const [index, row] of cases.entries()) {
  if (row.suite !== suite || completed.has(row.case)) continue
  const group = row.case.split('/')[0]
  const task = row.task.slice('halo/'.length)
  const visual = spec && task !== 'door'
  const skill = visual ? spec.skill : task === 'door-goto' ? 'door' : task === 'crouch-sit' ? 'sit' : task
  const mission = visual ? transfer(spec) : undefined
  const run = row.role !== 'reaim' ? mission :
    (ep, ...rest) => mission(Object.assign(ep, { perturb_lateral_m: .055 }), ...rest)
  const ep = await trial(group, skill, task, row.seed, row.role, run)
  assert.equal(ep.id, row.case)
  assert.equal(ep.task, row.task)
  const output = execFileSync('ffprobe', ['-v', 'error', '-select_streams', 'v:0', '-count_frames',
    '-show_entries', 'stream=width,height,duration,nb_read_frames', '-of', 'json', ep.raw_mp4])
  const [video] = JSON.parse(output).streams
  assert.ok(+video.nb_read_frames > 1 && +video.duration > 0)
  const evidence = ep.posture?.length > 0 && ep.posture.every(({ before, after, node }) =>
    before.allowed && before.plan.context.episode_id === ep.id && before.plan.node_id === node &&
    before.segment.active.context.scene_revision === before.scene.revision &&
    before.plan.revision === after?.feedback.last_revision && after.allowed && after.feedback.event === 'reached')
  const habit = row.role === 'source' ? ep.habit_status_after === 'candidate'
    : ep.habit_status_after === 'active' && ep.habit_used === ep.habit_id
  const recovery = row.role !== 'reaim' || (ep.grasp_attempts?.[0]?.grasp_event === 'GRASP_INSUFFICIENT_CONTACTS' &&
    ep.grasp_attempts[0].event === 'TACTILE_REAIM' && ep.grasp_attempts[0].surprise?.reason === 'outside_tube' &&
    ep.grasp_attempts[1]?.grasp_event === 'GRASP_CONFIRMED' && ep.tactile_reaim_attempts === 1 && ep.contact_confirmed)
  const passed = !!(ep.passed && ep.judge_passed && ep.falls === 0 && evidence && habit && recovery)
  const result = { id: index + 1, run: ep.run_id, video, evidence, habit, recovery, passed }
  await writeFile(join(folder, ep.id, 'verified.json'), JSON.stringify(result, null, 2))
  console.log(index + 1, 'verified', JSON.stringify(result))
}
