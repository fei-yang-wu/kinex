// Inspire RH56 five-finger transfers from onboard RGB-D, at 50 Hz realtime.
import assert from 'node:assert/strict'
import { resolve } from 'node:path'
import { evaluateDex } from './halo/score_visual.mjs'
import { render, showcase } from './halo/showcase.mjs'
import { dex, transfer } from './halo/transfer.mjs'

const root = resolve(process.env.HALO_DEX_DIR ?? resolve(import.meta.dirname, '../logs/halo_dex_showcase'))
const mission = transfer(dex)

const trial = await showcase(root, { pip: 'dex', evaluate: evaluateDex })
for (const seed of [0, 1]) {
  const ep = await trial('01_door_bootstrap', 'door', 'door', seed, seed ? 'held_out_promote' : 'source')
  assert.ok(ep.passed)
  assert.equal(ep.habit_status_after, seed ? 'active' : 'candidate')
}
// Seed 0 holds an upright can; held-out seed 1 a block with another height and mass.
for (const seed of [0, 1]) {
  const ep = await trial('02_dex_local_pick_place', dex.skill, 'dex-pick-place', seed,
    seed ? 'held_out_promote' : 'source', mission)
  assert.ok(ep.passed, 'No successful five-finger evidence for ' + ep.id)
  assert.equal(ep.habit_status_after, seed ? 'active' : 'candidate')
  if (seed) assert.equal(ep.probe?.reason, 'outside_tube')
}
const walk = await trial('03_dex_locomanip', dex.skill, 'dex-locomanip', 0, 'unseen', mission)
const chain = await trial('04_chain_door_dex_pick_place', dex.skill, 'door-dex-pick-place', 0, 'chain', mission)
// The promoted habit with its first grasp aimed 5.5 cm to the robot's right:
// tactile miss, retract, re-observe, re-aim, confirmed grasp, contact fusion.
const reaim = await trial('05_dex_tactile_reaim', dex.skill, 'dex-pick-place', 1, 'reaim',
  (ep, ...rest) => mission(Object.assign(ep, { perturb_lateral_m: .055 }), ...rest))
await render(root, 'render_dex_hud.py')
assert.ok(walk.passed && chain.passed, 'Unseen five-finger transfer failed')
assert.ok(reaim.passed, 'Tactile re-aim transfer failed')
const [miss, hit] = reaim.grasp_attempts
assert.equal(miss.grasp_event, 'GRASP_INSUFFICIENT_CONTACTS')
assert.equal(miss.event, 'TACTILE_REAIM')
assert.equal(miss.surprise.reason, 'outside_tube')
assert.equal(hit.grasp_event, 'GRASP_CONFIRMED')
assert.ok(reaim.tactile_reaim_attempts === 1 && reaim.contact_confirmed)
for (const ep of [walk, chain, reaim]) assert.ok(ep.cov_trace_after_tactile < ep.cov_trace_after_vision)
