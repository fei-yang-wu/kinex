import assert from 'node:assert/strict'
import { resolve } from 'node:path'
import { evaluate } from './halo/score_visual.mjs'
import { render, showcase } from './halo/showcase.mjs'
import { box, transfer } from './halo/transfer.mjs'

const root = resolve(process.env.HALO_LOCOMANIP_DIR ?? resolve(import.meta.dirname, '../logs/halo_locomanip_showcase'))
const skill = box.skill
const mission = transfer(box)

const trial = await showcase(root, { pip: 'rgbd', evaluate })
for (const seed of [0, 1]) {
  const ep = await trial('01_door_bootstrap', 'door', 'door', seed, seed ? 'held_out_promote' : 'source')
  assert.ok(ep.passed)
  assert.equal(ep.habit_status_after, seed ? 'active' : 'candidate')
}
for (const seed of [0, 1]) {
  const ep = await trial('02_local_pick_place', skill, 'pick-place-local', seed, seed ? 'held_out_promote' : 'source', mission)
  assert.ok(ep.passed, 'No successful local evidence for ' + ep.id)
  assert.equal(ep.habit_status_after, seed ? 'active' : 'candidate')
}
await trial('03_locomanip_transport', skill, 'pick-place-box', 0, 'unseen', mission)
await trial('04_chain_door_pick_place', skill, 'door-pick-place', 0, 'chain', mission)
await render(root, 'render_locomanip_hud.py')
