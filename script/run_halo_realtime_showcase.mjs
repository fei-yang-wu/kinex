import { resolve } from 'node:path'
import { render, showcase } from './halo/showcase.mjs'

const root = resolve(process.env.HALO_SHOWCASE_DIR ?? resolve(import.meta.dirname, '../logs/halo_realtime_showcase'))
const trial = await showcase(root)
for (const [group, skill] of [['01_door', 'door'], ['02_sit', 'sit'], ['03_push', 'push']]) {
  await trial(group, skill, skill, 0, 'source')
  const held = await trial(group, skill, skill, 1, 'held_out_promote')
  if (skill === 'sit' && !held.passed) await trial(group, skill, skill, 2, 'diagnostic')
}
await trial('04_chain_door_goto', 'door', 'door-goto', 0, 'chain')
await trial('05_chain_crouch_sit', 'sit', 'crouch-sit', 0, 'chain')
await render(root, 'render_hud_video.py')
