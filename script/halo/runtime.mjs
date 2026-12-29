// Simulation-only HALO benchmark. Stores and evidence are local to its isolated workspace.
import { execFileSync } from 'node:child_process'
import { join } from 'node:path'
import assert from 'node:assert/strict'

export const haloDevices = ['camera_chest', 'camera_head', 'g1', 'world']

// Import the packages only after isolating Kinex's global config.
export async function withKinex({ live, seed, directory, python, abort }, verify) {
  const { createKinexRuntime } = await import('@kinex/core')
  const { createKinexSetup, setupContribution, setupLibRoots, setupSkillRoots, setupToolNames } = await import('@kinex/setup')
  const devices = ['belief', 'habit', 'task_graph', 'geometry', 'planner', 'execution']
  execFileSync('python3', [join(import.meta.dirname, '../../experimental/provision.py'),
    join(directory, '.kinex'), '--domain-id', String(live.domain_id), '--loaded', '--devices', ...devices])
  const { coreContribution, composeContributions } = await import('@kinex/core/integration')
  const runtime = createKinexRuntime({
    directory,
    builtinSkillRoots: setupSkillRoots, builtinLibRoots: setupLibRoots, reservedToolNames: setupToolNames,
  })
  try {
    const env = await runtime.python.status()
    assert.ok(env.present && env.provider === 'ros-jazzy', `Set KINEX_PYTHON_PROJECT to a ready Kinex Jazzy project (checked ${python})`)
    const { tools } = composeContributions([coreContribution(runtime), setupContribution(createKinexSetup(runtime))])
    const catalog = await tools.list()
    assert.deepEqual(catalog.problems, [])
    for (const name of ['exec', 'setup_plan'])
      assert.equal(catalog.tools.filter(tool => tool.name === name).length, 1, name)
    const profiles = await runtime.devices.list()
    assert.deepEqual(profiles.map(d => d.name).sort(), [...haloDevices, ...devices].sort())
    for (const profile of profiles) {
      assert.ok(profile.loaded)
      assert.equal(profile.runtime.domain_id, live.domain_id)
      if (haloDevices.includes(profile.name)) assert.deepEqual(profile.runtime.nodes, [])
    }
    const capabilities = profiles.flatMap(d => Object.keys(d.operations).map(op => `${d.name}.${op}`))
    const loaded = await runtime.devices.warmLoaded()
    await Promise.all(loaded.map(d => d.ready))
    console.log(`seed=${seed} run=${live.id} domain=${live.domain_id} ready=${loaded.map(d => d.device.name)}`)
    async function call(name, input = {}) {
      if (name !== 'exec') {
        const [target, service] = name.split('.')
        assert.ok(devices.includes(target) && capabilities.includes(name), name)
        return call('exec', { python: `import asyncio
from kinex import args, device, finish
async def main():
    return await device("${target}").service("${service}")(**args())
finish(asyncio.run(main()))`, args: input })
      }
      const result = await tools.call(name, input, {
        directory, sessionID: live.id, abort: abort.signal,
        ask: async ({ permission }) => assert.equal(permission, 'python_tool'),
        questions: async () => assert.fail('Unexpected question'),
      })
      assert.ok(!result.isError, `${name} ${input.action ?? ''} ${result.output}`)
      const parsed = JSON.parse(result.output)
      return parsed.result
    }
    return await verify({ call, live, seed, capabilities })
  } finally {
    await runtime.dispose()
  }
}
