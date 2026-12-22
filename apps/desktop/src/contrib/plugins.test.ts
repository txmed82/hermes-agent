import { afterEach, expect, it, vi } from 'vitest'

import { dispatchNativeNotification } from '@/store/native-notifications'
import { setActiveSessionId } from '@/store/session'

import type { PluginContext } from './plugin'
import { discoverBundledPlugins } from './plugins'
import { setPluginEnabled } from './plugins-store'

const bundled = vi.hoisted(() => ({ contexts: [] as unknown[] }))
const inert = vi.hoisted(() => (id: string) => ({ default: { defaultEnabled: false, id, register: () => undefined } }))

vi.mock('./runtime-loader', () => ({ watchRuntimePlugins: vi.fn() }))
vi.mock('../plugins/hermes-bots/plugin.tsx', () => inert('hermes-bots'))
vi.mock('../plugins/kanban/plugin.tsx', () => inert('kanban'))
vi.mock('../plugins/radio/plugin.js', () => ({
  default: { id: 'bundled-filter', register: (ctx: unknown) => void bundled.contexts.push(ctx) }
}))

afterEach(() => {
  setActiveSessionId(null)
  vi.restoreAllMocks()
  delete (window as { hermesDesktop?: unknown }).hermesDesktop
})

it('a bundled plugin loses its reply filters on disable, and a late one from that activation never applies', async () => {
  vi.spyOn(document, 'hasFocus').mockReturnValue(false)
  window.hermesDesktop = { notify: vi.fn(async () => true) } as never
  let replies = 0

  const replyShown = () => {
    const sessionId = `bundled-reply-${(replies += 1)}`
    setActiveSessionId(sessionId)

    return dispatchNativeNotification({ kind: 'turnDone', sessionId, title: 'done' })
  }

  const context = () => bundled.contexts.at(-1) as PluginContext

  discoverBundledPlugins()
  const first = context()
  first.attention.filterReply(() => 'quiet')
  expect(replyShown()).toBe(false)

  await setPluginEnabled('bundled-filter', false)
  expect(replyShown()).toBe(true)
  first.attention.filterReply(() => 'quiet')
  expect(replyShown()).toBe(true)

  await setPluginEnabled('bundled-filter', true)
  first.attention.filterReply(() => 'quiet')
  expect(replyShown()).toBe(true)
  context().attention.filterReply(() => 'quiet')
  expect(replyShown()).toBe(false)
  await setPluginEnabled('bundled-filter', false)
})
