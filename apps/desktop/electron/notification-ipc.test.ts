import { EventEmitter } from 'node:events'

import type { BrowserWindow, IpcMainInvokeEvent } from 'electron'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { HermesNotification } from './notification-types'

const host = vi.hoisted(() => ({
  handle: vi.fn(),
  fromWebContents: vi.fn(),
  shown: [] as (EventEmitter & { close: ReturnType<typeof vi.fn> })[],
  supported: true
}))

vi.mock('electron', () => ({
  BrowserWindow: { fromWebContents: host.fromWebContents },
  ipcMain: { handle: host.handle },
  Notification: class extends EventEmitter {
    static isSupported() {
      return host.supported
    }

    close = vi.fn()

    show() {
      host.shown.push(this)
    }
  }
}))

import { registerNativeNotifications } from './notification-ipc'

function windowStub(focused = true) {
  return Object.assign(new EventEmitter(), {
    flashFrame: vi.fn(),
    isDestroyed: vi.fn(() => false),
    isFocused: vi.fn(() => focused),
    webContents: { isDestroyed: vi.fn(() => false), send: vi.fn() }
  })
}

beforeEach(() => {
  host.handle.mockReset()
  host.fromWebContents.mockReset()
  host.shown.length = 0
  host.supported = true
})

it('returns native clicks and approval actions to the emitting window, not the primary', async () => {
  const primary = windowStub()
  const source = windowStub()
  host.fromWebContents.mockReturnValue(source)
  const focusWindow = vi.fn()
  registerNativeNotifications({
    getMainWindow: () => primary as unknown as BrowserWindow,
    focusWindow,
    platform: 'darwin'
  })

  const notify = host.handle.mock.calls[0][1] as (
    event: IpcMainInvokeEvent,
    payload: HermesNotification
  ) => Promise<boolean>

  const payload = {
    kind: 'approval',
    sessionId: 'runtime-source',
    focusSessionId: 'stored-source',
    title: 'Approval',
    actions: [
      { id: 'approve', text: 'Approve' },
      { id: 'reject', text: 'Reject' }
    ]
  }

  expect(await notify({ sender: source.webContents } as unknown as IpcMainInvokeEvent, payload)).toBe(true)
  expect(focusWindow).not.toHaveBeenCalled()
  expect(primary.webContents.send).not.toHaveBeenCalled()
  host.shown[0].emit('click')
  expect(focusWindow).toHaveBeenCalledWith(source)
  expect(source.webContents.send).toHaveBeenCalledWith('hermes:focus-session', payload.focusSessionId)
  host.shown[0].emit('action', { actionIndex: 1 }, undefined)
  expect(source.webContents.send).toHaveBeenCalledWith('hermes:notification-action', {
    sessionId: payload.sessionId,
    actionId: 'reject'
  })
  expect(primary.webContents.send).not.toHaveBeenCalled()

  // A response must never jump to another window's gateway after its owner closes.
  source.isDestroyed.mockReturnValue(true)
  host.shown[0].emit('action', { actionIndex: 0 }, undefined)
  expect(primary.webContents.send).not.toHaveBeenCalled()
  host.shown[0].emit('click')
  expect(primary.webContents.send).toHaveBeenCalledWith('hermes:focus-session', payload.focusSessionId)
})

it('delivers plugin callbacks to their source and falls back only for navigation after it closes', async () => {
  const primary = windowStub()
  const source = windowStub()
  host.fromWebContents.mockReturnValue(source)
  const focusWindow = vi.fn()
  registerNativeNotifications({
    getMainWindow: () => primary as unknown as BrowserWindow,
    focusWindow,
    platform: 'darwin'
  })

  const notify = host.handle.mock.calls[0][1] as (
    event: IpcMainInvokeEvent,
    payload: HermesNotification
  ) => Promise<boolean>

  await notify({ sender: source.webContents } as unknown as IpcMainInvokeEvent, {
    kind: 'plugin',
    notifyId: 'source-callback',
    activate: '/plugin',
    actions: [{ id: 'open', text: 'Open', activate: '/plugin/detail' }]
  })
  host.shown[0].emit('action', { actionIndex: 0 }, undefined)
  expect(source.webContents.send).toHaveBeenCalledWith(
    'hermes:notification-activate',
    expect.objectContaining({
      actionId: 'open',
      notifyId: 'source-callback',
      activate: '/plugin/detail'
    })
  )
  expect(primary.webContents.send).not.toHaveBeenCalled()
  source.isDestroyed.mockReturnValue(true)
  host.shown[0].emit('click')
  expect(primary.webContents.send).toHaveBeenCalledWith(
    'hermes:notification-activate',
    expect.objectContaining({
      activate: '/plugin',
      notifyId: undefined
    })
  )
})

it('flashes an unfocused source window until it regains focus, and leaves a focused one alone', async () => {
  const source = windowStub(false)
  host.fromWebContents.mockReturnValue(source)
  registerNativeNotifications({ getMainWindow: () => null, focusWindow: vi.fn(), platform: 'win32' })

  const notify = host.handle.mock.calls[0][1] as (
    event: IpcMainInvokeEvent,
    payload: HermesNotification
  ) => Promise<boolean>

  const event = { sender: source.webContents } as unknown as IpcMainInvokeEvent

  await notify(event, { kind: 'turnDone', sessionId: 'a', title: 'Hermes finished' })
  await notify(event, { kind: 'turnDone', sessionId: 'b', title: 'Hermes finished' })
  expect(source.flashFrame.mock.calls).toEqual([[true]])

  source.emit('focus')
  expect(source.flashFrame.mock.calls).toEqual([[true], [false]])

  source.isFocused.mockReturnValue(true)
  await notify(event, { kind: 'turnDone', sessionId: 'c', title: 'Hermes finished' })
  expect(source.flashFrame).toHaveBeenCalledTimes(2)
})

it('shows one OS notification per coalesce key across distinct sessions, then releases it after its TTL', async () => {
  const source = windowStub()
  host.fromWebContents.mockReturnValue(source)
  registerNativeNotifications({ getMainWindow: () => null, focusWindow: vi.fn(), platform: 'darwin' })

  const notify = host.handle.mock.calls[0][1] as (
    event: IpcMainInvokeEvent,
    payload: HermesNotification
  ) => Promise<boolean>
  const event = { sender: source.webContents } as unknown as IpcMainInvokeEvent
  const now = vi.spyOn(Date, 'now').mockReturnValue(1_000)

  try {
    const diskFull = (sessionId: string) => ({
      body: 'Disk full',
      coalesceKey: 'disk-full:local:default',
      coalesceTtlMs: 30_000,
      kind: 'turnError',
      sessionId,
      title: 'Turn failed'
    })

    // 24 failing chats, one disk: the first speaks, the rest share its delivery.
    expect(await notify(event, diskFull('a'))).toBe(true)
    expect(await notify(event, diskFull('b'))).toBe(true)
    expect(host.shown).toHaveLength(1)

    now.mockReturnValue(30_999)
    await notify(event, diskFull('c'))
    expect(host.shown).toHaveLength(1)

    now.mockReturnValue(31_000)
    await notify(event, diskFull('d'))
    expect(host.shown).toHaveLength(2)
  } finally {
    now.mockRestore()
  }
})

it.each([
  ['darwin', true, true],
  ['darwin', false, false],
  ['win32', false, false]
  // Linux asks the session bus instead; notification-linux.test.ts covers it.
] as const)('on %s with Notification.isSupported() %s, main says it can notify: %s', async (platform, supported, expected) => {
  host.supported = supported
  registerNativeNotifications({ getMainWindow: () => null, focusWindow: vi.fn(), platform })

  const answer = host.handle.mock.calls.find(([channel]) => channel === 'hermes:notify:supported')?.[1] as
    | (() => boolean)
    | undefined

  expect(answer?.()).toBe(expected)
})

describe('hermes:notify:dismiss', () => {
  let sender: IpcMainInvokeEvent
  let raised = 0

  beforeEach(() => {
    const source = windowStub()
    host.fromWebContents.mockReturnValue(source)
    sender = { sender: source.webContents } as unknown as IpcMainInvokeEvent
    registerNativeNotifications({ getMainWindow: () => null, focusWindow: vi.fn(), platform: 'darwin' })
  })

  const handler = (channel: string) =>
    host.handle.mock.calls.find(([name]) => name === channel)![1] as (
      event: IpcMainInvokeEvent,
      payload: unknown
    ) => Promise<unknown>

  /** Raise one notification (its own runtime id, so main's one-second dedupe never folds two). */
  const raise = async (payload: HermesNotification) => {
    await handler('hermes:notify')(sender, { sessionId: `rt-${(raised += 1)}`, title: 't', ...payload })

    return host.shown.at(-1)!
  }

  const dismiss = async (request: unknown) => handler('hermes:notify:dismiss')(sender, request)

  it('closes only the named session', async () => {
    const mine = await raise({ focusSessionId: 'stored-1', kind: 'turnDone' })
    const other = await raise({ focusSessionId: 'stored-2', kind: 'turnDone' })
    const unnamed = await raise({ kind: 'turnDone' })

    expect(await dismiss({ kinds: ['turnDone'], storedSessionId: 'stored-1' })).toBe(1)
    expect(mine.close).toHaveBeenCalledTimes(1)
    expect(other.close).not.toHaveBeenCalled()
    expect(unnamed.close).not.toHaveBeenCalled()
    // Closed once: it is gone from the registry.
    expect(await dismiss({ kinds: ['turnDone'], storedSessionId: 'stored-1' })).toBe(0)
    expect(mine.close).toHaveBeenCalledTimes(1)
  })

  it('closes only the named kinds', async () => {
    const reply = await raise({ focusSessionId: 'stored-1', kind: 'turnDone' })
    const approval = await raise({ focusSessionId: 'stored-1', kind: 'approval' })
    const input = await raise({ focusSessionId: 'stored-1', kind: 'input' })
    const error = await raise({ focusSessionId: 'stored-1', kind: 'turnError' })

    expect(await dismiss({ kinds: ['approval', 'input'], storedSessionId: 'stored-1' })).toBe(2)
    expect([reply, approval, input, error].map(({ close }) => close.mock.calls.length)).toEqual([0, 1, 1, 0])
    expect(await dismiss({ kinds: [], storedSessionId: 'stored-1' })).toBe(0)
  })

  it('leaves up a reply whose row is newer than the one read, or unknown', async () => {
    const read = await raise({ focusSessionId: 'stored-1', kind: 'turnDone', rowId: 10 })
    const newer = await raise({ focusSessionId: 'stored-1', kind: 'turnDone', rowId: 11 })
    const unknown = await raise({ focusSessionId: 'stored-1', kind: 'turnDone' })
    const error = await raise({ focusSessionId: 'stored-1', kind: 'turnError' })

    // The row bounds finished replies only.
    expect(await dismiss({ kinds: ['turnDone', 'turnError'], storedSessionId: 'stored-1', throughRowId: 10 })).toBe(2)
    expect([read, newer, unknown, error].map(({ close }) => close.mock.calls.length)).toEqual([1, 0, 0, 1])
    // Without a bound every finished reply goes.
    expect(await dismiss({ kinds: ['turnDone'], storedSessionId: 'stored-1' })).toBe(2)
  })

  it('never closes a plugin, background, inbox or credits notification', async () => {
    for (const kind of ['plugin', 'backgroundDone', 'inbox', 'credits']) {
      const notification = await raise({ focusSessionId: 'stored-1', kind })

      expect(await dismiss({ kinds: ['turnDone', kind], storedSessionId: 'stored-1' })).toBe(0)
      expect(
        await dismiss({ kinds: ['approval', 'input', 'turnDone', 'turnError'], storedSessionId: 'stored-1' })
      ).toBe(0)
      expect(notification.close).not.toHaveBeenCalled()
    }
  })

  it('a clicked notification is no longer there to close', async () => {
    const clicked = await raise({ focusSessionId: 'stored-1', kind: 'turnDone' })
    clicked.emit('click')

    expect(await dismiss({ kinds: ['turnDone'], storedSessionId: 'stored-1' })).toBe(0)
  })

  it.each([
    ['nothing', undefined],
    ['null', null],
    ['no session', { kinds: ['turnDone'] }],
    ['an empty session', { kinds: ['turnDone'], storedSessionId: '' }],
    ['a session that is no string', { kinds: ['turnDone'], storedSessionId: { toString: () => 'stored-1' } }],
    ['no kinds', { storedSessionId: 'stored-1' }],
    ['kinds that are no list', { kinds: 'turnDone', storedSessionId: 'stored-1' }],
    ['a null row', { kinds: ['turnDone'], storedSessionId: 'stored-1', throughRowId: null }],
    ['a row that is no number', { kinds: ['turnDone'], storedSessionId: 'stored-1', throughRowId: '10' }],
    ['a NaN row', { kinds: ['turnDone'], storedSessionId: 'stored-1', throughRowId: Number.NaN }]
  ])('closes nothing for a request with %s', async (_name, request) => {
    const notification = await raise({ focusSessionId: 'stored-1', kind: 'turnDone', rowId: 5 })

    expect(await dismiss(request)).toBe(0)
    expect(notification.close).not.toHaveBeenCalled()
  })
})
