// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { createClientSessionState } from '@/lib/chat-runtime'

import { $gateway } from './gateway'
import { setHapticsMuted } from './haptics'
import {
  $nativeNotifyPrefs,
  __resetTrackedDesktopChatSessionsForTests,
  addReplyFilter,
  clearPluginNotifyHandlers,
  dismissNativeNotifications,
  dispatchNativeNotification,
  dispatchPluginNativeNotification,
  invokePluginNotifyAction,
  invokePluginNotifyActivate,
  isTrackedDesktopChatSession,
  NATIVE_NOTIFICATION_KINDS,
  noteDesktopChatSession,
  respondToApprovalAction,
  sendTestNativeNotification,
  setNativeNotifyEnabled,
  setNativeNotifyKind,
  turnDoneNotificationWouldFire
} from './native-notifications'
import { __resetNativeNotifyBaselineForTests, markNativeNotifyBaseline } from './notify-baseline'
import { $approvalRequest, APPROVAL_RESPOND_REQUEST_TIMEOUT_MS, clearAllPrompts, setApprovalRequest } from './prompts'
import { markSessionGone, resetBackgroundPollingGuard } from './runtime-gone'
import { $sessions, setActiveSessionId, setSessionOwnerHint } from './session'
import { dropSessionState, publishSessionState } from './session-states'

const desktopWindow = window as unknown as { hermesDesktop?: Window['hermesDesktop'] }
const initialHermesDesktop = desktopWindow.hermesDesktop

const notify = vi.fn().mockResolvedValue(true)

function setWindowState({ focused = true, hidden = false }: { focused?: boolean; hidden?: boolean }) {
  Object.defineProperty(document, 'hidden', { configurable: true, value: hidden })
  Object.defineProperty(document, 'hasFocus', { configurable: true, value: () => focused })
}

let counter = 0

// Unique session id per call dodges the per-(kind,session) throttle so each
// assertion starts clean.
function freshSession(): string {
  counter += 1

  return `session-${counter}`
}

beforeEach(() => {
  notify.mockClear()
  desktopWindow.hermesDesktop = { notify } as unknown as Window['hermesDesktop']
  setNativeNotifyEnabled(true)

  for (const kind of NATIVE_NOTIFICATION_KINDS) {
    setNativeNotifyKind(kind, true)
  }

  setActiveSessionId(null)
  $sessions.set([])
  resetBackgroundPollingGuard()
  setWindowState({ focused: false, hidden: true })
  __resetNativeNotifyBaselineForTests()
  __resetTrackedDesktopChatSessionsForTests()
})

afterEach(() => {
  clearPluginNotifyHandlers()
  __resetTrackedDesktopChatSessionsForTests()
  $sessions.set([])

  if (initialHermesDesktop) {
    desktopWindow.hermesDesktop = initialHermesDesktop
  } else {
    delete desktopWindow.hermesDesktop
  }

  resetBackgroundPollingGuard()
})

it('captures durable navigation identity while keeping the runtime id for approval actions', () => {
  const runtimeId = freshSession()
  publishSessionState(runtimeId, createClientSessionState('durable-chat'))

  try {
    dispatchNativeNotification({ kind: 'approval', sessionId: runtimeId, title: 'Approval' })
    expect(notify).toHaveBeenCalledWith(
      expect.objectContaining({ sessionId: runtimeId, focusSessionId: 'durable-chat' })
    )
  } finally {
    dropSessionState(runtimeId)
  }
})

describe('dispatchNativeNotification focus gating', () => {
  it('fires a completion notification when the window is visible but unfocused (alt-tab)', () => {
    const sessionId = freshSession()
    setActiveSessionId(sessionId)
    setWindowState({ focused: false, hidden: false })
    dispatchNativeNotification({ kind: 'turnDone', sessionId, title: 'done' })
    expect(notify).toHaveBeenCalledTimes(1)
  })

  it('suppresses a completion notification when the window is focused', () => {
    const sessionId = freshSession()
    setActiveSessionId(sessionId)
    setWindowState({ focused: true, hidden: false })
    dispatchNativeNotification({ kind: 'turnDone', sessionId, title: 'done' })
    expect(notify).not.toHaveBeenCalled()
  })

  it('suppresses a completion notification for a non-active background session (no gateway spam)', () => {
    setActiveSessionId('on-screen')
    dispatchNativeNotification({ kind: 'turnDone', sessionId: 'busy-bot-session', title: 'done' })
    expect(notify).not.toHaveBeenCalled()
  })

  it('fires turnDone and turnError for a tracked non-active Desktop chat while unfocused with session label in title', () => {
    const bgSession = freshSession()
    publishSessionState(bgSession, createClientSessionState('durable-bg'))
    $sessions.set([{ id: 'durable-bg', title: 'Refactor presence' } as never])

    try {
      setActiveSessionId('on-screen')
      noteDesktopChatSession(bgSession)
      setWindowState({ focused: false, hidden: false })

      expect(dispatchNativeNotification({ kind: 'turnDone', sessionId: bgSession, title: 'Hermes finished' })).toBe(true)
      expect(notify).toHaveBeenCalledWith(
        expect.objectContaining({
          focusSessionId: 'durable-bg',
          kind: 'turnDone',
          sessionId: bgSession,
          title: 'Hermes finished — Refactor presence'
        })
      )

      expect(dispatchNativeNotification({ kind: 'turnError', sessionId: bgSession, title: 'Turn failed' })).toBe(true)
      expect(notify).toHaveBeenLastCalledWith(
        expect.objectContaining({
          kind: 'turnError',
          sessionId: bgSession,
          title: 'Turn failed — Refactor presence'
        })
      )
    } finally {
      dropSessionState(bgSession)
    }
  })

  it('keeps the active session title format unchanged for turnDone', () => {
    const active = freshSession()
    publishSessionState(active, createClientSessionState('durable-active'))
    $sessions.set([{ id: 'durable-active', title: 'Current chat' } as never])

    try {
      setActiveSessionId(active)
      noteDesktopChatSession(active)
      setWindowState({ focused: false, hidden: false })

      dispatchNativeNotification({ kind: 'turnDone', sessionId: active, title: 'Hermes finished' })
      expect(notify).toHaveBeenCalledWith(expect.objectContaining({ title: 'Hermes finished' }))
    } finally {
      dropSessionState(active)
    }
  })

  it('bounds tracked Desktop chat sessions using LRU eviction and ignores blank ids', () => {
    noteDesktopChatSession(null)
    noteDesktopChatSession('   ')

    for (let i = 0; i < 105; i += 1) {
      noteDesktopChatSession(`tracked-${i}`)
    }

    expect(isTrackedDesktopChatSession('tracked-0')).toBe(false)
    expect(isTrackedDesktopChatSession('tracked-4')).toBe(false)
    expect(isTrackedDesktopChatSession('tracked-5')).toBe(true)
    expect(isTrackedDesktopChatSession('tracked-104')).toBe(true)

    // Refreshing tracked-5 protects it from the next eviction.
    noteDesktopChatSession('tracked-5')
    noteDesktopChatSession('tracked-105')
    expect(isTrackedDesktopChatSession('tracked-5')).toBe(true)
    expect(isTrackedDesktopChatSession('tracked-6')).toBe(false)
  })

  it('fires an attention notification for an off-screen session even when focused', () => {
    setWindowState({ focused: true, hidden: false })
    setActiveSessionId('on-screen')
    dispatchNativeNotification({ kind: 'approval', sessionId: 'background', title: 'approve' })
    expect(notify).toHaveBeenCalledTimes(1)
  })

  it('suppresses an attention notification for the active session when focused', () => {
    setWindowState({ focused: true, hidden: false })
    setActiveSessionId('on-screen')
    dispatchNativeNotification({ kind: 'approval', sessionId: 'on-screen', title: 'approve' })
    expect(notify).not.toHaveBeenCalled()
  })

  it('fires a global completion notification while away with no active session (pet gen)', () => {
    setActiveSessionId(null)
    dispatchNativeNotification({ global: true, kind: 'backgroundDone', title: 'Your pet hatched' })
    expect(notify).toHaveBeenCalledTimes(1)
  })
})

describe('dispatchNativeNotification preferences', () => {
  it('suppresses everything when the master switch is off', () => {
    setNativeNotifyEnabled(false)
    dispatchNativeNotification({ kind: 'approval', sessionId: freshSession(), title: 'approve' })
    const sessionId = freshSession()
    setActiveSessionId(sessionId)
    dispatchNativeNotification({ kind: 'turnDone', sessionId, title: 'done' })
    expect(notify).not.toHaveBeenCalled()
  })

  it('suppresses only the disabled kind', () => {
    const sessionId = freshSession()
    setActiveSessionId(sessionId)
    setNativeNotifyKind('turnDone', false)
    dispatchNativeNotification({ kind: 'turnDone', sessionId, title: 'done' })
    expect(notify).not.toHaveBeenCalled()

    dispatchNativeNotification({ kind: 'turnError', sessionId, title: 'boom' })
    expect(notify).toHaveBeenCalledTimes(1)
  })
})

describe('dispatchNativeNotification post-connect baseline', () => {
  it('suppresses a prompt replayed right after a socket opens', () => {
    markNativeNotifyBaseline()
    dispatchNativeNotification({ kind: 'approval', sessionId: freshSession(), title: 'approve' })
    expect(notify).not.toHaveBeenCalled()
  })

  it('fires again once the window has passed', () => {
    vi.useFakeTimers()

    try {
      markNativeNotifyBaseline()
      vi.advanceTimersByTime(5000)
      dispatchNativeNotification({ kind: 'approval', sessionId: freshSession(), title: 'approve' })
      expect(notify).toHaveBeenCalledTimes(1)
    } finally {
      vi.useRealTimers()
    }
  })
})

describe('dispatchPluginNativeNotification', () => {
  it('fires while the user is away and tags the plugin id for dedupe', () => {
    dispatchPluginNativeNotification('index-network', { body: 'New match', title: 'Opportunity' })
    expect(notify).toHaveBeenCalledWith(
      expect.objectContaining({ body: 'New match', kind: 'plugin', tag: 'index-network', title: 'Opportunity' })
    )
  })

  it('suppresses while the window is focused (the in-app toast covers foreground)', () => {
    setWindowState({ focused: true, hidden: false })
    dispatchPluginNativeNotification('focused-plugin', { title: 'Opportunity' })
    expect(notify).not.toHaveBeenCalled()
  })

  it('throttles per plugin, so two plugins cannot collapse each other', () => {
    dispatchPluginNativeNotification('plugin-a', { title: 'a' })
    dispatchPluginNativeNotification('plugin-a', { title: 'a again' })
    dispatchPluginNativeNotification('plugin-b', { title: 'b' })
    expect(notify).toHaveBeenCalledTimes(2)
  })

  it('does not register handlers for throttled or suppressed notifications', () => {
    const onActivate = vi.fn()

    // First fires and registers; the immediate repeat is throttled per plugin id.
    dispatchPluginNativeNotification('leak-plugin', { onActivate: () => undefined, title: 'first' })
    dispatchPluginNativeNotification('leak-plugin', { onActivate, title: 'throttled' })
    expect(notify).toHaveBeenCalledTimes(1)

    // The throttled call must not have registered anything: no notifyId ever
    // reached the OS, so its handlers would leak. Invoking with the only
    // minted id (from the first call) must not hit the throttled callback.
    const payload = notify.mock.calls[0]?.[0] as { notifyId?: string }
    invokePluginNotifyActivate(payload.notifyId)
    expect(onActivate).not.toHaveBeenCalled()

    // Fully suppressed (kind disabled): nothing registered either.
    setNativeNotifyKind('plugin', false)
    const suppressed = vi.fn()
    dispatchPluginNativeNotification('other-plugin', { onActivate: suppressed, title: 'muted' })
    expect(notify).toHaveBeenCalledTimes(1)
    invokePluginNotifyActivate(payload.notifyId)
    expect(suppressed).not.toHaveBeenCalled()
  })

  it('forwards icon, resolved activate path, and action buttons (deeplink-compatible)', () => {
    // Unique tag (throttle is per plugin id); activate still uses the plugin deep link.
    dispatchPluginNativeNotification('index-network-alerts', {
      actions: [
        { id: 'open', label: 'Open', activate: 'hermes://index-network/intent/1' },
        { id: 'dismiss', label: 'Dismiss', onAction: () => undefined }
      ],
      activate: 'hermes://index-network/intent/1',
      body: 'New match',
      icon: '/tmp/index-network.png',
      title: 'Opportunity'
    })

    expect(notify).toHaveBeenCalledWith(
      expect.objectContaining({
        activate: '/index-network/intent/1',
        actions: [
          { activate: '/index-network/intent/1', id: 'open', text: 'Open' },
          { activate: undefined, id: 'dismiss', text: 'Dismiss' }
        ],
        icon: '/tmp/index-network.png',
        kind: 'plugin',
        notifyId: expect.stringMatching(/^index-network-alerts:/),
        tag: 'index-network-alerts',
        title: 'Opportunity'
      })
    )
  })

  it('registers onActivate / onAction handlers keyed by notifyId', () => {
    const onActivate = vi.fn()
    const onAction = vi.fn()

    dispatchPluginNativeNotification('handlers-plugin', {
      activate: 'hermes://index-network/intent/1',
      onActivate,
      actions: [{ id: 'dismiss', label: 'Dismiss', onAction }],
      title: 'Opportunity'
    })

    const payload = notify.mock.calls[0]?.[0] as { notifyId?: string }
    expect(payload.notifyId).toBeTruthy()
    invokePluginNotifyActivate(payload.notifyId)
    expect(onActivate).toHaveBeenCalledTimes(1)
    expect(invokePluginNotifyAction(payload.notifyId, 'dismiss')).toBe(true)
    expect(onAction).toHaveBeenCalledTimes(1)
  })
})

describe('dispatchNativeNotification throttle', () => {
  it('collapses duplicate kind+session within the throttle window', () => {
    const sessionId = freshSession()
    setActiveSessionId(sessionId)
    dispatchNativeNotification({ kind: 'turnDone', sessionId, title: 'done' })
    dispatchNativeNotification({ kind: 'turnDone', sessionId, title: 'done again' })
    expect(notify).toHaveBeenCalledTimes(1)
  })
})

describe('sendTestNativeNotification', () => {
  it('fires regardless of focus or active session', () => {
    setWindowState({ focused: true, hidden: false })
    setActiveSessionId('on-screen')
    void sendTestNativeNotification('Hermes', 'works')
    expect(notify).toHaveBeenCalledTimes(1)
  })
})

describe('respondToApprovalAction', () => {
  const request = vi.fn().mockResolvedValue({ resolved: true })

  beforeEach(() => {
    clearAllPrompts()
    request.mockClear()
    $gateway.set({ request } as unknown as ReturnType<typeof $gateway.get>)
  })

  afterEach(() => {
    $gateway.set(null)
  })

  it('approves via approval.respond {choice: "once"} and clears the prompt', async () => {
    setActiveSessionId('bg')
    setApprovalRequest({ command: 'rm -rf /', description: 'dangerous', sessionId: 'bg' })

    await respondToApprovalAction('bg', 'approve')

    expect(request).toHaveBeenCalledWith(
      'approval.respond',
      { all: false, choice: 'once', session_id: 'bg' },
      // #55433: the respond RPC carries an explicit deadline covering the backend's approvals window.
      APPROVAL_RESPOND_REQUEST_TIMEOUT_MS,
      undefined
    )
    expect($approvalRequest.get()).toBeNull()
  })

  it('answers the exact notification request without clearing the rest of its stack', async () => {
    setActiveSessionId('bg')
    setApprovalRequest({ command: 'first', description: 'first', requestId: 'r1', sessionId: 'bg' })
    setApprovalRequest({ command: 'second', description: 'second', requestId: 'r2', sessionId: 'bg' })
    await respondToApprovalAction('bg', 'approve:r1')
    expect(request).toHaveBeenCalledWith(
      'approval.respond',
      {
        all: false,
        choice: 'once',
        request_id: 'r1',
        session_id: 'bg'
      },
      // #55433: the respond RPC carries an explicit deadline covering the backend's approvals window.
      APPROVAL_RESPOND_REQUEST_TIMEOUT_MS,
      undefined
    )
    expect($approvalRequest.get()?.requestId).toBe('r2')
    await respondToApprovalAction('bg', 'approve:r1')
    expect($approvalRequest.get()?.requestId).toBe('r2')
  })

  it('rejects via approval.respond {choice: "deny"}', async () => {
    await respondToApprovalAction('bg', 'reject')
    expect(request).toHaveBeenCalledWith(
      'approval.respond',
      { all: false, choice: 'deny', session_id: 'bg' },
      // #55433: the respond RPC carries an explicit deadline covering the backend's approvals window.
      APPROVAL_RESPOND_REQUEST_TIMEOUT_MS,
      undefined
    )
  })

  it('ignores unknown action ids', async () => {
    await respondToApprovalAction('bg', 'snooze')
    expect(request).not.toHaveBeenCalled()
  })

  it('no-ops without a gateway', async () => {
    $gateway.set(null)
    await respondToApprovalAction('bg', 'approve')
    expect(request).not.toHaveBeenCalled()
  })

  it('does not retry an approval action for a runtime already marked gone', async () => {
    markSessionGone('bg')

    await respondToApprovalAction('bg', 'approve')

    expect(request).not.toHaveBeenCalled()
  })
})

describe('coalesced notifications', () => {
  it('collapses a full disk behind 24 failing chats into one OS notification', () => {
    setActiveSessionId('on-screen')
    setWindowState({ focused: false, hidden: false })
    const coalesceKey = 'disk-full:local:default'

    for (let session = 0; session < 24; session += 1) {
      const sessionId = freshSession()
      noteDesktopChatSession(sessionId)
      dispatchNativeNotification({
        coalesceKey,
        coalesceTtlMs: 30_000,
        kind: 'turnError',
        sessionId,
        title: 'Turn failed'
      })
    }

    expect(notify).toHaveBeenCalledTimes(1)
    expect(notify).toHaveBeenCalledWith(
      expect.objectContaining({ coalesceKey, coalesceTtlMs: 30_000, kind: 'turnError' })
    )
  })

  it('honors a shorter custom coalesce TTL on a later dispatch for the same key', () => {
    vi.useFakeTimers()

    try {
      setActiveSessionId('on-screen')
      setWindowState({ focused: false, hidden: false })
      const coalesceKey = 'disk-full:custom-ttl'
      const sessionId = freshSession()
      noteDesktopChatSession(sessionId)
      const fire = (coalesceTtlMs: number) =>
        dispatchNativeNotification({
          coalesceKey,
          coalesceTtlMs,
          kind: 'turnError',
          sessionId,
          title: 'Turn failed'
        })

      fire(30_000)
      expect(notify).toHaveBeenCalledTimes(1)

      // 10s after the first dispatch the earlier 30s window still has 20s to run,
      // but this caller asked for a 5s coalesce window and it has elapsed.
      vi.advanceTimersByTime(10_000)
      fire(5_000)
      expect(notify).toHaveBeenCalledTimes(2)

      // The new 5s window still collapses an immediate duplicate, then expires.
      vi.advanceTimersByTime(4_000)
      fire(5_000)
      expect(notify).toHaveBeenCalledTimes(2)

      vi.advanceTimersByTime(1_000)
      fire(5_000)
      expect(notify).toHaveBeenCalledTimes(3)
    } finally {
      vi.useRealTimers()
    }
  })
})

describe('app sounds mute', () => {
  afterEach(() => setHapticsMuted(false))

  const fire = () => {
    const sessionId = freshSession()
    setActiveSessionId(sessionId)
    dispatchNativeNotification({ kind: 'turnDone', sessionId, title: 'done' })
    dispatchPluginNativeNotification(freshSession(), { title: 'Opportunity' })

    return notify.mock.calls.map(([payload]) => payload.silent)
  }

  it('sends OS notifications silently while app sounds are muted', () => {
    setHapticsMuted(true)
    expect(fire()).toEqual([true, true])
  })

  it('leaves OS notification sound alone when not muted', () => {
    expect(fire()).toEqual([undefined, undefined])
  })
})

describe('addReplyFilter (ctx.attention.filterReply)', () => {
  const offs: (() => void)[] = []

  const filter = (decide: Parameters<typeof addReplyFilter>[0]) => {
    const spy = vi.fn(decide)
    offs.push(addReplyFilter(spy))

    return spy
  }

  /** A finished reply in the chat this backgrounded window has open. */
  const finishReply = (sessionId = freshSession(), extra: { failed?: boolean; rowId?: null | number } = {}) => {
    setActiveSessionId(sessionId)

    return dispatchNativeNotification({ kind: 'turnDone', sessionId, title: 'done', ...extra })
  }

  afterEach(() => offs.splice(0).forEach(off => off()))

  it('keeps the reply quiet on the literal quiet, and names the chat, its owner and the row', () => {
    const runtimeId = freshSession()
    publishSessionState(runtimeId, createClientSessionState('stored-quiet'))
    setSessionOwnerHint('stored-quiet', { connectionId: 'conn-a', profile: 'desk-name', targetProfile: 'work' })
    const decide = filter(() => 'quiet')

    try {
      expect(finishReply(runtimeId, { rowId: 42 })).toBe(false)
      expect(notify).not.toHaveBeenCalled()
      expect(decide.mock.calls).toEqual([
        [{ profile: 'work', rowId: 42, sessionId: runtimeId, storedSessionId: 'stored-quiet' }]
      ])
    } finally {
      dropSessionState(runtimeId)
    }
  })

  it('gives null for the row, stored id and profile it does not know', () => {
    setActiveSessionId(null)
    const decide = filter(() => 'show')
    const sessionId = freshSession()

    expect(finishReply(sessionId)).toBe(true)
    expect(decide).toHaveBeenCalledWith({ profile: null, rowId: null, sessionId, storedSessionId: null })
  })

  it.each([
    ['show', () => 'show'],
    ['nothing', () => undefined],
    ['true', () => true],
    ['another word', () => 'QUIET'],
    ['a promise of quiet', () => Promise.resolve('quiet')],
    [
      'a throw',
      () => {
        throw new Error('plugin bug')
      }
    ]
  ])('shows the reply when the filter answers %s', (_name, decide) => {
    vi.spyOn(console, 'error').mockImplementation(() => undefined)
    filter(decide as never)

    expect(finishReply()).toBe(true)
    expect(notify).toHaveBeenCalledTimes(1)
    vi.mocked(console.error).mockRestore()
  })

  it('two plugins: any quiet wins, whatever the other answers and in either order', () => {
    const show = filter(() => 'show')
    const off = addReplyFilter(() => 'quiet')
    expect(finishReply()).toBe(false)
    expect(show).toHaveBeenCalled()
    off()

    expect(finishReply()).toBe(true)

    offs.splice(0).forEach(remove => remove())
    filter(() => 'quiet')
    filter(() => {
      throw new Error('plugin bug')
    })
    expect(finishReply()).toBe(false)
  })

  it('a removed filter is no longer asked', () => {
    const decide = vi.fn(() => 'quiet' as const)
    addReplyFilter(decide)()

    expect(finishReply()).toBe(true)
    expect(decide).not.toHaveBeenCalled()
  })

  it.each(NATIVE_NOTIFICATION_KINDS.filter(kind => kind !== 'turnDone'))('never asks about %s', kind => {
    const decide = filter(() => 'quiet')
    const sessionId = freshSession()
    setActiveSessionId(sessionId)

    expect(dispatchNativeNotification({ kind, sessionId, title: kind })).toBe(true)
    expect(dispatchNativeNotification({ global: true, kind, tag: `global-${sessionId}`, title: kind })).toBe(true)
    expect(decide).not.toHaveBeenCalled()
  })

  it('never asks about a turn that ended in a failure', () => {
    const decide = filter(() => 'quiet')

    expect(finishReply(freshSession(), { failed: true })).toBe(true)
    expect(decide).not.toHaveBeenCalled()
  })

  it('is asked only once every guard has passed', () => {
    const decide = filter(() => 'quiet')

    setNativeNotifyKind('turnDone', false)
    finishReply()
    setNativeNotifyKind('turnDone', true)
    setNativeNotifyEnabled(false)
    finishReply()
    setNativeNotifyEnabled(true)
    setWindowState({ focused: true, hidden: false })
    finishReply()
    setWindowState({ focused: false, hidden: true })
    setActiveSessionId('another')
    dispatchNativeNotification({ kind: 'turnDone', sessionId: freshSession(), title: 'done' })
    markNativeNotifyBaseline()
    finishReply()

    expect(decide).not.toHaveBeenCalled()
  })

  it('does not spend the throttle on a quiet reply, nor ask again about a replay of a shown one', () => {
    const sessionId = freshSession()
    const off = addReplyFilter(() => 'quiet')
    expect(finishReply(sessionId)).toBe(false)
    off()
    expect(finishReply(sessionId)).toBe(true)

    const decide = filter(() => 'quiet')
    expect(finishReply(sessionId)).toBe(false)
    expect(decide).not.toHaveBeenCalled()
  })

  it('leaves the preferences and turnDoneNotificationWouldFire alone', async () => {
    const supported = Promise.resolve(true)
    desktopWindow.hermesDesktop = { notify, notifySupported: () => supported } as unknown as Window['hermesDesktop']
    const sessionId = freshSession()
    setActiveSessionId(sessionId)
    turnDoneNotificationWouldFire(sessionId)
    await supported
    const prefs = $nativeNotifyPrefs.get()
    const written = vi.fn()
    const off = $nativeNotifyPrefs.listen(written)
    const decide = filter(() => 'quiet')

    expect(turnDoneNotificationWouldFire(sessionId)).toBe(true)
    expect(decide).not.toHaveBeenCalled()
    expect(finishReply(sessionId)).toBe(false)
    expect(turnDoneNotificationWouldFire(sessionId)).toBe(true)
    expect($nativeNotifyPrefs.get()).toBe(prefs)
    expect(written).not.toHaveBeenCalled()
    off()
  })
})

describe('dismissNativeNotifications (ctx.attention.dismiss)', () => {
  const bridge = (dismissNotifications?: unknown) =>
    (desktopWindow.hermesDesktop = { dismissNotifications, notify } as unknown as Window['hermesDesktop'])

  it('asks main for finished replies by default and resolves the count it closed', async () => {
    const dismiss = vi.fn().mockResolvedValue(2)
    bridge(dismiss)

    await expect(dismissNativeNotifications('stored-1')).resolves.toBe(2)
    await dismissNativeNotifications('stored-1', { kinds: ['approval', 'input'], throughRowId: 7 })

    expect(dismiss.mock.calls).toEqual([
      [{ kinds: ['turnDone'], storedSessionId: 'stored-1', throughRowId: undefined }],
      [{ kinds: ['approval', 'input'], storedSessionId: 'stored-1', throughRowId: 7 }]
    ])
  })

  it('resolves 0 without a bridge, on an older shell or in a browser, and when main refuses', async () => {
    delete desktopWindow.hermesDesktop
    await expect(dismissNativeNotifications('stored-1')).resolves.toBe(0)
    bridge()
    await expect(dismissNativeNotifications('stored-1')).resolves.toBe(0)
    bridge(vi.fn().mockRejectedValue(new Error("No handler registered for 'hermes:notify:dismiss'")))
    await expect(dismissNativeNotifications('stored-1')).resolves.toBe(0)
  })
})
