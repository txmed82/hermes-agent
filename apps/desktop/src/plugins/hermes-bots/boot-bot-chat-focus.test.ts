/**
 * A relaunch must not leave the Bots rail on a bot while main shows another
 * chat.
 *
 * The reload re-docks every persisted tile and can land on main, which holds
 * whatever ordinary thread the route remembered. The rail still showed the
 * bot selected, so the user typed into that thread believing it was the Bot
 * Chat; going back to the bot then showed the real Bot Chat without those
 * messages ("it reverted"). The first roster answer fronts the bot's
 * already-open Bot Chat tab instead, once per window, without opening,
 * resolving or minting anything.
 */

import { atom } from 'nanostores'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { RosterRow } from './types'

const { hostMock } = vi.hoisted(() => ({
  hostMock: {
    focusOpenWorkspaceSession: vi.fn(),
    notify: vi.fn(),
    userActedSinceLaunch: vi.fn(() => false),
    request: vi.fn(),
    state: {
      connectionId: { get: () => 'local' },
      focusedSessionOwner: null,
      focusedStoredSessionId: null as unknown,
      profile: { get: () => 'default' }
    }
  }
}))

vi.mock('@hermes/plugin-sdk', async () => {
  const { atom: nanoAtom } = await import('nanostores')

  return {
    ackStoredSessionId: vi.fn(),
    atom: nanoAtom,
    haptic: vi.fn(),
    host: hostMock,
    markSessionUnreadFinished: vi.fn(),
    queryClient: { invalidateQueries: vi.fn() },
    useQuery: vi.fn(),
    useValue: vi.fn()
  }
})

vi.mock('./shared', async () => {
  const { atom: nanoAtom } = await import('nanostores')

  return {
    $pendingBotOpen: nanoAtom(null),
    bumpBotOpenGeneration: vi.fn(),
    getBotOpenGeneration: vi.fn(),
    getPluginCtx: () => null,
    ID: 'hermes-bots'
  }
})

vi.mock('./canonical-chat', () => ({
  CANONICAL_CHAT_TITLE: 'Bot Chat',
  isStaleBotChatTile: () => () => false,
  notifyBotOpenFailure: vi.fn(),
  openBotCanonicalChat: vi.fn(),
  prepareBotSource: vi.fn()
}))
vi.mock('./group-chat', async () => {
  const { atom: nanoAtom } = await import('nanostores')

  return { $groupChats: nanoAtom({}), $groupChatWorkspace: nanoAtom<null | string>(null) }
})
vi.mock('./group-chat-view', () => ({ openGroupChat: vi.fn() }))
vi.mock('./group-membership', () => ({ liveGroupChatNames: () => [] }))
vi.mock('./group-panes', () => ({ closeGroupChatMainTab: vi.fn() }))

const personal = {
  canonical_session: { id: 'bot-chat-root', resolved_id: 'bot-chat-tip' },
  name: 'default'
} as RosterRow

async function load({ focused = 'ordinary-thread', visible = true }: { focused?: null | string; visible?: boolean }) {
  vi.resetModules()
  hostMock.state.focusedStoredSessionId = atom<null | string>(focused)
  hostMock.focusOpenWorkspaceSession = vi.fn(() => 'bot-chat-tip')
  hostMock.userActedSinceLaunch = vi.fn(() => false)

  const [actions, botState] = await Promise.all([import('./roster-actions'), import('./bot-state')])

  botState.$botsPaneVisible.set(visible)
  actions.resetBootBotChatFocus()

  return { actions, botState }
}

describe('boot restore of the selected bot’s Bot Chat', () => {
  beforeEach(() => {
    vi.clearAllMocks()
  })

  it('fronts the open Bot Chat tab when main took the screen on relaunch', async () => {
    const { actions } = await load({})

    expect(actions.restoreSelectedBotChatFocus(personal)).toBe('bot-chat-tip')
    expect(hostMock.focusOpenWorkspaceSession).toHaveBeenCalledTimes(1)
    // Only the canonical chat may be fronted — never a side tab.
    expect(hostMock.focusOpenWorkspaceSession.mock.calls[0]?.[2]).toEqual(['bot-chat-root', 'bot-chat-tip'])
  })

  it('decides once per window: a later roster answer never yanks the user back', async () => {
    const { actions } = await load({})

    actions.restoreSelectedBotChatFocus(personal)
    actions.restoreSelectedBotChatFocus(personal)

    expect(hostMock.focusOpenWorkspaceSession).toHaveBeenCalledTimes(1)
  })

  it('a launch into Sessions settles as a no-op, so switching to the Bots rail later is unchanged', async () => {
    const { actions, botState } = await load({ visible: false })

    expect(actions.restoreSelectedBotChatFocus(personal)).toBeNull()

    botState.$botsPaneVisible.set(true)
    expect(actions.restoreSelectedBotChatFocus(personal)).toBeNull()
    expect(hostMock.focusOpenWorkspaceSession).not.toHaveBeenCalled()
  })

  it('leaves the screen alone when the Bot Chat is already focused, or the user already opened something', async () => {
    const onChat = await load({ focused: 'bot-chat-tip' })

    expect(onChat.actions.restoreSelectedBotChatFocus(personal)).toBeNull()

    const opening = await load({})
    opening.botState.$openBotChat.set({ key: 'local::default', openedRegistryId: 'bot-chat-root' })

    expect(opening.actions.restoreSelectedBotChatFocus(personal)).toBeNull()
    expect(hostMock.focusOpenWorkspaceSession).not.toHaveBeenCalled()
  })

  it('retries a Bot Chat tab the layout has not re-docked yet, but only just after launch', async () => {
    const { actions } = await load({})
    const t0 = Date.now()
    actions.resetBootBotChatFocus(t0)
    hostMock.focusOpenWorkspaceSession = vi.fn().mockReturnValueOnce(null).mockReturnValue('bot-chat-tip')

    expect(actions.restoreSelectedBotChatFocus(personal, t0 + 100)).toBeNull()
    expect(actions.restoreSelectedBotChatFocus(personal, t0 + 2_000)).toBe('bot-chat-tip')
    expect(hostMock.focusOpenWorkspaceSession).toHaveBeenCalledTimes(2)
  })

  it('the window opens at the first roster answer, so a slow reconnect still restores', async () => {
    const { actions } = await load({})

    // First answer ten minutes after the module loaded (a long wake/reconnect).
    expect(actions.restoreSelectedBotChatFocus(personal, Date.now() + 10 * 60_000)).toBe('bot-chat-tip')
  })

  it('past the launch window the screen belongs to the user', async () => {
    const { actions } = await load({})
    const t0 = Date.now()
    actions.resetBootBotChatFocus(t0)

    expect(actions.restoreSelectedBotChatFocus(personal, t0 + actions.BOOT_BOT_CHAT_FOCUS_WINDOW_MS + 1)).toBeNull()
    expect(actions.restoreSelectedBotChatFocus(personal, t0 + 10)).toBeNull()
    expect(hostMock.focusOpenWorkspaceSession).not.toHaveBeenCalled()
  })

  it('stands down once the user opened any chat in this window, bot or not', async () => {
    const { actions } = await load({})
    hostMock.userActedSinceLaunch = vi.fn(() => true)

    expect(actions.restoreSelectedBotChatFocus(personal)).toBeNull()
    expect(hostMock.focusOpenWorkspaceSession).not.toHaveBeenCalled()
  })

  it('a retry still fronts the tab after the launch restore itself moved focus onto the remembered thread', async () => {
    const { actions } = await load({ focused: null })
    hostMock.focusOpenWorkspaceSession = vi.fn().mockReturnValue(null)

    expect(actions.restoreSelectedBotChatFocus(personal)).toBeNull()
    // The route resume lands main on the remembered ordinary thread: programmatic.
    ;(hostMock.state.focusedStoredSessionId as ReturnType<typeof atom<null | string>>).set('ordinary-thread')
    hostMock.focusOpenWorkspaceSession = vi.fn().mockReturnValue('bot-chat-tip')

    expect(actions.restoreSelectedBotChatFocus(personal)).toBe('bot-chat-tip')
  })

  it('stands down when the user clicked a tab before the first roster answer (no open, still input)', async () => {
    const { actions } = await load({ focused: 'tile-they-picked' })
    hostMock.userActedSinceLaunch = vi.fn(() => true)

    expect(actions.restoreSelectedBotChatFocus(personal)).toBeNull()
    expect(hostMock.focusOpenWorkspaceSession).not.toHaveBeenCalled()
  })

  it('a retry stands down once the user pressed anything after the first attempt', async () => {
    const { actions } = await load({})
    hostMock.focusOpenWorkspaceSession = vi.fn().mockReturnValue(null)

    expect(actions.restoreSelectedBotChatFocus(personal)).toBeNull()
    ;(hostMock.state.focusedStoredSessionId as ReturnType<typeof atom<null | string>>).set('seldinger-bot-chat')
    hostMock.userActedSinceLaunch = vi.fn(() => true)
    hostMock.focusOpenWorkspaceSession = vi.fn().mockReturnValue('bot-chat-tip')

    expect(actions.restoreSelectedBotChatFocus(personal)).toBeNull()
    expect(hostMock.focusOpenWorkspaceSession).not.toHaveBeenCalled()
  })

  it('refuses on a shell that cannot tell whether the user acted', async () => {
    const { actions } = await load({})
    // @ts-expect-error older shell
    delete hostMock.userActedSinceLaunch

    expect(actions.restoreSelectedBotChatFocus(personal)).toBeNull()
    expect(hostMock.focusOpenWorkspaceSession).not.toHaveBeenCalled()
  })

  it('settles at once on a shell that cannot front an open tab', async () => {
    const { actions } = await load({})
    // @ts-expect-error older shell
    delete hostMock.focusOpenWorkspaceSession

    expect(actions.restoreSelectedBotChatFocus(personal)).toBeNull()
    hostMock.focusOpenWorkspaceSession = vi.fn().mockReturnValue('bot-chat-tip')
    expect(actions.restoreSelectedBotChatFocus(personal)).toBeNull()
    expect(hostMock.focusOpenWorkspaceSession).not.toHaveBeenCalled()
  })

  it('a retry stands down once the user opened a chat in between', async () => {
    const { actions } = await load({})
    hostMock.focusOpenWorkspaceSession = vi.fn().mockReturnValue(null)

    expect(actions.restoreSelectedBotChatFocus(personal)).toBeNull()
    hostMock.userActedSinceLaunch = vi.fn(() => true)
    hostMock.focusOpenWorkspaceSession = vi.fn().mockReturnValue('bot-chat-tip')

    expect(actions.restoreSelectedBotChatFocus(personal)).toBeNull()
    expect(hostMock.focusOpenWorkspaceSession).not.toHaveBeenCalled()
  })

  it('cannot verify a bot without a resolved Bot Chat, so it fronts nothing', async () => {
    const { actions } = await load({})

    expect(actions.restoreSelectedBotChatFocus({ name: 'default' } as RosterRow)).toBeNull()
    expect(hostMock.focusOpenWorkspaceSession).not.toHaveBeenCalled()
  })
})
