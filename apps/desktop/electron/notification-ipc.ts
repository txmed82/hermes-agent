import { BrowserWindow, ipcMain, Notification } from 'electron'

import { createEventDeduper } from './event-dedupe'
import { resolveNotificationAction } from './notification-actions'
import { createLinuxNotifications } from './notification-linux'
import { createNotificationRegistry, type NotificationOrigin } from './notification-registry'
import { DISMISSIBLE_NOTIFICATION_KINDS, type HermesNotification, type NotificationDismissal } from './notification-types'

interface NotificationHost {
  getMainWindow: () => BrowserWindow | null
  focusWindow: (window: BrowserWindow) => void
  platform?: NodeJS.Platform
}

const flashingWindows = new WeakSet<BrowserWindow>()

export function requestAttention(window: BrowserWindow | null | undefined): void {
  if (!window || window.isDestroyed() || window.isFocused() || flashingWindows.has(window)) {
    return
  }

  flashingWindows.add(window)
  window.flashFrame(true)
  window.once('focus', () => {
    flashingWindows.delete(window)

    if (!window.isDestroyed()) {
      window.flashFrame(false)
    }
  })
}

const isRowId = (value: unknown): value is number => Number.isSafeInteger(value) && (value as number) > 0

/** The match a renderer's dismissal asks for, or null when any part of it is malformed: a request that
 *  cannot be read closes nothing. */
function dismissalMatch(request: unknown): ((origin: NotificationOrigin) => boolean) | null {
  const { kinds, storedSessionId, throughRowId } = (request ?? {}) as Partial<
    Record<keyof NotificationDismissal, unknown>
  >

  if (
    typeof storedSessionId !== 'string' ||
    !storedSessionId ||
    !Array.isArray(kinds) ||
    !kinds.every(kind => DISMISSIBLE_NOTIFICATION_KINDS.includes(kind))
  ) {
    return null
  }

  const inChat = (origin: NotificationOrigin) =>
    origin.storedSessionId === storedSessionId && kinds.includes(origin.kind)

  if (throughRowId === undefined) {
    return inChat
  }

  return isRowId(throughRowId)
    ? origin =>
        inChat(origin) && (origin.kind !== 'turnDone' || (origin.rowId !== null && origin.rowId <= throughRowId))
    : null
}

export function registerNativeNotifications({
  getMainWindow,
  focusWindow,
  platform = process.platform
}: NotificationHost): { dispose: () => void } {
  const dedupeIntervalMs = 1000
  const isDuplicateNotification = createEventDeduper(dedupeIntervalMs)
  const deliveries = new Map<string, Promise<boolean>>()
  const linux = platform === 'linux' ? createLinuxNotifications() : undefined
  const notifications = createNotificationRegistry({ releaseOnClose: Boolean(linux) })
  const supported = () => Boolean(linux) || Notification.isSupported()

  ipcMain.handle('hermes:notify', async (event, payload: HermesNotification) => {
    // The source renderer owns runtime bindings and plugin callbacks.
    const sourceWindow = BrowserWindow.fromWebContents(event.sender)
    const targetWindow = () => (sourceWindow && !sourceWindow.isDestroyed() ? sourceWindow : getMainWindow())

    if (!supported()) {
      return false
    }

    // Peer renderers share one OS notification for the same event.
    const key = `${payload?.kind ?? ''}:${payload?.sessionId ?? payload?.tag ?? ''}`

    if (isDuplicateNotification(key)) {
      return deliveries.get(key) ?? false
    }

    const actions = Array.isArray(payload?.actions) ? payload.actions : []
    const icon = typeof payload?.icon === 'string' && payload.icon.trim() ? payload.icon.trim() : undefined

    const options = {
      title: payload?.title || 'Hermes',
      body: payload?.body || '',
      silent: Boolean(payload?.silent),
      ...(icon ? { icon } : {}),
      actions: actions.map(action => ({ type: 'button' as const, text: String(action?.text || '') }))
    }

    const notification = linux ? linux.create(options) : new Notification(options)

    notification.on('click', () => {
      const window = targetWindow()

      if (!window || window.isDestroyed()) {
        return
      }

      focusWindow(window)

      const focusSessionId = payload?.focusSessionId || payload?.sessionId

      if (focusSessionId) {
        window.webContents.send('hermes:focus-session', focusSessionId)
      }

      if (payload?.activate || payload?.notifyId) {
        window.webContents.send('hermes:notification-activate', {
          activate: payload?.activate,
          notifyId: window === sourceWindow ? payload?.notifyId : undefined,
          tag: payload?.tag
        })
      }
    })
    notification.on('action', (actionEvent, index) => {
      const window = targetWindow()

      if (!window || window.isDestroyed()) {
        return
      }

      const action = resolveNotificationAction(actions, actionEvent, index)

      if (!action?.id) {
        return
      }

      if (payload?.sessionId && !payload?.notifyId && !payload?.activate) {
        // Runtime actions belong to the source renderer, never the fallback.
        if (window !== sourceWindow) {
          return
        }

        window.webContents.send('hermes:notification-action', { sessionId: payload.sessionId, actionId: action.id })

        return
      }

      focusWindow(window)
      window.webContents.send('hermes:notification-activate', {
        actionId: action.id,
        activate: action.activate || payload?.activate,
        notifyId: window === sourceWindow ? payload?.notifyId : undefined,
        tag: payload?.tag
      })
    })

    // Only a notification that names its stored session can be closed for it later.
    const origin: NotificationOrigin | undefined = payload?.focusSessionId
      ? {
          kind: payload.kind ?? '',
          rowId: isRowId(payload.rowId) ? payload.rowId : null,
          storedSessionId: payload.focusSessionId
        }
      : undefined

    notifications.retain(notification, origin)

    // The toast is transient; flash the taskbar/dock entry until the window is focused.
    requestAttention(targetWindow())

    // Peers share the actual outcome, including pending/failed Linux delivery.
    const delivery = Promise.resolve(notification.show()).then(result => result !== false)
    deliveries.set(key, delivery)

    if (origin) {
      origin.delivery = delivery
    }

    setTimeout(() => {
      if (deliveries.get(key) === delivery) {
        deliveries.delete(key)
      }
    }, dedupeIntervalMs).unref()

    return delivery
  })
  // Read-only, so the renderer can tell ahead of time whether `hermes:notify` could show anything.
  // Linux asks the session bus for a notification service each time it is asked.
  ipcMain.handle('hermes:notify:supported', () => (linux ? linux.available() : supported()))
  ipcMain.handle('hermes:notify:dismiss', (_event, request: unknown) => {
    const matches = dismissalMatch(request)

    return matches ? notifications.dismiss(matches) : 0
  })

  return { dispose: () => linux?.dispose() }
}
