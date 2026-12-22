import type { EventEmitter } from 'node:events'

interface RetainedNotification extends EventEmitter {
  close: () => void
}

/** What a retained notification is about, so it can be closed by session later. */
export interface NotificationOrigin {
  kind: string
  storedSessionId: string
  /** Transcript row a finished reply settled on; null when the event named none. */
  rowId: null | number
  /** Settles once the notification is up or has failed. */
  delivery?: Promise<boolean>
}

// Windows emits close on banner timeout even while Action Center keeps the
// notification clickable. Linux's terminal NotificationClosed can opt into release.
const RELEASE_EVENTS = ['click', 'action', 'failed']
const NOTIFICATION_RETENTION_TTL_MS = 10 * 60 * 1000

export function createNotificationRegistry({ ttlMs = NOTIFICATION_RETENTION_TTL_MS, releaseOnClose = false } = {}) {
  const live = new Map<RetainedNotification, { origin?: NotificationOrigin; release: () => void }>()
  const releaseEvents = releaseOnClose ? [...RELEASE_EVENTS, 'close'] : RELEASE_EVENTS

  function close(notification: RetainedNotification): void {
    const entry = live.get(notification)

    if (entry) {
      notification.close()
      entry.release()
    }
  }

  function retain(notification: RetainedNotification, origin?: NotificationOrigin): void {
    const release = () => {
      clearTimeout(timer)
      live.delete(notification)

      for (const event of releaseEvents) {
        notification.removeListener(event, release)
      }
    }

    live.set(notification, { origin, release })

    for (const event of releaseEvents) {
      notification.on(event, release)
    }

    // Bound retention without leaving an OS notification whose handler is gone.
    const timer = setTimeout(() => close(notification), ttlMs)

    timer.unref()
  }

  /** Close every retained notification whose origin matches; resolves how many were closed. One still
   *  on its way to the OS is closed once it is up: only then does it have an id to close. */
  async function dismiss(matches: (origin: NotificationOrigin) => boolean): Promise<number> {
    const matched = [...live].filter(([, { origin }]) => origin && matches(origin))

    const closed = await Promise.all(
      matched.map(async ([notification, { origin }]) => {
        await origin?.delivery

        // Clicked, failed or closed in the meantime: nothing left to close.
        if (!live.has(notification)) {
          return false
        }

        close(notification)

        return true
      })
    )

    return closed.filter(Boolean).length
  }

  return { retain, dismiss, has: (notification: RetainedNotification) => live.has(notification) }
}
