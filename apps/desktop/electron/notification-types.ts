export interface HermesNotification {
  title?: string
  body?: string
  silent?: boolean
  kind?: string
  sessionId?: string
  /** Durable click target captured before runtime bindings can be recycled. */
  focusSessionId?: string
  /** Transcript row a finished reply (`turnDone`) settled on. */
  rowId?: number
  /** Dedupe discriminator for session-less notifications (e.g. plugin id). */
  tag?: string
  /** Shared claim across windows for notifications that all say the same thing
   *  (a full disk behind N failing sessions). */
  coalesceKey?: string
  /** How long `coalesceKey` stays claimed in main; default the tick-sized window. */
  coalesceTtlMs?: number
  /** Absolute icon path for Electron `Notification`. */
  icon?: string
  /** Resolved hash-router path opened on body click (plugin / deeplink-compatible). */
  activate?: string
  /** Renderer handle for onActivate / onAction callbacks. */
  notifyId?: string
  actions?: { id: string; text: string; activate?: string }[]
}

/** The kinds that belong to one chat and may be closed for it; never a plugin's or a global one. */
export const DISMISSIBLE_NOTIFICATION_KINDS = ['approval', 'input', 'turnDone', 'turnError'] as const

export type DismissibleNotificationKind = (typeof DISMISSIBLE_NOTIFICATION_KINDS)[number]

/** `hermes:notify:dismiss`: close the notifications Hermes raised for one stored session. */
export interface NotificationDismissal {
  storedSessionId: string
  kinds: DismissibleNotificationKind[]
  /** Leave up a `turnDone` whose row is unknown or newer than this. */
  throughRowId?: number
}
