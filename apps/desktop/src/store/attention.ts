/**
 * What this window can alert the user for (`ctx.attention.view`). Read from the same reporter, view and
 * can-alert check as `client.activity` (`presence.ts`), so a plugin and the backend never hear two
 * different answers.
 */

import { onWindowPresenceEvaluated, type PresenceEvidence, replyOnScreen, windowCanAlert, windowPresenceReporter } from './presence'
import { mainChatInView } from './presence-view'

export interface PluginAttentionView extends PresenceEvidence {
  /** The computer is locked or suspended. */
  away: boolean
  /** Runtime id of the main chat in view; null when there is none, or when the backend could not tell it
   *  from another session on the same connection. `storedSessionId` and `profile` are null with it. */
  sessionId: null | string
  storedSessionId: null | string
  /** Backend profile that owns that chat; null when unknown. */
  profile: null | string
  /** The window is visible and focused with the main chat pane in front. */
  onScreen: boolean
  /** The main chat's reply would be on screen, or this window's own notification for it would show. */
  canAlert: boolean
}

// Before the gateway boot starts the reporter there is no evidence, which claims nobody is here.
const NO_EVIDENCE: PresenceEvidence = { active: false, basis: 'page', idleSeconds: null }
const NO_CHAT = { profile: null, sessionId: null, storedSessionId: null }

export function attentionView(): PluginAttentionView {
  const reporter = windowPresenceReporter()
  const chat = mainChatInView() ?? NO_CHAT

  return {
    ...(reporter?.evidence() ?? NO_EVIDENCE),
    ...chat,
    away: reporter?.away() ?? false,
    canAlert: windowCanAlert(chat.sessionId),
    onScreen: replyOnScreen()
  }
}

// Idle time grows by itself; only what it decides (`active`) is a change.
const viewKey = () => JSON.stringify({ ...attentionView(), idleSeconds: null })

const viewListeners = new Set<{ notify: () => void }>()
let announcedView = ''

/** Hear the view change, idle time aside. Returns the disposer. */
export function onAttentionViewChange(notify: () => void): () => void {
  if (!viewListeners.size) {
    announcedView = viewKey()
  }

  const entry = { notify }
  viewListeners.add(entry)

  return () => void viewListeners.delete(entry)
}

onWindowPresenceEvaluated(() => {
  if (!viewListeners.size) {
    return
  }

  const next = viewKey()

  if (next === announcedView) {
    return
  }

  announcedView = next

  for (const { notify } of [...viewListeners]) {
    // A plugin's own bug must not stop the presence reporter that is calling.
    try {
      notify()
    } catch (error) {
      console.error('[plugins] an attention view listener threw', error)
    }
  }
})
