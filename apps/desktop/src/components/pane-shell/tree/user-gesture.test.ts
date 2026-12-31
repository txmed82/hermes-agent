// @vitest-environment jsdom
/**
 * A launch-time restore (the Bots plugin fronting the selected bot's Bot Chat)
 * may act only before the person has done anything. Focus the app moves on its
 * own (resume, reveal, tile re-dock) arrives as focusin; real input arrives as
 * a pointer press or a key. Only the latter counts.
 */

import { afterEach, describe, expect, it } from 'vitest'

import { resetUserGesturesForTests, trackActiveTreeGroup, userGesturedSinceLaunch } from './store'

describe('userGesturedSinceLaunch', () => {
  let stop: (() => void) | null = null

  afterEach(() => {
    stop?.()
    stop = null
    resetUserGesturesForTests()
  })

  it('stays false for focus the app moves on its own', () => {
    stop = trackActiveTreeGroup()
    window.dispatchEvent(new FocusEvent('focusin'))

    expect(userGesturedSinceLaunch()).toBe(false)
  })

  it('turns true on a pointer press', () => {
    stop = trackActiveTreeGroup()
    window.dispatchEvent(new Event('pointerdown'))

    expect(userGesturedSinceLaunch()).toBe(true)
  })

  it('turns true on a key', () => {
    stop = trackActiveTreeGroup()
    window.dispatchEvent(new KeyboardEvent('keydown', { key: '1', metaKey: true }))

    expect(userGesturedSinceLaunch()).toBe(true)
  })
})
