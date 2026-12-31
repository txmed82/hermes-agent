import { cleanup, fireEvent, render, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { stubResizeObserver } from '@/test/jsdom'

vi.mock('@/lib/haptics', () => ({ triggerHaptic: vi.fn() }))
vi.mock('@/store/notifications', () => ({ notify: vi.fn(), notifyError: vi.fn() }))

import { PromptOverlays } from '@/components/prompt-overlays'
import { $gateway } from '@/store/gateway'
import { $profiles } from '@/store/profile'
import { clearAllPrompts, sessionVaultCodeRequest, setVaultCodeRequest } from '@/store/prompts'
import { rememberServerRequest, resetServerRequestsForTests } from '@/store/server-requests'
import { _resetSessionOwnerHintsForTests, setSessionOwnerHint } from '@/store/session'

stubResizeObserver()

beforeEach(() => {
  resetServerRequestsForTests()
})

afterEach(() => {
  cleanup()
  clearAllPrompts()
  resetServerRequestsForTests()
  _resetSessionOwnerHintsForTests()
  $gateway.set(null)
  vi.clearAllMocks()
})

// The form's own button (`submit_label`) rides the same card: one consent enters the code AND presses
// it, instead of a second approval card after the code is in.
function open(requestId: string) {
  $profiles.set([{ name: 'owner' }] as never)
  setSessionOwnerHint('session-a', { connectionId: 'conn-1', profile: 'owner' })
  const respond = vi.fn()
  $gateway.set({ request: vi.fn() } as never)
  rememberServerRequest({ fail: vi.fn(), id: requestId, method: 'vault.code', params: {}, respond })
  setVaultCodeRequest({ hint: '', requestId, sessionId: 'session-a', site: 'ads.google.com', submitLabel: 'Verify' })
  render(<PromptOverlays sessionId="session-a" />)

  return {
    box: document.querySelector('#vault-code-press') as HTMLButtonElement,
    input: document.querySelector('input[autocomplete=one-time-code]') as HTMLInputElement,
    respond,
    submit: document.querySelector('button[type=submit]') as HTMLButtonElement
  }
}

it('enters the code and presses Verify with one answer when the box stays ticked', async () => {
  const { box, input, respond, submit } = open('req-v1')
  expect(box.getAttribute('aria-checked')).toBe('true')
  expect(document.body.textContent).toContain('Press “Verify” after entering the code')
  fireEvent.change(input, { target: { value: '604 217' } })
  expect(submit.textContent).toBe('Enter code and press Verify')
  fireEvent.submit(input.closest('form')!)

  await waitFor(() => expect(respond).toHaveBeenCalledTimes(1))
  expect(respond).toHaveBeenCalledWith({ submit: true, value: '604217' })
  await waitFor(() => expect(sessionVaultCodeRequest('session-a').get()).toBeNull())
})

it('unticking the box enters the code without pressing Verify', async () => {
  const { box, input, respond, submit } = open('req-v2')
  fireEvent.click(box)
  expect(box.getAttribute('aria-checked')).toBe('false')
  fireEvent.change(input, { target: { value: '604217' } })
  expect(submit.textContent).toBe('Enter code')
  fireEvent.submit(input.closest('form')!)

  await waitFor(() => expect(respond).toHaveBeenCalledTimes(1))
  expect(respond).toHaveBeenCalledWith({ submit: false, value: '604217' })
})

it('Skip answers an empty code and no button choice', async () => {
  const { respond } = open('req-v3')
  fireEvent.click(Array.from(document.querySelectorAll('button')).find(b => b.textContent === 'Skip')!)

  await waitFor(() => expect(respond).toHaveBeenCalledTimes(1))
  expect(respond).toHaveBeenCalledWith({ value: '' })
})
