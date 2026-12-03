import { describe, expect, it } from 'vitest'
import { bakuDate, messageText, orderedMessages, summaryScope, withoutCitationMarkers } from './format'

describe('conversation presentation', () => {
  it('displays the transcript of a voice message', () => {
    expect(messageText({transcription_text: 'Salam, dünya', original_text: null})).toBe('Salam, dünya')
  })
  it('reports unavailable content without inventing it', () => {
    expect(messageText({transcription_text: null, original_text: null})).toBe('Mətn mövcud deyil')
  })
  it('displays paginated messages from oldest to newest without mutating the response', () => {
    const rows = [{id: 'new'}, {id: 'old'}]
    expect(orderedMessages(rows).map(row => row.id)).toEqual(['old', 'new'])
    expect(rows[0].id).toBe('new')
  })
})


describe('summary presentation', () => {
  it('uses Azerbaijani calendar names and the Baku day at UTC midnight boundaries', () => {
    expect(bakuDate(new Date('2026-11-22T20:00:00Z'))).toBe('23 noyabr 2026')
  })
  it('removes inline citation markers while leaving prose and named terms intact', () => {
    expect(withoutCitationMarkers('Atlas API (C1) [C1, C2] üçün qərar (25 noyabr)'))
      .toBe('Atlas API üçün qərar (25 noyabr)')
  })
  it('uses the entire conversation as the default and keeps explicit bounds visible', () => {
    expect(summaryScope('', '')).toBe('Bütün söhbət')
    expect(summaryScope('2026-11-22', '')).toContain('2026-11-22')
    expect(summaryScope('', '2026-11-23')).toContain('2026-11-23')
  })
})
