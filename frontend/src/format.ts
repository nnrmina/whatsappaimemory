export function messageText(message: {transcription_text: string | null; original_text: string | null}): string {
  return message.transcription_text || message.original_text || 'Mətn mövcud deyil'
}

export function orderedMessages<T extends {id: string}>(messages: T[]): T[] {
  return [...messages].reverse()
}

/** The interface renders reference chips separately from the generated prose. */
export function withoutCitationMarkers(text: string) {
  return text.replace(/\s*[\[(]\s*C\d+(?:\s*[,;]\s*C\d+)*\s*[\])]/gi, '').trim()
}

export function summaryScope(from: string, to: string) {
  if (from && to) return `${from} – ${to}`
  if (from) return `${from} tarixindən sonra`
  if (to) return `${to} tarixinədək`
  return 'Bütün söhbət'
}


const bakuCalendar = new Intl.DateTimeFormat('en', {
  day: 'numeric', month: 'numeric', year: 'numeric', timeZone: 'Asia/Baku',
})
const months = ['yanvar', 'fevral', 'mart', 'aprel', 'may', 'iyun',
  'iyul', 'avqust', 'sentyabr', 'oktyabr', 'noyabr', 'dekabr']

export function bakuDate(date: Date) {
  const parts = Object.fromEntries(bakuCalendar.formatToParts(date).map(part => [part.type, part.value]))
  return `${parts.day} ${months[Number(parts.month) - 1]} ${parts.year}`
}
