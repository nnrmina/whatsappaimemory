import { ArrowUpRight, FileText } from 'lucide-react'
import { bakuDate, withoutCitationMarkers } from './format'

export type Citation = {
  citation_id: string; source_message_id: string; conversation_id: string
  whatsapp_label: string; evidence_text: string
}
export type SummaryResult = {
  overview: string; overview_citation_ids?: string[]; abstained: boolean; warnings: string[]
  citations: Citation[]
  sections: {kind: string; title: string; points: {text: string; citation_ids: string[]}[]}[]
  coverage: {message_count: number; first_message_at: string | null; last_message_at: string | null; chunk_count: number; truncated: boolean}
  duration_seconds: number
}

export const timeLabel = new Intl.DateTimeFormat('az-AZ', {
  hour: '2-digit', minute: '2-digit', timeZone: 'Asia/Baku',
})

export function CitationLink({ citation, open }: {citation: Citation; open: (citation: Citation) => void}) {
  return <button type="button" className="source-link" title={citation.whatsapp_label}
    aria-label={`Mənbə ${citation.citation_id} · ${citation.whatsapp_label}`}
    onClick={() => open(citation)}>{citation.citation_id}<ArrowUpRight size={11} /></button>
}

export function SummaryView({ result, scope, conversationId, open }: {
  result: SummaryResult; scope: string; conversationId: string; open: (citation: Citation) => void
}) {
  const references = new Map(result.citations.filter(c => c.conversation_id === conversationId).map(c => [c.citation_id, c]))
  const chips = (ids: string[]) => [...new Set(ids)].flatMap(id => {
    const citation = references.get(id)
    return citation ? [<CitationLink key={id} citation={citation} open={open} />] : []
  })
  const {coverage} = result
  const overview = withoutCitationMarkers(result.overview)
  const dates = [coverage.first_message_at, coverage.last_message_at].flatMap(value =>
    value ? [bakuDate(new Date(value))] : [],
  )
  return <div className="summary-result">
    <div className="coverage">
      <FileText size={15} />
      <div><strong>{coverage.message_count} mesaj · {coverage.truncated ? 'Qismən əhatə' : coverage.message_count === 1 ? 'Tək mesaj' : scope}</strong>
        {dates.length > 0 && <small>{[...new Set(dates)].join(' – ')}</small>}
      </div>
    </div>
    <div className="summary-overview"><h4>İcmal</h4><p>{overview} {chips(result.overview_citation_ids || [])}</p></div>
    {result.sections.map(section => {
      const points = section.points.filter(point => !overview.includes(withoutCitationMarkers(point.text)) ||
        point.citation_ids.some(id => !result.overview_citation_ids?.includes(id)))
      return points.length > 0 && <section className={`summary-section kind-${section.kind}`} key={section.kind}>
        <h4>{section.title}</h4><ul>{points.map((point, i) =>
          <li key={i}>{withoutCitationMarkers(point.text)} {chips(point.citation_ids)}</li>)}</ul>
      </section>
    })}
    {result.warnings.map(warning => <p className="summary-warning" key={warning}>{warning}</p>)}
  </div>
}
