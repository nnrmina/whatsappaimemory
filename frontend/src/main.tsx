import React, { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import {
  AudioLines, ArrowLeft, ArrowUpRight, BookOpen, ChevronLeft, CircleAlert, FileText, LoaderCircle,
  LogOut, Maximize2, MessageSquare, Minimize2, Moon, PanelRight, Search, Send, Sparkles, Sun, X,
} from 'lucide-react'
import { bakuDate, messageText, orderedMessages, summaryScope, withoutCitationMarkers } from './format'
import { panelStyle, readPanels, ResizeHandle } from './panels'
import { CitationLink, SummaryView, timeLabel, type Citation, type SummaryResult } from './summary-view'
import './style.css'

type Conversation = { id: string; sender: string; preview: string | null; timestamp: string }
type Message = {
  id: string; conversation_id: string; sender: string; message_type: string; original_text: string | null
  transcription_text: string | null; original_language: string | null; message_timestamp: string; outgoing: boolean; direction?: "inbound" | "outbound" | "unknown"
}
type Answer = { answer: string; citations: Citation[]; abstained: boolean }
type Insight = {
  facts: { id: string; text: string; source_id: string; current: boolean }[]
  entities: { id: string; name: string; type: string }[]
}
type Job = {
  id: string; status: string; stage: string; progress_done: number; progress_total: number
  error_message: string | null; result?: SummaryResult | null
}
type DateRange = { from: string; to: string }
const EMPTY_RANGE = { from: '', to: '' }
const PAGE_SIZE = 40
const WAIT_LIMIT = 65 * 60 * 1000
const ERRORS: Record<string, string> = {
  conversation_not_found: 'Söhbət tapılmadı.',
  summary_not_found: 'Xülasə tapşırığı tapılmadı. Yenidən cəhd edin.',
  summary_queue_unavailable: 'Xülasə xidməti hazırda əlçatan deyil.',
  dashboard_not_configured: 'Panel konfiqurasiya edilməyib.',
}

async function api<T>(key: string, path: string, options: RequestInit = {}): Promise<T> {
  const response = await fetch('/api/v1/dashboard' + path, {
    ...options, headers: { Authorization: 'Bearer ' + key, 'Content-Type': 'application/json' },
  })
  if (!response.ok) {
    const detail = await response.json().then(body => body.detail).catch(() => '')
    if (response.status === 401) throw new Error('Giriş açarı yanlışdır.')
    throw new Error(ERRORS[detail] || (response.status === 422
      ? 'Sorğu parametrlərini yoxlayın.' : 'Sorğunu yerinə yetirmək mümkün olmadı.'))
  }
  return response.json()
}

function Busy({ children }: React.PropsWithChildren) {
  return <p className="busy" role="status"><LoaderCircle size={16} className="spin" />{children}</p>
}

function Empty({ title, children }: React.PropsWithChildren<{ title: string }>) {
  return <div className="empty"><div className="empty-icon"><MessageSquare size={22} /></div>
    <h3>{title}</h3>{children && <p>{children}</p>}</div>
}

function Avatar({ name }: { name: string }) {
  return <span className="avatar" aria-hidden="true">{name.trim().slice(0, 1).toLocaleUpperCase('az')}</span>
}

function MessageBubble({ message, highlighted }: {message: Message; highlighted?: boolean}) {
  const timestamp = new Date(message.message_timestamp)
  const audio = ['audio', 'voice'].includes(message.message_type)
  return <article id={`message-${message.id}`} tabIndex={-1}
    className={`bubble ${message.outgoing ? 'outgoing' : 'incoming'} ${highlighted ? 'highlighted' : ''}`}>
    <strong>{message.outgoing ? 'Siz' : message.direction === 'unknown' ? 'Göndərən təsdiqlənməyib' : message.sender}</strong>
    {audio && <div className="voice"><AudioLines size={18} /><span>Səsli mesaj</span>
      <small>{message.transcription_text ? 'Transkript' : 'Transkript mövcud deyil'}</small></div>}
    <p>{messageText(message)}</p>
    <footer><span>{message.original_language?.toUpperCase()}</span>
      <time dateTime={message.message_timestamp}>{timeLabel.format(timestamp)}</time></footer>
  </article>
}

function SearchBox({ token, conversation, open }: {
  token: string; conversation?: string; open: (citation: Citation) => void
}) {
  const [question, setQuestion] = useState('')
  const [answer, setAnswer] = useState<Answer | null>(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  async function submit(event: React.FormEvent) {
    event.preventDefault()
    if (busy || !question.trim()) return
    setBusy(true)
    setError('')
    setAnswer(null)
    try {
      setAnswer(await api<Answer>(token, '/search', { method: 'POST',
        body: JSON.stringify({ question, ...(conversation && { conversation_id: conversation }) }),
      }))
    } catch (exception) {
      setError((exception as Error).message)
    } finally {
      setBusy(false)
    }
  }

  return <div className="search-content"><form className="question" onSubmit={submit}>
    <input aria-label="Sualınız" placeholder="Yaddaşdan soruşun" value={question} onChange={event => setQuestion(event.target.value)} />
    <button disabled={busy || !question.trim()} aria-label="Axtar" type="submit"><Send size={17} /></button>
  </form>
    {busy && <Busy>Mənbələr axtarılır…</Busy>}
    {error && <p role="alert" className="error"><CircleAlert size={16} />{error}</p>}
    {answer && <div className="search-answer"><p>{withoutCitationMarkers(answer.answer)}</p>
      <div className="citation-list">{answer.citations.filter(c => !conversation || c.conversation_id === conversation)
        .map(c => <CitationLink key={c.citation_id} citation={c} open={open} />)}</div></div>}
  </div>
}

function SummaryPanel({ token, conversation, open }: {
  token: string; conversation: string; open: (citation: Citation) => void
}) {
  const [range, setRange] = useState<DateRange>(EMPTY_RANGE)
  const [submittedRange, setSubmittedRange] = useState<DateRange>(EMPTY_RANGE)
  const [mode, setMode] = useState<'quick' | 'detailed'>('quick')
  const [job, setJob] = useState<Job | null>(null)
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState('')
  const started = useRef(0)
  const jobId = job?.id
  const working = !!job && ['queued', 'processing'].includes(job.status)

  useEffect(() => {
    if (!jobId || !working) return
    const controller = new AbortController()
    let timer: ReturnType<typeof setTimeout>
    async function poll() {
      if (Date.now() - started.current > WAIT_LIMIT) {
        setError('Xülasə üçün gözləmə müddəti bitdi.')
        setJob(null)
        return
      }
      try {
        const current = await api<Job>(token, '/summaries/' + jobId, { signal: controller.signal })
        if (controller.signal.aborted) return
        setJob(current)
        if (['queued', 'processing'].includes(current.status)) timer = setTimeout(poll, 1800)
      } catch (exception) {
        if (controller.signal.aborted) return
        setError((exception as Error).message)
        setJob(null)
      }
    }
    timer = setTimeout(poll, 1200)
    return () => { controller.abort(); clearTimeout(timer) }
  }, [jobId, token, working])

  async function summarize(event: React.FormEvent) {
    event.preventDefault()
    if (working || submitting) return
    if (range.from && range.to && range.from > range.to) {
      setError('Başlanğıc tarixi son tarixdən sonra ola bilməz.')
      return
    }
    setError('')
    setSubmitting(true)
    try {
      const queued = await api<Job>(token, '/summaries', { method: 'POST', body: JSON.stringify({
        conversation_id: conversation, mode, date_from: range.from || null, date_to: range.to || null,
      }) })
      started.current = Date.now()
      setSubmittedRange(range)
      setJob(queued)
    } catch (exception) {
      setError((exception as Error).message)
    } finally {
      setSubmitting(false)
    }
  }

  const stage: Record<string, string> = {
    queued: 'Növbədədir…', loading_messages: 'Mesajlar yüklənir…', summarizing: 'Mesajlar xülasə edilir…',
    verifying: 'Mənbələr və dil yoxlanılır…', merging: 'Bölmələr birləşdirilir…',
  }

  return <section className="summary-card">
    <form onSubmit={summarize}>
      <div className="section-heading"><div><h3>Söhbətin xülasəsi</h3>
        <p>{summaryScope(range.from, range.to)}</p></div><FileText size={19} /></div>
      <div className="modes" aria-label="Xülasə rejimi">
        {(['quick', 'detailed'] as const).map(value => <button key={value} type="button"
          aria-pressed={mode === value} onClick={() => setMode(value)}>{value === 'quick' ? 'Qısa' : 'Ətraflı'}</button>)}
      </div>
      <div className="dates">
        <label>Başlanğıc<input type="date" value={range.from} max={range.to || undefined}
          onChange={event => setRange({ ...range, from: event.target.value })} /></label>
        <label>Son<input type="date" value={range.to} min={range.from || undefined}
          onChange={event => setRange({ ...range, to: event.target.value })} /></label>
      </div>
      <div className="summary-actions"><button className="primary" disabled={working || submitting}>
        <Sparkles size={16} /> Xülasə yarat</button>
        {(range.from || range.to) && <button className="quiet" type="button" onClick={() => setRange(EMPTY_RANGE)}>
          Tarixləri sıfırla</button>}</div>
    </form>
    {error && <p role="alert" className="error"><CircleAlert size={16} />{error}</p>}
    {job?.status === 'failed' && <p role="alert" className="error"><CircleAlert size={16} />
      {job.error_message || 'Xülasə yaradıla bilmədi.'}</p>}
    {(submitting || working) && <Busy>{stage[job?.stage || 'queued'] || stage.queued}
      {job && job.progress_total > 1 && ` ${Math.min(job.progress_done + 1, job.progress_total)}/${job.progress_total}`}</Busy>}
    {job?.status === 'completed' && job.result && <SummaryView result={job.result}
      scope={summaryScope(submittedRange.from, submittedRange.to)} conversationId={conversation} open={open} />}
  </section>
}

function App() {
  const [token, setToken] = useState('')
  const [credential, setCredential] = useState('')
  const [loggingIn, setLoggingIn] = useState(false)
  const [conversations, setConversations] = useState<Conversation[]>([])
  const [selected, setSelected] = useState<Conversation | null>(null)
  const [messages, setMessages] = useState<Message[]>([])
  const [more, setMore] = useState(false)
  const [query, setQuery] = useState('')
  const [insight, setInsight] = useState<Insight | null>(null)
  const [openPanel, setOpenPanel] = useState(false)
  const [tab, setTab] = useState<'summary' | 'facts' | 'search'>('summary')
  const [focus, setFocus] = useState(false)
  const [dark, setDark] = useState(localStorage.getItem('theme') === 'dark')
  const [mobileChat, setMobileChat] = useState(false)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const [listLoading, setListLoading] = useState(false)
  const [olderLoading, setOlderLoading] = useState(false)
  const [page, setPage] = useState<'chat' | 'search'>('chat')
  const [source, setSource] = useState<Message | null>(null)
  const [highlight, setHighlight] = useState<string | null>(null)
  const [sizes, setSizes] = useState(readPanels)
  const messagesPane = useRef<HTMLDivElement>(null)
  const restoreScroll = useRef<number | null>(null)
  const selection = useRef<string | null>(null)

  useEffect(() => {
    document.documentElement.classList.toggle('dark', dark)
    localStorage.setItem('theme', dark ? 'dark' : 'light')
  }, [dark])
  useEffect(() => {
    if (!openPanel) return
    function escape(event: KeyboardEvent) { if (event.key === 'Escape') setOpenPanel(false) }
    window.addEventListener('keydown', escape)
    return () => window.removeEventListener('keydown', escape)
  }, [openPanel])
  useEffect(() => { localStorage.setItem('dashboard-panels', JSON.stringify(sizes)) }, [sizes])

  useEffect(() => {
    if (!token) return
    setListLoading(true)
    const abort = new AbortController()
    const timer = setTimeout(() => {
      api<Conversation[]>(token, '/conversations?q=' + encodeURIComponent(query), {signal: abort.signal})
        .then(setConversations).catch(e => { if (!abort.signal.aborted) setError(e.message) })
        .finally(() => { if (!abort.signal.aborted) setListLoading(false) })
    }, 180)
    return () => { clearTimeout(timer); abort.abort() }
  }, [token, query])

  const activeId = selected?.id
  useEffect(() => {
    if (!token || !activeId) return
    const abort = new AbortController()
    setLoading(true)
    setMessages([])
    setInsight(null)
    setMore(false)
    restoreScroll.current = null
    const base = '/conversations/' + encodeURIComponent(activeId)
    api<Message[]>(token, base + '/messages', {signal: abort.signal}).then(rows => {
      setMessages(rows)
      setMore(rows.length === PAGE_SIZE)
    }).catch(e => { if (!abort.signal.aborted) setError(e.message) })
      .finally(() => { if (!abort.signal.aborted) setLoading(false) })
    api<Insight>(token, base + '/insights', {signal: abort.signal}).then(setInsight)
      .catch(e => { if (!abort.signal.aborted) setError(e.message) })
    return () => abort.abort()
  }, [token, activeId])

  useLayoutEffect(() => {
    const pane = messagesPane.current
    if (!pane || loading || source) return
    if (highlight) {
      const target = document.getElementById(`message-${highlight}`)
      target?.scrollIntoView({block: 'center'})
      target?.focus({preventScroll: true})
    } else if (restoreScroll.current !== null) {
      pane.scrollTop = pane.scrollHeight - restoreScroll.current
      restoreScroll.current = null
    } else {
      pane.scrollTop = pane.scrollHeight
    }
  }, [messages, loading, page, source, highlight])

  async function login(event: React.FormEvent) {
    event.preventDefault()
    setLoggingIn(true)
    setError('')
    try {
      await api(credential, '/session')
      setToken(credential)
      setCredential('')
    } catch (exception) {
      setError((exception as Error).message)
    } finally {
      setLoggingIn(false)
    }
  }

  function choose(conversation: Conversation) {
    selection.current = conversation.id
    setSelected(conversation)
    setMobileChat(true)
    setPage('chat')
    setSource(null)
    setHighlight(null)
    setTab('summary')
  }

  async function older() {
    if (!activeId || olderLoading) return
    setOlderLoading(true)
    try {
      const rows = await api<Message[]>(token, '/conversations/' + encodeURIComponent(activeId) +
        '/messages?offset=' + messages.length)
      if (selection.current !== activeId) return
      const pane = messagesPane.current
      if (pane) restoreScroll.current = pane.scrollHeight - pane.scrollTop
      setHighlight(null)
      setMessages([...messages, ...rows])
      setMore(rows.length === PAGE_SIZE)
    } catch (exception) {
      setError((exception as Error).message)
    } finally {
      setOlderLoading(false)
    }
  }

  async function openSource(id: string, scope: string) {
    try {
      const found = await api<Message>(token, '/messages/' + encodeURIComponent(id))
      if (found.id !== id || found.conversation_id !== scope) throw new Error('Mənbə bu söhbətə aid deyil.')
      if (page === 'chat' && scope === selection.current && messages.some(item => item.id === id)) {
        setHighlight(null)
        requestAnimationFrame(() => setHighlight(id))
        if (window.matchMedia('(max-width: 1100px)').matches) setOpenPanel(false)
      } else {
        setSource(found)
        setPage('chat')
        setMobileChat(true)
        if (window.matchMedia('(max-width: 1100px)').matches) setOpenPanel(false)
      }
    } catch (exception) {
      setError((exception as Error).message)
    }
  }

  const openCitation = (citation: Citation) => { void openSource(citation.source_message_id, citation.conversation_id) }
  const panel = !!selected && !source && page === 'chat' && openPanel && !focus

  if (!token) return <main className="login">
    <section className="login-card"><div className="brand-mark"><MessageSquare size={23} /></div>
      <h1>WhatsApp yaddaşı</h1><p>Söhbətlər və mənbəli AI xülasələri</p>
      <form onSubmit={login}><label htmlFor="credential">Giriş açarı</label>
        <input id="credential" type="password" required value={credential} autoFocus
          onChange={event => setCredential(event.target.value)} />
        {error && <p className="error" role="alert">{error}</p>}
        <button className="primary" disabled={loggingIn}>{loggingIn ? 'Yoxlanılır…' : 'Daxil ol'}</button>
      </form>
    </section>
  </main>

  return <div className={`app ${panel ? 'with-panel' : ''} ${focus ? 'focus-mode' : ''} ${mobileChat ? 'mobile-chat' : ''}`}
    style={panelStyle(sizes)}>
    <nav className="rail" aria-label="Əsas naviqasiya">
      <div className="brand-mark" title="WhatsApp yaddaşı"><MessageSquare size={20} /></div>
      <button aria-label="Söhbətlər" title="Söhbətlər" aria-pressed={page === 'chat'}
        onClick={() => { setPage('chat'); setMobileChat(false); setSource(null) }}><BookOpen size={19} /></button>
      <button aria-label="AI axtarış" title="AI axtarış" aria-pressed={page === 'search'}
        onClick={() => { setPage('search'); setMobileChat(true); setSource(null) }}><Search size={20} /></button>
      <div className="rail-bottom">
        <button aria-label="Mövzunu dəyiş" title="Mövzunu dəyiş" onClick={() => setDark(!dark)}>
          {dark ? <Sun size={19} /> : <Moon size={19} />}</button>
        <button aria-label="Çıxış" title="Çıxış" onClick={() => {
          selection.current = null
          setToken(''); setSelected(null); setMessages([]); setSource(null); setInsight(null)
          setConversations([]); setQuery(''); setError(''); setPage('chat'); setFocus(false); setMobileChat(false)
        }}><LogOut size={19} /></button>
      </div>
    </nav>
    <aside className="sidebar"><header><h1>Söhbətlər</h1></header>
      <label className="search-field"><Search size={16} /><input aria-label="Söhbətlərdə axtar"
        placeholder="Söhbət axtar" value={query} onChange={event => setQuery(event.target.value)} /></label>
      <div className="conversation-list" aria-busy={listLoading}>
        {listLoading && !conversations.length ? <Busy>Söhbətlər yüklənir…</Busy> :
          !conversations.length ? <p className="muted sidebar-empty">Söhbət tapılmadı.</p> :
            conversations.map(item => <button key={item.id} className="conversation"
              aria-current={item.id === activeId ? 'true' : undefined} onClick={() => choose(item)}>
              <Avatar name={item.sender} /><span className="conversation-copy">
                <span className="conversation-name">{item.sender}</span>
                <span className="preview">{item.preview || 'Önizləmə yoxdur'}</span></span>
              <time dateTime={item.timestamp}>{timeLabel.format(new Date(item.timestamp))}</time>
            </button>)}
      </div>
      <ResizeHandle side="sidebar" size={sizes.sidebar} update={sidebar => setSizes(prev => ({ ...prev, sidebar }))} />
    </aside>

    <main className="workspace">
      <header className="workspace-header">
        <button className="icon mobile-back" aria-label="Söhbətlərə qayıt" onClick={() => {
          setMobileChat(false); setPage('chat'); setSource(null)
        }}><ChevronLeft size={20} /></button>
        {page === 'chat' && selected && !source && <Avatar name={selected.sender} />}
        <div className="workspace-title"><h2>{page === 'search' ? 'AI axtarış' :
          source ? 'Mənbə mesajı' : selected?.sender || 'Yaddaş'}</h2>
          {page === 'chat' && selected && !source && <small>Yalnız oxuma</small>}</div>
        <div className="header-actions">
          {selected && page === 'chat' && !source && <>
            <button className="icon" aria-label={focus ? 'Fokus rejimindən çıx' : 'Fokus rejimi'}
              title={focus ? 'Fokus rejimindən çıx' : 'Fokus rejimi'} onClick={() => setFocus(!focus)}>
              {focus ? <Minimize2 size={18} /> : <Maximize2 size={18} />}</button>
            <button className="icon" aria-label="AI məlumatları" aria-expanded={panel} title="AI məlumatları"
              onClick={() => { if (focus) { setFocus(false); setOpenPanel(true) } else setOpenPanel(!openPanel) }}>
              <PanelRight size={18} /></button>
          </>}
        </div>
      </header>
      {page === 'search' ? <div className="full-search"><SearchBox token={token} open={openCitation} /></div>
        : source ? <div className="messages source-context">
          <button className="quiet return" onClick={() => setSource(null)}><ArrowLeft size={15} /> Söhbətə qayıt</button>
          <div className="date"><span>{bakuDate(new Date(source.message_timestamp))}</span></div>
          <MessageBubble message={source} highlighted />
        </div>
        : !selected ? <Empty title="Söhbət seçin">Mesajları və AI xülasəsini burada görə bilərsiniz.</Empty>
        : <div className="messages" ref={messagesPane} aria-busy={loading}>
          {loading ? <Busy>Söhbət yüklənir…</Busy> : !messages.length
            ? <Empty title="Bu söhbətdə mesaj yoxdur" /> : <div className="message-feed">
              {more && <button className="older" disabled={olderLoading} onClick={older}>
                {olderLoading ? 'Yüklənir…' : 'Əvvəlki mesajları göstər'}</button>}
              {orderedMessages(messages).map((message, index, list) => {
                const day = bakuDate(new Date(message.message_timestamp))
                return <React.Fragment key={message.id}>
                  {(!index || bakuDate(new Date(list[index - 1].message_timestamp)) !== day) &&
                    <div className="date"><span>{day}</span></div>}
                  <MessageBubble message={message} highlighted={highlight === message.id} />
                </React.Fragment>
              })}
            </div>}
        </div>}
    </main>

    {selected && <aside className="insights" hidden={!panel} aria-label="AI məlumatları">
      <ResizeHandle side="insights" size={sizes.insights} update={insights => setSizes(prev => ({ ...prev, insights }))} />
      <header><div><Sparkles size={18} /><h2>AI məlumatları</h2></div>
        <button className="icon" aria-label="Paneli bağla" onClick={() => setOpenPanel(false)}><X size={18} /></button></header>
      <nav className="panel-tabs" aria-label="AI panelinin bölmələri">
        {([['summary', 'Xülasə'], ['facts', 'Faktlar'], ['search', 'Axtarış']] as const).map(([name, label]) =>
          <button key={name} aria-pressed={tab === name} onClick={() => setTab(name)}>{label}</button>)}
      </nav>
      <div className="insights-body">
        <div hidden={tab !== 'summary'}><SummaryPanel key={activeId} token={token} conversation={selected.id} open={openCitation} /></div>
        {tab === 'facts' && <section className="fact-section"><h3>Söhbətdən faktlar</h3>
          {insight?.facts.length ? insight.facts.map(f => <button className="fact" key={f.id}
            onClick={() => void openSource(f.source_id, selected.id)}><span>{f.text}</span>
            <small>{f.current ? 'Cari' : 'Əvvəlki'} <ArrowUpRight size={13} /></small></button>)
            : insight ? <p className="muted">Fakt tapılmadı.</p> : <Busy>Faktlar yüklənir…</Busy>}
        </section>}
        {tab === 'search' && <SearchBox key={activeId} token={token} conversation={selected.id} open={openCitation} />}
      </div>
    </aside>}
    {panel && <button className="panel-scrim" aria-label="AI panelini bağla" onClick={() => setOpenPanel(false)} />}
    {error && <div role="alert" className="toast"><CircleAlert size={16} />{error}
      <button className="icon" onClick={() => setError('')} aria-label="Xətanı bağla"><X size={17} /></button></div>}
  </div>
}

createRoot(document.getElementById('root')!).render(<App />)
