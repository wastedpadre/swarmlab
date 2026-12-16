import { useEffect, useMemo, useState, type FormEvent } from 'react'
import {
  ArrowDownToLine,
  Check,
  Download,
  ExternalLink,
  HardDrive,
  Heart,
  Lock,
  Pause,
  Play,
  RotateCw,
  Search,
  Sparkles,
  X,
} from 'lucide-react'
import { request, short } from './core'
import { Modal } from './Panels'
import './hub.css'

type Summary = {
  id: string
  author: string
  kind: string | null
  library: string | null
  downloads: number
  likes: number
  updated: string | null
  gated: boolean
  matched: string[]
  formats: string[]
  base: string | null
  license: string | null
}
type HubFile = { name: string; size: number; sha256: string | null; training: boolean }
type Detail = Summary & {
  sha: string
  tags: string[]
  files: HubFile[]
  size: number
  training: boolean
  architecture: string | null
  url: string
}
type Job = {
  id: number
  repo: string
  status: 'queued' | 'downloading' | 'verifying' | 'paused' | 'done' | 'failed' | 'cancelled'
  total: number
  done: number
  speed: number
  current: string | null
  error: string | null
  training: boolean
  folder: string
  files: { name: string; size: number; done: boolean }[]
}
type Downloads = { jobs: Job[]; folder: string; token: boolean; free: number }

const TERMS: [string, string][] = [
  ['uncensored', 'Uncensored'],
  ['abliterated', 'Abliterated'],
  ['unfiltered', 'Unfiltered'],
  ['unaligned', 'Unaligned'],
  ['unrestricted', 'Unrestricted'],
  ['decensored', 'Decensored'],
  ['heretic', 'Heretic'],
  ['not-for-all-audiences', 'NSFW-tagged'],
]
const KINDS: [string, string][] = [
  ['', 'All types'],
  ['text-generation', 'Text generation (LLM)'],
  ['image-text-to-text', 'Vision-language'],
  ['any-to-any', 'Any-to-any'],
  ['text-to-image', 'Text to image'],
  ['image-to-image', 'Image to image'],
  ['text-to-video', 'Text to video'],
  ['image-to-video', 'Image to video'],
  ['text-to-speech', 'Text to speech'],
  ['text-to-audio', 'Text to audio'],
  ['automatic-speech-recognition', 'Speech recognition'],
  ['feature-extraction', 'Embeddings'],
  ['sentence-similarity', 'Sentence similarity'],
  ['text-classification', 'Text classification'],
  ['visual-question-answering', 'Visual QA'],
]
const FORMATS: [string, string][] = [
  ['', 'Any format'],
  ['gguf', 'GGUF'],
  ['safetensors', 'Safetensors'],
  ['transformers', 'Transformers'],
  ['diffusers', 'Diffusers'],
  ['peft', 'PEFT adapter'],
  ['lora', 'LoRA'],
  ['mlx', 'MLX'],
  ['onnx', 'ONNX'],
]
const SORTS: [string, string][] = [
  ['downloads', 'Most downloads'],
  ['trendingScore', 'Trending'],
  ['likes', 'Most likes'],
  ['lastModified', 'Recently updated'],
  ['createdAt', 'Newest'],
]
const kindName = Object.fromEntries(KINDS)

export const bytes = (n: number) => {
  if (!n) return '—'
  const units = ['B', 'KB', 'MB', 'GB', 'TB']
  const i = Math.min(units.length - 1, Math.floor(Math.log(n) / Math.log(1024)))
  return (n / 1024 ** i).toFixed(i > 2 ? 2 : i ? 1 : 0) + ' ' + units[i]
}
const ago = (iso: string | null) => {
  if (!iso) return ''
  const days = Math.floor((Date.now() - Date.parse(iso)) / 86400000)
  return days < 1 ? 'today' : days < 31 ? days + 'd ago' : days < 365 ? Math.floor(days / 30) + 'mo ago' : Math.floor(days / 365) + 'y ago'
}

export function Hub() {
  const [q, setQ] = useState('')
  const [kind, setKind] = useState('')
  const [format, setFormat] = useState('')
  const [sort, setSort] = useState('downloads')
  const [terms, setTerms] = useState(() => new Set(TERMS.slice(0, -1).map(([t]) => t)))
  const [models, setModels] = useState<Summary[]>([])
  const [cursor, setCursor] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [partial, setPartial] = useState(false)
  const [open, setOpen] = useState<string>()
  const [downloads, setDownloads] = useState<Downloads>()

  const query = (next?: string | null) =>
    'hub/search?' +
    new URLSearchParams({ q, kind, format, sort, terms: [...terms].join(','), ...(next ? { cursor: next } : {}) })

  async function run(more = false) {
    setLoading(true)
    setError('')
    try {
      const res = await request<{ models: Summary[]; cursor: string | null; partial: boolean }>(
        query(more ? cursor : null),
      )
      setModels((prev) => {
        if (!more) return res.models
        const seen = new Set(prev.map((m) => m.id))
        return [...prev, ...res.models.filter((m) => !seen.has(m.id))]
      })
      setCursor(res.cursor)
      setPartial(res.partial)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setLoading(false)
    }
  }

  // Search again whenever a filter changes; free text waits for Enter.
  useEffect(() => {
    run()
  }, [kind, format, sort, terms])

  const active = downloads?.jobs.some((j) => ['queued', 'downloading', 'verifying'].includes(j.status))
  useEffect(() => {
    let stop = false
    let timer = 0
    async function poll() {
      try {
        const d = await request<Downloads>('hub/downloads')
        if (!stop) setDownloads(d)
      } catch {
        /* The main poll already reports a disconnected trainer. */
      }
      if (!stop) timer = window.setTimeout(poll, active ? 1000 : 4000)
    }
    poll()
    return () => {
      stop = true
      window.clearTimeout(timer)
    }
  }, [active])

  const refreshDownloads = () => request<Downloads>('hub/downloads').then(setDownloads, () => {})

  return (
    <div className="hub">
      <form
        className="panel hub-search"
        onSubmit={(e: FormEvent) => {
          e.preventDefault()
          run()
        }}
      >
        <div className="hub-query">
          <label className="hub-input">
            <Search />
            <input
              value={q}
              onChange={(e) => setQ(e.target.value)}
              placeholder="Narrow by name, e.g. qwen, llama, flux, wan…"
              aria-label="Search Hugging Face"
            />
          </label>
          <button className="btn primary" disabled={loading}>
            {loading ? <RotateCw className="spin" /> : <Search />}Search
          </button>
        </div>
        <div className="hub-filters">
          <select value={kind} onChange={(e) => setKind(e.target.value)} aria-label="Model type">
            {KINDS.map(([v, n]) => (
              <option key={v} value={v}>{n}</option>
            ))}
          </select>
          <select value={format} onChange={(e) => setFormat(e.target.value)} aria-label="File format">
            {FORMATS.map(([v, n]) => (
              <option key={v} value={v}>{n}</option>
            ))}
          </select>
          <select value={sort} onChange={(e) => setSort(e.target.value)} aria-label="Sort">
            {SORTS.map(([v, n]) => (
              <option key={v} value={v}>{n}</option>
            ))}
          </select>
        </div>
        <div className="hub-terms" role="group" aria-label="Match terms">
          {TERMS.map(([t, name]) => (
            <button
              type="button"
              key={t}
              aria-pressed={terms.has(t)}
              onClick={() =>
                setTerms((prev) => {
                  const next = new Set(prev)
                  if (next.has(t)) {
                    if (next.size > 1) next.delete(t)
                  } else next.add(t)
                  return next
                })
              }
            >
              {terms.has(t) && <Check />}
              {name}
            </button>
          ))}
        </div>
      </form>

      <DownloadList downloads={downloads} refresh={refreshDownloads} />

      {error && <div className="warning">{error}</div>}
      {partial && !error && (
        <div className="warning">Some Hugging Face queries did not answer. Results may be incomplete.</div>
      )}
      <div className="hub-count">
        {loading && !models.length ? 'Searching Hugging Face…' : `${models.length.toLocaleString()} models${cursor ? '+' : ''}`}
      </div>
      <div className="hub-grid">
        {models.map((m) => (
          <button key={m.id} className="panel hub-card" onClick={() => setOpen(m.id)}>
            <span className="hub-name">
              <small>{m.author}</small>
              {m.id.slice(m.author.length + 1)}
              {m.gated && <Lock aria-label="Gated" />}
            </span>
            <span className="hub-badges">
              {m.kind && <b>{kindName[m.kind] ?? m.kind}</b>}
              {m.formats.map((f) => (
                <i key={f}>{f}</i>
              ))}
            </span>
            <span className="hub-meta">
              <span title="Downloads"><ArrowDownToLine />{short(m.downloads)}</span>
              <span title="Likes"><Heart />{short(m.likes)}</span>
              <span>{ago(m.updated)}</span>
              <em>{m.matched.join(' · ')}</em>
            </span>
          </button>
        ))}
      </div>
      {cursor && (
        <button className="btn hub-more" disabled={loading} onClick={() => run(true)}>
          {loading ? 'Loading…' : 'Load more'}
        </button>
      )}
      {open && (
        <Modal title={open} close={() => setOpen(undefined)} wide>
          <ModelDetail repo={open} downloads={downloads} queued={refreshDownloads} />
        </Modal>
      )}
    </div>
  )
}

function ModelDetail({ repo, downloads, queued }: { repo: string; downloads?: Downloads; queued: () => void }) {
  const [info, setInfo] = useState<Detail>()
  const [error, setError] = useState('')
  const [picked, pick] = useState<Set<string>>(new Set())
  const [filter, setFilter] = useState('')
  const [busy, setBusy] = useState(false)
  const [notice, setNotice] = useState('')

  useEffect(() => {
    request<Detail>('hub/model/' + repo).then(setInfo, (e) => setError((e as Error).message))
  }, [repo])

  const shown = useMemo(
    () => (info?.files ?? []).filter((f) => f.name.toLowerCase().includes(filter.toLowerCase())),
    [info, filter],
  )
  if (error) return <div className="modal-body"><div className="warning">{error}</div></div>
  if (!info) return <div className="modal-body hub-loading">Loading repo files…</div>

  const total = info.files.filter((f) => picked.has(f.name)).reduce((s, f) => s + f.size, 0)
  const toggle = (name: string) =>
    pick((prev) => {
      const next = new Set(prev)
      if (next.has(name)) next.delete(name)
      else next.add(name)
      return next
    })
  const weights = /\.(gguf|safetensors|bin|pt|pth|ckpt|onnx|npz)$/i
  const essentials = info.files.filter((f) => !weights.test(f.name)).map((f) => f.name)
  const blocked = info.gated && !downloads?.token

  async function download() {
    setBusy(true)
    setError('')
    try {
      await request('hub/downloads', 'POST', { repo: info!.id, files: [...picked] })
      setNotice(`Queued ${picked.size} file${picked.size > 1 ? 's' : ''} · ${bytes(total)}`)
      pick(new Set())
      queued()
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="modal-body hub-detail">
      <dl className="hub-facts">
        <dt>Type</dt><dd>{(info.kind && kindName[info.kind]) || info.kind || 'Unspecified'}</dd>
        <dt>Architecture</dt><dd>{info.architecture || '—'}</dd>
        <dt>Base model</dt><dd>{info.base || '—'}</dd>
        <dt>License</dt><dd>{info.license || 'Not stated'}</dd>
        <dt>Repo size</dt><dd>{bytes(info.size)} · {info.files.length} files</dd>
        <dt>Matches</dt><dd>{info.matched.join(', ') || '—'}</dd>
      </dl>
      <p className={'hub-fit' + (info.training ? ' ok' : '')}>
        <Sparkles />
        {info.training
          ? 'Contains the exact Qwen3 8B GGUF SwarmLab pins. After download it is linked into data/base, so Models and Training can use it.'
          : 'Download only. SwarmLab’s Models and Training tabs currently train the pinned Qwen3 8B GGUF. Files land in the hub folder for other tools or a future trainer.'}
      </p>
      {info.gated && (
        <p className="hub-fit">
          <Lock />
          Gated repo. Accept its terms on huggingface.co, then start SwarmLab with HF_TOKEN set.
          {downloads?.token ? ' A token is configured.' : ' No token is configured.'}
        </p>
      )}
      <div className="hub-file-tools">
        <input value={filter} onChange={(e) => setFilter(e.target.value)} placeholder="Filter files, e.g. Q4_K_M" aria-label="Filter files" />
        <button type="button" className="text-btn" onClick={() => pick(new Set([...picked, ...essentials]))}>
          Add configs and docs
        </button>
        <button type="button" className="text-btn" onClick={() => pick(new Set([...picked, ...shown.map((f) => f.name)]))}>
          Select shown
        </button>
        <button type="button" className="text-btn" onClick={() => pick(new Set())}>Clear</button>
      </div>
      <ul className="hub-files">
        {shown.map((f) => (
          <li key={f.name}>
            <label>
              <input type="checkbox" checked={picked.has(f.name)} onChange={() => toggle(f.name)} />
              <span>{f.name}</span>
              {f.training && <b>SwarmLab base</b>}
              <small>{bytes(f.size)}</small>
            </label>
          </li>
        ))}
        {!shown.length && <li className="hub-empty">No files match.</li>}
      </ul>
      {error && <div className="warning">{error}</div>}
      {notice && <div className="hub-notice"><Check />{notice}</div>}
      <div className="hub-detail-actions">
        <a className="btn" href={info.url} target="_blank" rel="noreferrer">
          <ExternalLink />Model card
        </a>
        <button className="btn primary" disabled={!picked.size || busy || blocked} onClick={download}>
          <Download />
          Download {picked.size ? `${picked.size} · ${bytes(total)}` : 'selected'}
        </button>
      </div>
      {downloads && (
        <div className="hub-disk"><HardDrive />{bytes(downloads.free)} free · saves to {downloads.folder}</div>
      )}
    </div>
  )
}

function DownloadList({ downloads, refresh }: { downloads?: Downloads; refresh: () => void }) {
  const [error, setError] = useState('')
  const jobs = downloads?.jobs.filter((j) => j.status !== 'cancelled') ?? []
  if (!jobs.length) return null
  const act = async (id: number, action: string) => {
    setError('')
    try {
      await request(`hub/downloads/${id}/${action}`, 'POST')
      refresh()
    } catch (e) {
      setError((e as Error).message)
    }
  }
  return (
    <section className="panel hub-downloads">
      <div className="panel-head">
        <h2><Download />Downloads</h2>
        <span className="hub-disk"><HardDrive />{bytes(downloads!.free)} free</span>
      </div>
      {error && <div className="warning">{error}</div>}
      <ul>
        {jobs.slice(0, 8).map((j) => {
          const pct = j.total ? Math.min(100, (100 * j.done) / j.total) : 0
          const running = ['queued', 'downloading', 'verifying'].includes(j.status)
          return (
            <li key={j.id} data-status={j.status}>
              <div className="hub-job-head">
                <strong>{j.repo}</strong>
                <span>
                  {j.status === 'downloading' && j.speed ? bytes(j.speed) + '/s · ' : ''}
                  {j.status} · {bytes(j.done)} of {bytes(j.total)}
                </span>
              </div>
              <div className="hub-bar"><i style={{ width: pct + '%' }} /></div>
              <div className="hub-job-foot">
                <small>
                  {j.error ||
                    (j.status === 'done'
                      ? j.folder + (j.training ? ' · linked into data/base for Training' : '')
                      : j.current || `${j.files.length} file${j.files.length > 1 ? 's' : ''}`)}
                </small>
                <span>
                  {running && (
                    <button className="icon" title="Pause" aria-label="Pause download" onClick={() => act(j.id, 'pause')}><Pause /></button>
                  )}
                  {(j.status === 'paused' || j.status === 'failed') && (
                    <button className="icon" title="Resume" aria-label="Resume download" onClick={() => act(j.id, 'resume')}><Play /></button>
                  )}
                  {j.status !== 'done' && (
                    <button className="icon" title="Cancel and delete partial files" aria-label="Cancel download" onClick={() => act(j.id, 'cancel')}><X /></button>
                  )}
                </span>
              </div>
            </li>
          )
        })}
      </ul>
    </section>
  )
}
