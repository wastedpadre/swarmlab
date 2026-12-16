import { useEffect, useRef, useState, type FormEvent, type ReactNode } from 'react'
import {
  ArrowUpRight,
  Box,
  Check,
  ChevronRight,
  Copy,
  Download,
  FileBox,
  Folder,
  FolderCheck,
  Inbox,
  ListOrdered,
  Target,
  Upload,
  X,
} from 'lucide-react'
import { date, fmt, pct, request, runName, time } from './core'
import './models.css'

type Goal = { threshold: number; consecutive: number; trials: number }
type Job = {
  id: number
  name: string
  status:
    | 'queued'
    | 'preparing'
    | 'testing'
    | 'training'
    | 'ready'
    | 'rejected'
    | 'failed'
    | 'paused'
    | 'exporting'
  run: number | null
  created: number
  error: string | null
  output: string | null
  progress: string | null
  success: number | null
  step: number
  streak: number
  threshold: number
  consecutive: number
}

export type Models = {
  inbox: string
  ready: string
  error: string | null
  settings: Goal
  jobs: Job[]
}

type ModelProps = {
  models: Models
  refresh: () => void
  onView: (rid: number) => void
}

const QWEN_TAG = 'huihui_ai/qwen3-abliterated:8b-v2'
const GGUF_BYTES = 5_027_779_392
type Submission = { id: number; duplicate: boolean }

// Send the File directly so the browser never needs a multi-gigabyte JS buffer.
function sendBase(file: File, progress: (message: string) => void) {
  return new Promise<Submission>((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    xhr.open('POST', '/api/models/gguf?name=' + encodeURIComponent(file.name))
    xhr.responseType = 'json'
    xhr.setRequestHeader('X-SwarmLab', '1')
    xhr.setRequestHeader('Content-Type', 'application/octet-stream')
    xhr.upload.onprogress = (e) => {
      const percent = Math.floor((100 * e.loaded) / GGUF_BYTES)
      progress(percent < 100 ? 'Uploading Qwen GGUF · ' + percent + '%' : 'Verifying GGUF…')
    }
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300 && xhr.response?.id != null) resolve(xhr.response)
      else
        reject(
          new Error(
            typeof xhr.response?.detail === 'string'
              ? xhr.response.detail
              : 'Could not verify this GGUF.',
          ),
        )
    }
    xhr.onerror = xhr.onabort = () =>
      reject(new Error('GGUF upload interrupted. Try again or copy the file to the watched inbox.'))
    xhr.send(file)
  })
}

async function upload(file: File, progress: (message: string) => void): Promise<Submission> {
  if (/\.gguf$/i.test(file.name)) {
    if (file.size !== GGUF_BYTES)
      throw new Error('Expected the exact ' + QWEN_TAG + ' GGUF (' + fmt(GGUF_BYTES) + ' bytes).')
    return sendBase(file, progress)
  }
  if (/\.jsonl$/i.test(file.name)) {
    throw new Error('Chat datasets go in the "Train on another dataset" box, not the model drop.')
  }
  if (!/\.(pt|pth|safetensors|ollama)$/i.test(file.name)) {
    throw new Error('Choose .pt, .pth, .safetensors, .ollama or the matching .gguf file.')
  }
  if (file.size > 4 * 1024 * 1024) throw new Error('This file exceeds the 4 MiB limit.')
  if (!file.size) throw new Error('This file is empty.')
  const res = await fetch('/api/models?name=' + encodeURIComponent(file.name), {
    method: 'POST',
    headers: { 'X-SwarmLab': '1', 'Content-Type': 'application/octet-stream' },
    body: file,
  })
  if (!res.ok) {
    const { detail } = await res.json().catch(() => ({}))
    throw new Error(typeof detail === 'string' ? detail : 'Could not add this file. Try again.')
  }
  return res.json()
}

function ModelDrop({
  refresh,
  children,
  compact = false,
}: Pick<ModelProps, 'refresh'> & { children?: ReactNode; compact?: boolean }) {
  const input = useRef<HTMLInputElement>(null)
  const [drag, setDrag] = useState(false)
  const [progress, setProgress] = useState('')
  const [notice, setNotice] = useState('')
  const [errors, setErrors] = useState<string[]>([])

  async function add(files: File[]) {
    if (!files.length || progress) return
    setNotice('')
    setErrors([])
    let added = 0
    let duplicates = 0
    const problems: string[] = []
    for (const [i, file] of files.entries()) {
      setProgress('Adding model ' + (i + 1) + ' of ' + files.length + '…')
      try {
        const { duplicate } = await upload(file, setProgress)
        if (duplicate) duplicates++
        else added++
      } catch (e) {
        problems.push(file.name + ' — ' + (e as Error).message)
      }
    }
    refresh()
    setProgress('')
    setErrors(problems)
    const summary = []
    if (added) summary.push(added === 1 ? '1 model added' : added + ' models added')
    if (duplicates)
      summary.push(duplicates === 1 ? '1 duplicate skipped' : duplicates + ' duplicates skipped')
    setNotice(summary.join(' · '))
  }

  function addTag(text: string) {
    if (progress) return
    if (text.trim() !== QWEN_TAG) {
      setNotice('')
      setErrors(['Only this Ollama tag is supported — ' + QWEN_TAG])
      return
    }
    void add([new File([QWEN_TAG], 'qwen3-8b-v2.ollama', { type: 'text/plain' })])
  }

  return (
    <div
      className={'model-drop' + (compact ? ' compact' : '') + (drag ? ' dragging' : '')}
      role="group"
      tabIndex={0}
      aria-label="Drop model files or paste the Qwen3 8B tag"
      onPaste={(e) => {
        e.preventDefault()
        addTag(e.clipboardData.getData('text/plain'))
      }}
      onDragOver={(e) => {
        e.preventDefault()
        e.dataTransfer.dropEffect = progress ? 'none' : 'copy'
        if (!progress) setDrag(true)
      }}
      onDragLeave={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setDrag(false)
      }}
      onDrop={(e) => {
        e.preventDefault()
        setDrag(false)
        if (e.dataTransfer.files.length) void add(Array.from(e.dataTransfer.files))
        else addTag(e.dataTransfer.getData('text/plain'))
      }}
    >
      <input
        type="file"
        accept=".pt,.pth,.safetensors,.ollama,.gguf"
        multiple
        ref={input}
        hidden
        aria-label="Choose model files"
        onChange={(e) => {
          void add(Array.from(e.target.files ?? []))
          e.target.value = ''
        }}
      />
      <button className="model-browse" onClick={() => input.current?.click()} disabled={!!progress}>
        <span className="upload-symbol">
          <Upload />
        </span>
        <span>
          <strong>
            {progress ||
              (drag ? (
                'Release to start testing'
              ) : (
                <>
                  Drop a model here or <em>browse files</em>
                </>
              ))}
          </strong>
          <span>Qwen3 8B .gguf or tag · .pt, .pth, .safetensors, .ollama</span>
        </span>
      </button>
      {children}
      {(notice || errors.length > 0) && (
        <div role="status" className="model-notice">
          <div>
            {notice && <span>{notice}</span>}
            {errors.map((msg, i) => (
              <div className="model-error" key={i}>
                {msg}
              </div>
            ))}
          </div>
          <button
            className="icon"
            aria-label="Dismiss upload message"
            onClick={() => {
              setNotice('')
              setErrors([])
            }}
          >
            <X />
          </button>
        </div>
      )}
    </div>
  )
}

function Watching({ models }: Pick<ModelProps, 'models'>) {
  return (
    <span
      className={'watch-state' + (models.error ? ' issue' : '')}
      title={models.error || models.inbox}
    >
      <i className="dot" />
      {models.error ? 'Check inbox' : 'Watching inbox'}
    </span>
  )
}

export function ModelBar({ models, onOpen, onView, refresh }: ModelProps & { onOpen: () => void }) {
  const active = models.jobs.find((j) =>
    ['preparing', 'testing', 'training', 'exporting'].includes(j.status),
  )
  const latest = models.jobs[0]
  const featured =
    active ?? (latest && ['rejected', 'failed', 'paused'].includes(latest.status) ? latest : undefined)
  const queued = models.jobs.filter((j) => j.status === 'queued').length
  const ready = models.jobs.filter((j) => j.status === 'ready').length
  return (
    <div className="model-bar">
      <ModelDrop refresh={refresh} compact>
        <div className="model-shortcuts">
          {featured ? (
            <button
              className={'active-model ' + featured.status}
              title={featured.error || featured.progress || featured.name}
              onClick={() => {
                if (featured.run != null) onView(featured.run)
                else onOpen()
              }}
            >
              <span className="dot" />
              <span>
                {featured.status} · {featured.name}
              </span>
              <ArrowUpRight />
            </button>
          ) : (
            <Watching models={models} />
          )}
          <button onClick={onOpen} className="model-open">
            Qwen3 &amp; queue
            {queued ? <span>{queued} waiting</span> : ready > 0 && <span>{ready} ready</span>}
            <ChevronRight />
          </button>
        </div>
      </ModelDrop>
    </div>
  )
}

function Qwen({ refresh, models }: Pick<ModelProps, 'refresh' | 'models'>) {
  const [busy, setBusy] = useState(false)
  const [added, setAdded] = useState<Submission>()
  const [error, setError] = useState('')
  const current = added
    ? models.jobs.find((job) => job.id === added.id)
    : models.jobs.find((job) => /\.(ollama|gguf)$/i.test(job.name) && job.status !== 'rejected')
  async function enqueue() {
    setBusy(true)
    setAdded(undefined)
    setError('')
    try {
      const job = await request<Submission>('models/qwen', 'POST')
      setAdded(job)
      refresh()
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }
  return (
    <section className="panel model-qwen">
      <span className="upload-symbol">
        <Box />
      </span>
      <div>
        <h2>Qwen3 8B · LoRA for flight control</h2>
        <code>{QWEN_TAG}</code>
        <p>
          SwarmLab uses a local copy when available or downloads about 5 GB. You can also drop the exact
          5.03 GB GGUF below for verification.
        </p>
        {current && (
          <div className="qwen-progress">
            <button
              className="text-btn"
              onClick={() =>
                document.getElementById('model-job-' + current.id)?.scrollIntoView({ block: 'center' })
              }
            >
              {added?.duplicate ? 'Existing job' : 'Job'} #{current.id}
              <ChevronRight />
            </button>
            <span className={current.error ? 'model-error' : current.status === 'ready' ? 'green' : ''}>
              {current.error || current.progress || current.status}
            </span>
          </div>
        )}
      </div>
      <div className="qwen-submit">
        <button className="btn primary" onClick={enqueue} disabled={busy}>
          <ListOrdered />
          {busy ? 'Adding…' : 'Queue Qwen3 8B'}
        </button>
        {added && !current && <span role="status">Loading job #{added.id}…</span>}
      </div>
      {error && (
        <div role="alert" className="model-error">
          {error}
        </div>
      )}
    </section>
  )
}

function ModelFolder({ path, label, ready = false }: { path: string; label: string; ready?: boolean }) {
  const [feedback, setFeedback] = useState('')
  useEffect(() => {
    if (!feedback) return
    const id = window.setTimeout(() => setFeedback(''), 3000)
    return () => window.clearTimeout(id)
  }, [feedback])
  async function copy() {
    try {
      await navigator.clipboard.writeText(path)
      setFeedback('Copied')
    } catch {
      setFeedback('Select the path to copy it.')
    }
  }
  return (
    <div className="model-folder">
      {ready ? <FolderCheck /> : <Folder />}
      <div>
        <strong>{label}</strong>
        {feedback && <span role="status">{feedback}</span>}
        <code>{path}</code>
      </div>
      <button
        className="icon"
        title={'Copy ' + label.toLowerCase() + ' path'}
        aria-label={'Copy ' + label.toLowerCase() + ' path'}
        onClick={copy}
      >
        {feedback === 'Copied' ? <Check /> : <Copy />}
      </button>
    </div>
  )
}

function Readiness({ models, refresh }: Pick<ModelProps, 'models' | 'refresh'>) {
  const [busy, setBusy] = useState(false)
  const [saved, setSaved] = useState(false)
  const [error, setError] = useState('')
  const goal = models.settings

  async function save(e: FormEvent<HTMLFormElement>) {
    e.preventDefault()
    const form = new FormData(e.currentTarget)
    const settings: Goal = {
      threshold: Number(form.get('threshold')),
      consecutive: Number(form.get('consecutive')),
      trials: Number(form.get('trials')),
    }
    setBusy(true)
    setError('')
    setSaved(false)
    try {
      await request('models/settings', 'POST', settings)
      refresh()
      setSaved(true)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <form
      className="panel model-settings"
      onSubmit={save}
      onChange={() => {
        setSaved(false)
        setError('')
      }}
    >
      <h2>
        <Target />
        Readiness criteria
      </h2>
      <p>
        Every test uses fresh flights. If the team falls short, SwarmLab trains the model and tests again
        until it passes consistently.
      </p>
      <fieldset
        className="form-grid"
        disabled={busy}
        key={[goal.threshold, goal.consecutive, goal.trials].join('/')}
      >
        <label>
          Required success (%)
          <input
            type="number"
            required
            min={1}
            max={100}
            name="threshold"
            defaultValue={goal.threshold}
          />
        </label>
        <label>
          Consecutive passes
          <input
            type="number"
            required
            min={1}
            max={30}
            name="consecutive"
            defaultValue={goal.consecutive}
          />
        </label>
        <label>
          Trials per test
          <select name="trials" defaultValue={goal.trials}>
            {[128, 256, 512, 1024].map((n) => (
              <option key={n} value={n}>
                {fmt(n)}
              </option>
            ))}
          </select>
        </label>
      </fieldset>
      {error && (
        <div role="alert" className="model-error">
          {error}
        </div>
      )}
      <div className="model-save">
        <span role="status">
          {saved ? (
            <span className="green">
              <Check /> Saved for new models
            </span>
          ) : (
            'Applies to new models.'
          )}
        </span>
        <button className="btn" disabled={busy}>
          {busy ? 'Saving…' : 'Save settings'}
        </button>
      </div>
    </form>
  )
}

function ModelJob({ job, onView }: { job: Job; onView: ModelProps['onView'] }) {
  const ready = job.status === 'ready'
  const invalid = job.status === 'failed' || job.status === 'rejected'
  const status = invalid
    ? 'failed'
    : ['testing', 'exporting', 'preparing'].includes(job.status)
      ? 'training'
      : job.status
  return (
    <li className="model-job" id={'model-job-' + job.id}>
      <div className="model-name">
        <FileBox />
        <div>
          <strong>{job.name}</strong>
          <small>
            #{job.id} · {date(job.created)} · {time(job.created)}
          </small>
        </div>
      </div>
      <span className={'status ' + status}>
        <i className="dot" />
        {job.status}
      </span>
      <div className="model-result">
        <strong>{job.success === null ? '—' : pct(job.success)}</strong>
        <small>{job.threshold}% goal</small>
      </div>
      <div className="model-result">
        <strong>
          {job.streak} / {job.consecutive} passes
        </strong>
        <small>{ready && job.step === 0 ? 'No training needed' : fmt(job.step) + ' updates'}</small>
      </div>
      <div className="model-actions">
        {job.run != null && (
          <button className="text-btn" onClick={() => onView(job.run!)}>
            {runName(job.run)}
            <ArrowUpRight />
          </button>
        )}
        {ready && (
          <a
            className="btn"
            href={'/api/models/' + job.id + '/ready'}
            title={job.output ?? 'Download model'}
            download
          >
            <Download />
            Download
          </a>
        )}
      </div>
      {job.error ? (
        <div className="model-error">{job.error}</div>
      ) : (
        job.progress && <div className="model-progress">{job.progress}</div>
      )}
    </li>
  )
}

export function ModelCenter({ models, onView, refresh }: ModelProps) {
  return (
    <div className="model-center">
      {models.error && (
        <div className="warning" role="alert">
          {models.error}
        </div>
      )}
      <Qwen refresh={refresh} models={models} />
      <section className="panel model-inbox">
        <div className="panel-head">
          <h2>
            <Inbox />
            Model inbox
          </h2>
          <Watching models={models} />
        </div>
        <ModelDrop refresh={refresh} />
        <p>
          Drop or paste the tag above to start testing. Trusted SwarmLab weights and .ollama text files
          can be up to 4 MiB each. Originals stay intact.
        </p>
        <ModelFolder path={models.inbox} label="Watched inbox" />
        <ModelFolder path={models.ready} label="Ready models" ready />
      </section>
      <Readiness models={models} refresh={refresh} />
      <section className="panel model-queue">
        <div className="panel-head">
          <h2>
            <ListOrdered />
            Model queue <span className="count">{models.jobs.length}</span>
          </h2>
          <span>{models.jobs.filter((j) => j.status === 'ready').length} ready</span>
        </div>
        {models.jobs.length > 0 ? (
          <ul>
            {models.jobs.map((job) => (
              <ModelJob key={job.id} job={job} onView={onView} />
            ))}
          </ul>
        ) : (
          <div className="model-empty">
            When you add a model, its test results and download will appear here.
          </div>
        )}
      </section>
    </div>
  )
}
