import { useEffect, useRef, useState } from 'react'
import {
  ArrowDown,
  ArrowUp,
  BrainCircuit,
  ChartNoAxesCombined,
  Check,
  Copy,
  Cpu,
  Database,
  Download,
  FileJson,
  Folder,
  Info,
  Pause,
  Play,
  Upload,
} from 'lucide-react'
import { fmt, pct, request } from './core'
import './chat-training.css'

type Evaluation = {
  epoch: number
  trainLoss: number | null
  validationLoss: number
  verdictAccuracy: number | null
  peerAccuracy: number | null
}

// A task the dataset does not contain has no accuracy.
const score = (v: number | null) => (v == null ? '—' : pct(v))

const labels = { flag: 'Flag', proceed: 'Proceed', pro: 'Pro', anti: 'Anti', neutral: 'Neutral' }
type LabelCounts = Record<keyof typeof labels, number>

export type ChatJob = {
  id: number
  name: string
  status: 'queued' | 'encoding' | 'training' | 'ready' | 'review' | 'failed' | 'paused'
  stage: string
  progress: number
  created: number
  updated: number
  device: string
  train: number
  validation: number
  excluded: number
  verdict: number
  peer: number
  tokens: number
  epoch: number
  history: Evaluation[]
  best: number | null
  error: string | null
  download: boolean
  inbox?: string
  labelCounts?: { train: LabelCounts; validation: LabelCounts }
  confusion?: Record<string, Record<string, number>>
}

type Props = { job: ChatJob | null; refresh: (id?: number) => void; inbox?: string }

const modelName = 'huihui_ai/qwen3-abliterated:8b-v2'
const label = (status: ChatJob['status']) =>
  status === 'ready' ? 'Exported' : status === 'review' ? 'Needs review' : status
const loss = (value: number | null) => (value == null ? '—' : value.toFixed(3))

function DatasetDrop({ job, refresh, inbox }: Props) {
  const input = useRef<HTMLInputElement>(null)
  const [dragging, setDragging] = useState(false)
  const [sending, setSending] = useState(false)
  const [error, setError] = useState('')
  const [feedback, setFeedback] = useState('')
  const path = job?.inbox || inbox
  useEffect(() => {
    if (!feedback) return
    const timer = window.setTimeout(() => setFeedback(''), 2400)
    return () => clearTimeout(timer)
  }, [feedback])

  async function upload(files: FileList | null) {
    if (!files?.length || sending) return
    if (files.length !== 1 || !/\.jsonl$/i.test(files[0].name)) {
      setError('Choose one .jsonl file.')
      return
    }
    const file = files[0]
    if (!file.size || file.size > 32_000_000) {
      setError('Choose a nonempty JSONL file up to 32 MB.')
      return
    }
    setSending(true)
    setError('')
    try {
      const response = await fetch('/api/chat?name=' + encodeURIComponent(file.name), {
        method: 'POST',
        headers: { 'X-SwarmLab': '1', 'Content-Type': 'application/octet-stream' },
        body: file,
      })
      if (!response.ok) {
        const { detail } = await response.json().catch(() => ({}))
        throw new Error(
          typeof detail === 'string' ? detail : 'Could not read this file. Check the chat format.',
        )
      }
      const result = await response.json()
      refresh(result.id)
    } catch (e) {
      setError(
        e instanceof TypeError
          ? 'Could not reach SwarmLab. Check that its window is still open, then try again.'
          : (e as Error).message,
      )
    } finally {
      setSending(false)
    }
  }

  async function copyPath() {
    try {
      await navigator.clipboard.writeText(path!)
      setFeedback('Copied')
    } catch {
      setFeedback('Select the path to copy it.')
    }
  }

  return (
    <section className="panel chat-intake">
      <div className="panel-head">
        <h2>
          <FileJson />
          {job ? 'Train on another dataset' : 'Add a swarm dataset'}
        </h2>
        <span>JSONL · 32 MB max</span>
      </div>
      <input
        hidden
        type="file"
        accept=".jsonl"
        aria-label="Choose a swarm training dataset"
        ref={input}
        onChange={(e) => {
          void upload(e.target.files)
          e.target.value = ''
        }}
      />
      <button
        className={'chat-drop' + (dragging ? ' dragging' : '')}
        disabled={sending}
        onDragOver={(e) => {
          e.preventDefault()
          e.dataTransfer.dropEffect = 'copy'
          setDragging(true)
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault()
          setDragging(false)
          void upload(e.dataTransfer.files)
        }}
        onClick={() => input.current?.click()}
      >
        <span className="upload-symbol">
          <Upload />
        </span>
        <span>
          <strong>
            {sending ? (
              'Reading dataset…'
            ) : dragging ? (
              'Release to start training'
            ) : (
              <>
                Drop a .jsonl file here or <em>browse files</em>
              </>
            )}
          </strong>
          <span>
            Qwen3 training starts automatically. Only swarm verdicts and peer posts are selected.
          </span>
        </span>
      </button>
      {error && (
        <div className="chat-error" role="alert">
          {error}
        </div>
      )}
      {path && (
        <div className="chat-folder">
          <Folder />
          <span>Watched inbox</span>
          <code>{path}</code>
          <button
            className="icon"
            title="Copy inbox path"
            aria-label="Copy inbox path"
            onClick={copyPath}
          >
            {feedback === 'Copied' ? <Check /> : <Copy />}
          </button>
          <span role="status">{feedback}</span>
        </div>
      )}
    </section>
  )
}

function TrainingProgress({ job, refresh }: { job: ChatJob; refresh: () => void }) {
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const resumable = job.status === 'paused' || job.status === 'failed'
  const active = ['queued', 'encoding', 'training'].includes(job.status)
  const progress = Math.min(1, Math.max(0, job.progress))
  const endpoint = '/api/chat/' + job.id
  const device = job.device?.replace(/^cuda:/, 'CUDA ').replace(/^cpu$/, 'CPU')
  async function toggle() {
    setBusy(true)
    setError('')
    try {
      await request('chat/' + job.id + (resumable ? '/resume' : '/pause'), 'POST')
      refresh()
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }
  return (
    <section className={'panel chat-progress ' + job.status}>
      <div className="chat-top">
        <span className="upload-symbol">
          <BrainCircuit />
        </span>
        <div className="chat-title">
          <div>
            <h2 title={modelName}>Qwen3 8B · Chat LoRA</h2>
            <span className={'status ' + (active ? 'training' : job.status)} role="status">
              <i className="dot" />
              {label(job.status)}
            </span>
          </div>
          <div className="chat-meta">
            <span>
              <FileJson />
              {job.name}
            </span>
            {device && (
              <span>
                <Cpu />
                {device}
              </span>
            )}
            {job.tokens > 0 && <span>{fmt(job.tokens)} tokens</span>}
            {job.epoch > 0 && (
              <span>
                {job.epoch} {job.epoch === 1 ? 'epoch' : 'epochs'} complete
              </span>
            )}
          </div>
        </div>
        <div className="chat-actions">
          <a className="btn" href={endpoint + '/report'} download>
            <Download />
            Report
          </a>
          {(active || resumable) && (
            <button className={'btn' + (resumable ? ' primary' : '')} disabled={busy} onClick={toggle}>
              {resumable ? (
                <>
                  <Play />
                  Resume
                </>
              ) : (
                <>
                  <Pause />
                  Pause
                </>
              )}
            </button>
          )}
          {job.download && (
            <a className="btn primary" href={endpoint + '/adapter'} download>
              <Download />
              Download adapter
            </a>
          )}
        </div>
      </div>
      <div className="chat-stage">
        <span>{job.stage}</span>
        <b>{pct(progress)}</b>
      </div>
      <div
        className="chat-track"
        role="progressbar"
        aria-label="Job progress"
        aria-valuenow={Number((progress * 100).toFixed(1))}
      >
        <i style={{ width: progress * 100 + '%' }} />
      </div>
      {(error || job.error) && (
        <div className="chat-error" role="alert">
          {error || job.error}
        </div>
      )}
    </section>
  )
}

function Selection({ job }: { job: ChatJob }) {
  const selected = job.verdict + job.peer
  const counts = job.labelCounts
  return (
    <section className="panel chat-selection">
      <div className="panel-head">
        <h2>
          <Database />
          Dataset
        </h2>
        {job.train > 0 && (
          <a className="text-btn" href={'/api/chat/' + job.id + '/dataset'} download>
            <Download />
            Selected JSONL
          </a>
        )}
      </div>
      {selected ? (
        <>
          <div className="chat-composition">
            <div
              className="chat-donut"
              style={{
                background:
                  'conic-gradient(var(--blue) ' + (100 * job.verdict) / selected + '%, #b196ff 0)',
              }}
            >
              <span>
                <strong>{fmt(selected)}</strong>selected
              </span>
            </div>
            <div className="chat-legend">
              <div>
                <i className="dot" />
                Round verdicts <b>{fmt(job.verdict)}</b>
              </div>
              <div>
                <i className="dot" />
                Peer posts <b>{fmt(job.peer)}</b>
              </div>
              <div>
                Excluded <b>{fmt(job.excluded)}</b>
              </div>
            </div>
          </div>
          <div className="chat-split">
            <span>
              Training <strong>{fmt(job.train)}</strong>
            </span>
            <span>
              Validation <strong>{fmt(job.validation)}</strong>
            </span>
          </div>
          {counts && (
            <details className="chat-label-counts" open={!!job.confusion}>
              <summary>
                {job.confusion ? 'Validation matches by label' : 'Label counts by split'}
              </summary>
              <table aria-label="Label counts">
                <thead>
                  <tr>
                    <th>Label</th>
                    <th>Training</th>
                    <th>Validation</th>
                    {job.confusion && <th>Matched</th>}
                  </tr>
                </thead>
                <tbody>
                  {(Object.keys(labels) as (keyof LabelCounts)[]).map((key) => (
                    <tr key={key}>
                      <td>{labels[key]}</td>
                      <td>{fmt(counts.train[key])}</td>
                      <td>{fmt(counts.validation[key])}</td>
                      {job.confusion && (
                        <td>{job.confusion[key] ? fmt(job.confusion[key][key]) : '—'}</td>
                      )}
                    </tr>
                  ))}
                </tbody>
              </table>
            </details>
          )}
          <div className="chat-quality">
            <Info />
            <span>
              Verdicts can disagree with their notes. SwarmLab keeps the original labels and answers.
            </span>
          </div>
        </>
      ) : (
        <p>Counts will appear after the swarm records are selected.</p>
      )}
    </section>
  )
}

function Change({ value, lowerBetter = false }: { value: number; lowerBetter?: boolean }) {
  const amount = lowerBetter ? Math.abs(value).toFixed(3) : (100 * Math.abs(value)).toFixed(1)
  if (Number(amount) === 0) return <small>Matches baseline</small>
  const Icon = value > 0 ? ArrowUp : ArrowDown
  return (
    <small title={lowerBetter ? 'Change from baseline loss' : 'Percentage points from baseline'}>
      <b className={value < 0 === lowerBetter ? 'green' : 'chat-decline'}>
        <Icon />
        {amount}
        {!lowerBetter && ' pp'}
      </b>{' '}
      vs baseline
    </small>
  )
}

function Results({ job }: { job: ChatJob }) {
  const baseline = job.history.find((row) => row.epoch === 0)
  const best = job.history.find((row) => row.epoch === job.best)
  const current = (job.download && best) || job.history.at(-1)
  const compare = baseline && current?.epoch !== 0 ? baseline : null
  return (
    <section className="panel chat-results">
      <div className="panel-head">
        <h2>
          <ChartNoAxesCombined />
          Validation
        </h2>
        <span>
          {current &&
            (current.epoch === 0
              ? 'Baseline'
              : (job.download && best ? 'Best epoch ' : 'Epoch ') + current.epoch)}
        </span>
      </div>
      {current ? (
        <>
          <div className="chat-scores">
            <span>
              Loss<strong>{loss(current.validationLoss)}</strong>
              {compare && <Change lowerBetter value={current.validationLoss - compare.validationLoss} />}
            </span>
            <span>
              Verdict match<strong>{score(current.verdictAccuracy)}</strong>
              {compare && current.verdictAccuracy != null && compare.verdictAccuracy != null && (
                <Change value={current.verdictAccuracy - compare.verdictAccuracy} />
              )}
            </span>
            <span>
              Peer match<strong>{score(current.peerAccuracy)}</strong>
              {compare && current.peerAccuracy != null && compare.peerAccuracy != null && (
                <Change value={current.peerAccuracy - compare.peerAccuracy} />
              )}
            </span>
          </div>
          <div className="table-scroll">
            <table aria-label="Evaluation history">
              <thead>
                <tr>
                  <th>Epoch</th>
                  <th>Train loss</th>
                  <th>Val. loss</th>
                  <th>Verdicts</th>
                  <th>Peer posts</th>
                </tr>
              </thead>
              <tbody>
                {[...job.history].reverse().map((row) => (
                  <tr key={row.epoch} className={best === row ? 'chat-best' : ''}>
                    <td>
                      {row.epoch || 'Baseline'}
                      {best === row && <small>Best</small>}
                    </td>
                    <td>{loss(row.trainLoss)}</td>
                    <td>{loss(row.validationLoss)}</td>
                    <td>{score(row.verdictAccuracy)}</td>
                    <td>{score(row.peerAccuracy)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      ) : (
        <div className="chat-awaiting">
          <ChartNoAxesCombined />
          <strong>No validation results yet</strong>
          <span>
            The first evaluation sets a baseline. The adapter with the lowest validation loss is kept if
            it improves on the baseline.
          </span>
        </div>
      )}
      <p>
        Match rates show how often Qwen chose the supplied label from fixed options on held-out examples.
        SwarmLab exports the checkpoint with the lowest loss on those same examples.
      </p>
    </section>
  )
}

export function ChatTraining({ job, refresh, inbox }: Props) {
  return (
    <div className="chat-training">
      {job && (
        <>
          <TrainingProgress key={job.id} job={job} refresh={refresh} />
          <Results job={job} />
          <Selection job={job} />
        </>
      )}
      {(!job || ['failed', 'ready', 'review'].includes(job.status)) && (
        <DatasetDrop job={job} inbox={inbox} refresh={refresh} />
      )}
    </div>
  )
}
