import { useEffect, useRef, useState, type ReactNode } from 'react'
import {
  Activity,
  ArrowRight,
  ArrowUpRight,
  BadgeCheck,
  ChevronLeft,
  ChevronRight,
  CircleCheck,
  CirclePause,
  CircleX,
  Cpu,
  Database,
  Download,
  Flag,
  Gauge,
  History,
  ListChecks,
  MemoryStick,
  Play,
  Radio,
  Save,
  Target,
  Thermometer,
  Timer,
  Users,
  X,
  Zap,
} from 'lucide-react'
import {
  agents,
  date,
  duration,
  fmt,
  gpu,
  pct,
  request,
  runName,
  short,
  time,
  type Activity as Event,
  type Config,
  type Point,
  type Run,
  type State,
  type Session,
} from './core'
import { Performance, Spark } from './Charts'

const icons = [
  ['0010100', '0111110', '1111111', '1011101', '1111111', '0100010', '1100011'],
  ['1000001', '0100010', '1111111', '1101011', '0111110', '0011100', '0110110'],
  ['0001000', '0111110', '1111111', '1011101', '1111111', '1011101', '0100010'],
  ['0100010', '1101011', '1111111', '1001001', '1111111', '0111110', '0010100'],
  ['0011100', '0111110', '1111111', '1101011', '1111111', '0110110', '0100010'],
  ['0001000', '1111111', '0111110', '1101011', '0111110', '1100011', '0010100'],
  ['1000001', '1111111', '0111110', '1011101', '1111111', '0101010', '1101011'],
  ['1001001', '1011101', '1111111', '0101010', '0111110', '1111111', '0100010'],
]

export function Avatar({ i }: { i: number }) {
  const { color } = agents[i]
  return (
    <span className="avatar" style={{ background: color + '14', borderColor: color + '2a', color }}>
      <svg viewBox="0 0 7 7" fill="currentColor" shapeRendering="crispEdges" aria-hidden>
        {icons[i].map((row, y) =>
          row.split('').map((s, x) => s === '1' && <rect key={x} x={x} y={y} width="1" height="1" />),
        )}
      </svg>
    </span>
  )
}

export function Status({ run }: { run: Run }) {
  return (
    <span className={'status ' + run.status}>
      <i className="dot" />
      {run.model && run.status === 'completed'
        ? 'Ready'
        : run.model && run.status === 'training' && (run.streak > 0 || run.seq === 0)
          ? 'Testing'
          : run.status}
    </span>
  )
}

export function Roster({
  state,
  onPick,
  focus,
  setFocus,
  all,
  showAll,
}: {
  state: State
  onPick: (i: number) => void
  focus?: number
  setFocus?: (i?: number) => void
  all?: boolean
  showAll?: () => void
}) {
  const { points, run } = state
  const p = run.latest,
    n = run.config.agents
  return (
    <section className={'panel roster' + (all ? ' full' : '')}>
      <div className="panel-head">
        <h2>
          <Users />
          Agent roster <span className="count">{n}</span>
        </h2>
        {!all && (
          <button onClick={showAll} className="text-btn">
            View all
            <ArrowUpRight />
          </button>
        )}
      </div>
      <div className="agent-row labels">
        <span>Agent</span>
        <span>Trend</span>
        <span>Reward</span>
        <span>Arrival</span>
        <span />
      </div>
      <div className="agent-list">
        {agents.slice(0, n).map(({ name, color }, i) => (
          <button
            key={name}
            className={'agent-row' + (focus === i ? ' focused' : '')}
            onClick={() => onPick(i)}
            onMouseEnter={() => setFocus?.(i)}
            onMouseLeave={() => setFocus?.(undefined)}
          >
            <span>
              <Avatar i={i} />
              {name}
            </span>
            <Spark data={points.map((pt) => pt.agents[i].success)} color={color} />
            <span>{p ? p.agents[i].reward.toFixed(3) : '—'}</span>
            <span>{p ? pct(p.agents[i].success) : '—'}</span>
            <ChevronRight />
          </button>
        ))}
      </div>
      <div className="roster-foot">
        <span>
          <Target size={16} />
          Team access
        </span>
        <b>
          {p ? fmt(Math.round(p.success * run.config.trials)) : '—'}{' '}
          <span>/ {fmt(run.config.trials)} trials</span>
        </b>
      </div>
    </section>
  )
}

export function Feed({ events, open }: { events: Event[]; open?: () => void }) {
  const kinds: Record<string, typeof Save> = {
    complete: CircleCheck,
    save: Save,
    eval: Activity,
    pass: BadgeCheck,
    error: CircleX,
    pause: CirclePause,
    start: Play,
    resume: Play,
  }
  return (
    <section className={'panel feed' + (!open ? ' full' : '')}>
      {open && (
        <div className="panel-head">
          <h2>
            <Radio />
            Run activity
          </h2>
          <button className="text-btn" onClick={open}>
            View log
            <ArrowUpRight />
          </button>
        </div>
      )}
      {events.slice(0, open ? 5 : 50).map(({ text, at, kind }, i) => {
        const Icon = kinds[kind] || Activity
        return (
          <div className={'event ' + kind} key={at + '-' + i}>
            <Icon />
            <span>{text}</span>
            <time>{time(at)}</time>
          </div>
        )
      })}
    </section>
  )
}

export function Modal({
  title,
  children,
  close,
  wide = false,
}: {
  title: string
  children: ReactNode
  close: () => void
  wide?: boolean
}) {
  const ref = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const el = ref.current!
    el.showModal()
    const previous = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    return () => {
      el.close()
      document.body.style.overflow = previous
    }
  }, [])
  return (
    <dialog
      ref={ref}
      aria-label={title}
      className={wide ? 'wide' : ''}
      onCancel={(e) => {
        e.preventDefault()
        close()
      }}
      onClick={(e) => {
        if (e.target === ref.current) close()
      }}
    >
      <div className="modal-content">
        <div className="modal-head">
          <h2>{title}</h2>
          <button className="icon" aria-label="Close dialog" onClick={close}>
            <X />
          </button>
        </div>
        {children}
      </div>
    </dialog>
  )
}

export function AgentDetails({ state, i }: { state: State; i: number }) {
  const a = state.run.latest?.agents[i],
    n = state.run.config.trials
  return (
    <div className="modal-body">
      <div className="identity">
        <Avatar i={i} />
        <div>
          <h3>{agents[i].name}</h3>Agent {String(i + 1).padStart(2, '0')} · Shared policy
        </div>
      </div>
      {a && (
        <div className="summary">
          <span>
            Reward<b>{a.reward.toFixed(4)}</b>
          </span>
          <span>
            Arrival rate<b>{pct(a.success)}</b>
          </span>
          <span>
            Arrivals
            <b>
              {Math.round(a.success * n)} / {n}
            </b>
          </span>
        </div>
      )}
      <Performance points={state.points} agent={i} />
      <p>
        Arrival measures how often {agents[i].name} reached HVT-01 within 32 steps. The team earns access
        only when every agent arrives.
      </p>
    </div>
  )
}

export function Compute({ state }: { state: Session }) {
  return (
    <div className="modal-body">
      {state.devices.map((d) => {
        const t = state.telemetry[d.id]
        const val = (key: string, unit: string) => (t?.[key] == null ? '—' : t[key] + unit)
        return (
          <div key={d.id} className="device">
            <div className="identity">
              <Cpu />
              <div>
                <h3>{d.name}</h3>
                {d.id === 'cpu' ? 'CPU' : 'CUDA · Compute capability ' + d.capability}
                {state.auto === d.id ? ' · Automatic choice' : ''}
              </div>
            </div>
            {d.id !== 'cpu' && (
              <dl>
                <dt>
                  <Gauge />
                  GPU utilization
                </dt>
                <dd>{val('util', '%')}</dd>
                <dt>
                  <MemoryStick />
                  VRAM
                </dt>
                <dd>
                  {t?.usedMb == null ? '—' : (t.usedMb / 1024).toFixed(1)} /{' '}
                  {(d.totalMb / 1024).toFixed(1)} GiB
                </dd>
                <dt>
                  <Thermometer />
                  Temperature
                </dt>
                <dd>{val('temp', ' °C')}</dd>
                <dt>
                  <Zap />
                  Power draw
                </dt>
                <dd>{val('power', ' W')}</dd>
              </dl>
            )}
          </div>
        )
      })}
      <p>
        Readings cover the whole device and refresh every two seconds. A dash means the sensor is
        unavailable. Select the compute device when starting a new run.
      </p>
    </div>
  )
}

export function Details({ run }: { run: Run }) {
  const c = run.config
  return (
    <div className="modal-body">
      <div className="identity">
        <Flag />
        <div>
          <h3>HVT-01 · Simulated vault</h3>
          {runName(run.id)} · {date(run.created)} at {time(run.created)}
        </div>
      </div>
      <p>
        All {c.agents} agents must reach the vault within 32 steps. Each flight uses randomized starting
        positions, velocities and a shared drift. Only the simulated coordinates exist.
      </p>
      {run.model && (
        <div className="model-summary">
          <h3>{run.model.tag || run.model.name}</h3>
          <p>
            {run.model.tag
              ? 'Only the rank-8 LoRA adapter on the final Qwen3 layer is trained. The base model stays unchanged. The downloadable checkpoint includes the adapter and cached flight features.'
              : 'Weights are tested before training. Your source file stays unchanged.'}
          </p>
        </div>
      )}
      <dl>
        <dt>
          <Cpu />
          Training device
        </dt>
        <dd>{gpu(run.device)}</dd>
        <dt>
          <Timer />
          Training time
        </dt>
        <dd>{duration(run.elapsed)}</dd>
        <dt>
          <Database />
          Episodes per update
        </dt>
        <dd>{fmt(c.batch)}</dd>
        <dt>
          <History />
          Updates
        </dt>
        <dd>{fmt(run.step)}</dd>
        <dt>
          <ListChecks />
          Evaluation interval
        </dt>
        <dd>
          Every {c.interval} update{c.interval > 1 ? 's' : ''}
        </dd>
        <dt>
          <Target />
          Trials per evaluation
        </dt>
        <dd>{fmt(c.trials)}</dd>
        <dt>Random seed</dt>
        <dd>{c.seed}</dd>
      </dl>
      <h3>Stop condition</h3>
      <p>
        At least {c.threshold}% team access in {c.consecutive} consecutive scheduled evaluation
        {c.consecutive === 1 ? '' : 's'}. This run has {run.streak} of {c.consecutive} passes.
      </p>
      <p>
        The agents share a neural controller trained with AdamW. Each reward combines approach progress
        (75%) with a team access bonus (25%).
      </p>
      {!!run.latest && (
        <div className="downloads">
          <a className="btn" href={`/api/runs/${run.id}/results.csv`} download>
            <Download />
            Export results CSV
          </a>
          <a className="btn" href={`/api/runs/${run.id}/checkpoint.pt`} download>
            <Download />
            Save checkpoint
          </a>
        </div>
      )}
    </div>
  )
}

export function NewRun({
  state,
  initial,
  start,
  busy,
  error,
  close,
}: {
  state: Session
  initial: Config
  start: (c: Config) => void
  busy: boolean
  error: string
  close: () => void
}) {
  const [c, set] = useState<Config>(initial)
  const number = (key: keyof Config, label: string, min: number, max: number) => (
    <label>
      {label}
      <input
        type="number"
        min={min}
        max={max}
        required
        value={Number.isNaN(c[key]) ? '' : c[key]}
        onChange={(e) => set({ ...c, [key]: e.target.valueAsNumber })}
      />
    </label>
  )
  const choice = (key: keyof Config, label: string, values: number[]) => (
    <label>
      {label}
      <select value={c[key]} onChange={(e) => set({ ...c, [key]: +e.target.value })}>
        {values.map((n) => (
          <option key={n} value={n}>
            {fmt(n)}
          </option>
        ))}
      </select>
    </label>
  )
  return (
    <form
      onSubmit={(e) => {
        e.preventDefault()
        start(c)
      }}
    >
      <div className="modal-body settings">
        <div className="identity">
          <Target />
          <div>
            <h3>HVT-01 · Simulated vault</h3>All agents must arrive within 32 steps.
          </div>
        </div>
        <div className="form-grid">
          {choice('agents', 'Swarm size', [2, 3, 4, 5, 6, 7, 8])}
          {number('seed', 'Random seed', 0, 2147483647)}
          <label>
            Compute device
            <select
              value={c.device}
              onChange={(e) => {
                const device = e.target.value
                set({
                  ...c,
                  device,
                  batch: device === 'cpu' ? Math.min(c.batch, 1024) : state.defaults.batch,
                })
              }}
            >
              <option value="auto">Auto · {gpu(state.devices.find((d) => d.id === state.auto)!)}</option>
              {state.devices.map((d) => (
                <option key={d.id} value={d.id}>
                  {gpu(d)}
                </option>
              ))}
            </select>
          </label>
          {choice('batch', 'Episodes per update', [256, 1024, 4096, 8192, 32768, 65536, 131072])}
        </div>
        <h3>Evaluation & stopping</h3>
        <div className="form-grid">
          {number('interval', 'Updates between tests', 1, 100)}
          {choice('trials', 'Trials per test', [128, 256, 512, 1024])}
          {number('threshold', 'Required success (%)', 1, 100)}
          {number('consecutive', 'Consecutive passes', 1, 30)}
        </div>
        <p>
          Training continues until the swarm meets both requirements or you pause the run. The model is
          saved after each evaluation.
        </p>
        {error && <div className="warning">{error}</div>}
      </div>
      <footer>
        <button className="btn" type="button" onClick={close}>
          Cancel
        </button>
        <button className="btn primary" disabled={busy}>
          <Play />
          {busy ? 'Starting…' : 'Start training'}
        </button>
      </footer>
    </form>
  )
}

export function Evaluations({ state, choose }: { state: State; choose: (n: number) => void }) {
  const { run } = state
  const [page, go] = useState(0)
  const [data, save] = useState<Point[]>([])
  const [error, fail] = useState(false)
  const more = page > 0
  useEffect(() => {
    if (!page) return
    const controller = new AbortController()
    save([])
    fail(false)
    request<Point[]>(
      `runs/${run.id}/evaluations?before=${page + 1}`,
      'GET',
      undefined,
      controller.signal,
    )
      .then(save)
      .catch(() => {
        if (!controller.signal.aborted) fail(true)
      })
    return () => controller.abort()
  }, [run.id, page])
  const list = more ? data : state.points.slice(-50).reverse()
  return (
    <section className="panel table-panel">
      <div className="panel-head">
        <h2>
          <ListChecks />
          Evaluation history
        </h2>
        <div className="row pager">
          <span>
            {list.length ? list.at(-1)?.seq + '–' + list[0].seq : '—'} of {run.seq}
          </span>
          <button
            className="icon"
            title="Newer"
            disabled={!more}
            onClick={() => go(page + 50 >= run.seq ? 0 : page + 50)}
          >
            <ChevronLeft />
          </button>
          <button
            className="icon"
            title="Older"
            disabled={!list.length || list.at(-1)!.seq <= 1}
            onClick={() => go(list.at(-1)!.seq - 1)}
          >
            <ChevronRight />
          </button>
        </div>
      </div>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Evaluation</th>
              <th>Episodes</th>
              <th>Access</th>
              <th>Success rate</th>
              <th>Reward</th>
              <th>Result</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {list.map((p) => (
              <tr key={p.seq}>
                <td>#{p.seq}</td>
                <td>{fmt(p.episodes)}</td>
                <td>
                  {Math.round(p.success * run.config.trials)} / {run.config.trials}
                </td>
                <td>{pct(p.success)}</td>
                <td>{p.reward.toFixed(3)}</td>
                <td>
                  {!p.step && !p.scheduled ? (
                    'Baseline'
                  ) : !p.scheduled ? (
                    'Snapshot'
                  ) : p.streak ? (
                    <span className="green">
                      Pass · {p.streak}/{run.config.consecutive}
                    </span>
                  ) : (
                    'Below goal'
                  )}
                </td>
                <td>
                  <button className="text-btn" onClick={() => choose(p.seq)}>
                    <Play />
                    Replay
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {!list.length && (
        <div className="empty">
          {error ? 'Could not load evaluations.' : more ? 'Loading…' : 'Waiting for first evaluation…'}
        </div>
      )}
    </section>
  )
}

export function Runs({ runs, choose }: { runs: Run[]; choose: (n: number) => void }) {
  return (
    <section className="panel table-panel">
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Run</th>
              <th>Started</th>
              <th>Device</th>
              <th>Agents</th>
              <th>Episodes</th>
              <th>Success rate</th>
              <th>Duration</th>
              <th>Status</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {runs.map((r) => (
              <tr key={r.id}>
                <td>
                  <button className="text-btn" onClick={() => choose(r.id)}>
                    {runName(r.id)}
                  </button>
                </td>
                <td>
                  {date(r.created)} · {time(r.created)}
                </td>
                <td>{gpu(r.device)}</td>
                <td>{r.config.agents}</td>
                <td>{short(r.latest?.episodes ?? 0)}</td>
                <td>{r.latest ? pct(r.latest.success) : '—'}</td>
                <td>{duration(r.elapsed)}</td>
                <td>
                  <Status run={r} />
                </td>
                <td>
                  <button className="text-btn" onClick={() => choose(r.id)}>
                    Open
                    <ArrowRight />
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  )
}
