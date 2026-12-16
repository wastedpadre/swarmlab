import { useEffect, useRef, useState } from 'react'
import {
  Activity,
  ArrowRight,
  Check,
  CircleHelp,
  ClipboardCheck,
  Download,
  FileInput,
  FlaskConical,
  FolderSync,
  Layers3,
  ListChecks,
  Network,
  Play,
  RotateCcw,
  Users,
  X,
} from 'lucide-react'
import { request } from './core'
import './roster.css'

type Answer = 'pass' | 'fail' | 'unknown'
type Sheet = Record<string, Answer>
type Area = { id: string; name: string; description: string }
type Agent = { id: string; name: string; level: string; area: string; task: string; lead: string | null }
type CheckItem = { id: string; area: string; question: string; agent: string }
type Team = { areas: Area[]; agents: Agent[]; checks: CheckItem[]; sample: Sheet }
type Counts = Record<Answer, number>
type Report = {
  counts: Counts
  decision: string
  areas: (Counts & { id: string; decision: string })[]
  findings: { check: string; status: Answer; action: string }[]
  activity: { agent: string; message: string }[]
}
type View = 'Reviewers' | 'Evidence' | 'Results'

// Retain work across tab changes without storing responses on disk.
let draft: { answers: Sheet; source: string } | undefined

const options = [
  ['pass', 'Pass', Check],
  ['fail', 'Fail', X],
  ['unknown', 'Unknown', CircleHelp],
] as const

function download(name: string, value: unknown) {
  const url = URL.createObjectURL(
    new Blob([JSON.stringify(value, null, 2)], { type: 'application/json' }),
  )
  const link = document.createElement('a')
  link.href = url
  link.download = name
  link.click()
  window.setTimeout(() => URL.revokeObjectURL(url), 1000)
}

function Reviewers({ members, lead }: { members: Agent[]; lead?: string }) {
  const reports = members.filter((a) => (lead ? a.lead === lead : !members.some((m) => m.id === a.lead)))
  if (!reports.length) return null
  return (
    <ul className="assure-tree">
      {reports.map((a) => (
        <li key={a.id}>
          <div className="assure-role">
            <span className="assure-level">{a.level}</span>
            <div>
              <strong>{a.name}</strong>
              <p>{a.task}</p>
            </div>
          </div>
          <Reviewers members={members} lead={a.id} />
        </li>
      ))}
    </ul>
  )
}

function Results({
  team,
  report,
  scope,
  save,
}: {
  team: Team
  report: Report
  scope: string
  save: () => void
}) {
  const area = report.areas.find((a) => a.id === scope)
  const counts = area ?? report.counts
  const decision = area?.decision ?? report.decision
  const checks = new Map(team.checks.map((c) => [c.id, c]))
  const agents = new Map(team.agents.map((a) => [a.id, a]))
  const findings = report.findings.filter((f) => !area || checks.get(f.check)?.area === scope)
  const events = report.activity.filter((e) => !area || agents.get(e.agent)?.area === scope)
  return (
    <>
      <div className="assure-heading">
        <div>
          <h2 aria-live="polite">{decision}</h2>
          <p>
            {team.areas.find((a) => a.id === scope)?.name ?? 'All areas'} · Based on self-reported
            evidence
          </p>
        </div>
        <button className="btn" onClick={save}>
          <Download />
          Full report
        </button>
      </div>
      <div className="assure-counts">
        {options.map(([key, label, Icon]) => (
          <div key={key} data-answer={key}>
            <Icon />
            <strong>{counts[key]}</strong>
            {label}
          </div>
        ))}
      </div>
      <details className="assure-disclosure">
        <summary>
          Review activity <span className="count">{events.length}</span>
        </summary>
        {events.map((e) => (
          <div className="assure-event" key={e.agent}>
            <strong>{agents.get(e.agent)?.name}</strong>
            <p>{e.message}</p>
          </div>
        ))}
      </details>
      <div className="assure-findings">
        <h2>
          Open findings <span className="count">{findings.length}</span>
        </h2>
        {!findings.length && <p>All checks in this view passed.</p>}
        {findings.map((f) => {
          const check = checks.get(f.check)!
          const agent = agents.get(check.agent)!
          return (
            <div className="assure-finding" key={f.check}>
              <div>
                <span data-answer={f.status}>{f.status}</span>{' '}
                {team.areas.find((a) => a.id === check.area)?.name} · {agent.name}
              </div>
              <strong>{check.question}</strong>
              <p>{f.action}</p>
            </div>
          )
        })}
      </div>
    </>
  )
}

export function Roster() {
  const [team, setTeam] = useState<Team>()
  const [error, setError] = useState('')
  const [attempt, retry] = useState(0)

  useEffect(() => {
    const controller = new AbortController()
    setError('')
    request<Team>('roster', 'GET', undefined, controller.signal)
      .then(setTeam)
      .catch(() => {
        if (!controller.signal.aborted) setError('Could not load the review team.')
      })
    return () => controller.abort()
  }, [attempt])

  if (team) return <ReviewDesk team={team} />
  if (error)
    return (
      <div className="panel empty" role="alert">
        {error}
        <button className="btn" onClick={() => retry(attempt + 1)}>
          Retry
        </button>
      </div>
    )
  return (
    <div className="panel empty" role="status">
      Loading reviewers…
    </div>
  )
}

function ReviewDesk({ team }: { team: Team }) {
  const blank: Sheet = Object.fromEntries(team.checks.map((c) => [c.id, 'unknown']))
  const [{ answers, source }, setDraft] = useState(() => {
    const saved = draft
    if (
      saved &&
      team.checks.every((c) => saved.answers[c.id]) &&
      Object.keys(saved.answers).length === team.checks.length
    )
      return saved
    return { answers: blank, source: '' }
  })
  const [view, setView] = useState<View>('Reviewers')
  const [areaId, setAreaId] = useState(team.areas[0].id)
  const [all, setAll] = useState(false)
  const [report, setReport] = useState<Report>()
  const [pending, setPending] = useState(false)
  const [error, setError] = useState('')
  const file = useRef<HTMLInputElement>(null)
  const panel = useRef<HTMLDivElement>(null)
  const area = team.areas.find((a) => a.id === areaId)!
  const scope = view === 'Results' && all ? 'all' : areaId
  const areas = view === 'Results' ? [{ id: 'all', name: 'All areas' }, ...team.areas] : team.areas
  const checks = team.checks.filter((c) => c.area === areaId)
  const members = team.agents.filter((a) => a.area === areaId)
  const oversight = team.agents.filter((a) => a.area === 'all')
  const next = team.areas[team.areas.indexOf(area) + 1]
  const known = team.checks.filter((c) => answers[c.id] !== 'unknown').length

  function choose(id: string) {
    setAll(id === 'all')
    if (id !== 'all') setAreaId(id)
  }

  function replace(sheet: Sheet, origin: string) {
    const updated = { answers: sheet, source: origin }
    draft = origin ? updated : undefined
    setDraft(updated)
    setReport(undefined)
    setError('')
    setView('Evidence')
  }

  async function importFile(input: File) {
    if (input.size > 65536) {
      setError('Choose a review sheet up to 64 KiB.')
      return
    }
    setPending(true)
    try {
      const values = JSON.parse(await input.text())
      if (!values || typeof values !== 'object' || Array.isArray(values) || !Object.keys(values).length)
        throw new Error()
      for (const [key, value] of Object.entries(values)) {
        if (!Object.hasOwn(blank, key) || !options.some(([answer]) => value === answer))
          throw new Error()
      }
      replace({ ...blank, ...values }, 'Imported')
    } catch {
      setError(
        'Use a JSON object with check IDs from the template and values of "pass", "fail" or "unknown".',
      )
    } finally {
      setPending(false)
    }
  }

  async function review() {
    setError('')
    setPending(true)
    try {
      const result = await request<Report>('roster/review', 'POST', { answers })
      setReport(result)
      setAll(true)
      setView('Results')
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Could not complete this review.')
    } finally {
      setPending(false)
    }
  }

  const progress = (id: string) => {
    if (view === 'Results' && report) {
      const totals = report.areas.find((a) => a.id === id) ?? report.counts
      return totals.fail
        ? totals.fail + ' failed'
        : totals.unknown
          ? totals.unknown + ' unknown'
          : 'Ready'
    }
    const group = team.checks.filter((c) => c.area === id)
    return group.filter((c) => answers[c.id] !== 'unknown').length + ' / ' + group.length
  }

  return (
    <section className="assure" aria-label="Review workspace">
      <div className="panel assure-bar">
        <div className="assure-meta">
          <Network />
          <div>
            <h2>
              {team.agents.length} reviewers · {team.areas.length} areas · {team.checks.length} checks
            </h2>
            <p>Offline, rule-based reviewers evaluate only the answers you provide.</p>
          </div>
        </div>
        <div className="assure-controls">
          <button
            className="text-btn"
            disabled={pending || (!source && !report)}
            onClick={() => replace(blank, '')}
          >
            <RotateCcw />
            Clear
          </button>
          <button className="btn" disabled={pending} onClick={() => replace(team.sample, 'Sample')}>
            <FlaskConical />
            Use sample
          </button>
          <button className="btn primary" disabled={pending} onClick={review}>
            <Play />
            Run review
          </button>
        </div>
      </div>
      {error && (
        <div className="warning" role="alert">
          {error}
        </div>
      )}
      <div className="assure-layout">
        <aside className="panel assure-side">
          <div className="panel-head">
            <h2>
              <Layers3 />
              Review areas
            </h2>
            <span className="count" title="Checks marked Pass or Fail">
              {known} / {team.checks.length} known
            </span>
          </div>
          <div className="assure-meter">
            <span style={{ width: (100 * known) / team.checks.length + '%' }} />
          </div>
          <div className="assure-area-list">
            {areas.map((a) => (
              <button key={a.id} aria-pressed={a.id === scope} onClick={() => choose(a.id)}>
                {a.name}
                <span>{progress(a.id)}</span>
              </button>
            ))}
          </div>
          <select aria-label="Review area" value={scope} onChange={(e) => choose(e.target.value)}>
            {areas.map((a) => (
              <option key={a.id} value={a.id}>
                {a.name} · {progress(a.id)}
              </option>
            ))}
          </select>
          <div className="assure-files">
            <div>
              <button className="text-btn" onClick={() => download('safeguards.review.json', blank)}>
                <Download />
                Template
              </button>
              <button className="text-btn" disabled={pending} onClick={() => file.current?.click()}>
                <FileInput />
                Load JSON
              </button>
              <input
                hidden
                ref={file}
                type="file"
                accept=".json,application/json"
                onChange={(e) => {
                  const input = e.target.files?.[0]
                  e.target.value = ''
                  if (input) void importFile(input)
                }}
              />
            </div>
            <p>
              <FolderSync /> Files ending in <code>.review.json</code> in <code>data/inbox</code> are
              reviewed automatically. Reports appear in <code>data/ready</code>.
            </p>
          </div>
        </aside>
        <div className="panel assure-content" ref={panel}>
          <div className="assure-tabs">
            <div>
              {(
                [
                  ['Reviewers', Users],
                  ['Evidence', ClipboardCheck],
                  ['Results', Activity],
                ] as const
              ).map(([key, Icon]) => (
                <button
                  key={key}
                  aria-pressed={view === key}
                  disabled={key === 'Results' && !report}
                  onClick={() => setView(key)}
                >
                  <Icon />
                  {key}
                </button>
              ))}
            </div>
            {source && <span className="count">{source}</span>}
          </div>
          {view === 'Reviewers' && (
            <>
              <div className="assure-heading">
                <div>
                  <h2>{area.name}</h2>
                  <p>The area lead reports to the review coordinator.</p>
                </div>
                <button className="btn" onClick={() => setView('Evidence')}>
                  <ListChecks />
                  Enter evidence
                </button>
              </div>
              <Reviewers members={members} />
              <details className="assure-disclosure">
                <summary>
                  Cross-team oversight <span className="count">{oversight.length}</span>
                </summary>
                <Reviewers members={oversight} />
              </details>
            </>
          )}
          {view === 'Evidence' && (
            <>
              <div className="assure-heading">
                <div>
                  <h2>{area.name}</h2>
                  <p>Use Unknown where evidence is missing. Each run covers all areas.</p>
                </div>
                <button className="text-btn" onClick={() => download('answers.review.json', answers)}>
                  <Download />
                  Save answers
                </button>
              </div>
              {checks.map((c) => (
                <div className="assure-question" key={c.id}>
                  <div>
                    <p>{members.find((a) => a.id === c.agent)?.name}</p>
                    <strong id={c.id}>{c.question}</strong>
                  </div>
                  <div role="group" aria-labelledby={c.id}>
                    {options.map(([key, label, Icon]) => (
                      <button
                        key={key}
                        data-answer={key}
                        aria-pressed={answers[c.id] === key}
                        disabled={pending}
                        onClick={() =>
                          replace(
                            { ...answers, [c.id]: key },
                            source.startsWith('Sample') ? 'Sample edit' : 'Manual',
                          )
                        }
                      >
                        <Icon />
                        {label}
                      </button>
                    ))}
                  </div>
                </div>
              ))}
              {next && (
                <div className="assure-next">
                  <button
                    className="text-btn"
                    onClick={() => {
                      choose(next.id)
                      if ((panel.current?.getBoundingClientRect().top ?? 0) < 0)
                        panel.current?.scrollIntoView()
                    }}
                  >
                    Next area · {next.name}
                    <ArrowRight />
                  </button>
                </div>
              )}
            </>
          )}
          {view === 'Results' && report && (
            <Results
              team={team}
              report={report}
              scope={scope}
              save={() =>
                download('review-report.json', { ...report, source: source || 'Manual', answers })
              }
            />
          )}
        </div>
      </div>
    </section>
  )
}
