import { useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import {
  BadgeCheck,
  Boxes,
  BrainCircuit,
  ChartNoAxesCombined,
  ChevronDown,
  CircleHelp,
  Cpu,
  Flag,
  History,
  LayoutDashboard,
  Pause,
  Play,
  Plus,
  Network,
  PackageSearch,
  SlidersHorizontal,
  Timer,
  Users,
  Wrench,
} from 'lucide-react'
import { duration, gpu, request, runName, type Config, type Session } from './core'
import { ModelBar, ModelCenter } from './Models'
import { ChatTraining } from './ChatTraining'
import { Roster as AssuranceRoster } from './Roster'
import {
  AgentDetails,
  Compute,
  Details,
  Evaluations,
  Feed,
  Modal,
  NewRun,
  Roster,
  Runs,
  Status,
} from './Panels'
import { Arena } from './Arena'
import { Metrics, Performance } from './Charts'
import { Tools } from './Tools'
import { Hub } from './Hub'
import './style.css'

const tabs = [
  { name: 'Overview', title: 'Training overview', Icon: LayoutDashboard },
  { name: 'Agents', title: 'Swarm agents', Icon: Users },
  { name: 'Evaluations', title: 'Evaluations', Icon: ChartNoAxesCombined },
  { name: 'Run history', title: 'Run history', Icon: History },
  { name: 'Models', title: 'Model automation', Icon: Boxes },
  { name: 'Training', title: 'Swarm training', Icon: BrainCircuit },
  { name: 'Roster', title: 'Review team', Icon: Network },
  { name: 'Tools', title: 'Tools', Icon: Wrench },
  { name: 'Hub', title: 'Model hub', Icon: PackageSearch },
]
const routes = ['overview', 'agents', 'evaluations', 'history', 'models', 'training', 'roster', 'tools', 'hub']
type Dialog = 'new' | 'compute' | 'details' | 'agent' | 'replay' | 'feed' | 'help'
function App() {
  const [state, update] = useState<Session>()
  const [selected, select] = useState<number>()
  const [tab, setTab] = useState(0)
  const navigate = (index: number) => {
    setTab(index)
    history.replaceState(null, '', '#' + routes[index])
  }
  const [jobId, setJob] = useState(0)
  const opened = useRef(false)
  const [modal, show] = useState<Dialog>()
  const [agent, pick] = useState(0),
    [focus, setFocus] = useState<number>()
  const [seq, inspect] = useState(1)
  const [busy, work] = useState(false),
    [error, fail] = useState(''),
    [offline, disconnect] = useState(false)
  const [version, refresh] = useState(0)
  const seed = useRef(0)
  useEffect(() => {
    const change = () => {
      const next = routes.indexOf(location.hash.slice(1))
      if (next >= 0) setTab(next)
    }
    window.addEventListener('hashchange', change)
    return () => window.removeEventListener('hashchange', change)
  }, [])
  useEffect(() => {
    const controller = new AbortController()
    let timer = 0
    async function poll() {
      let interval = 2000
      try {
        const s = await request<Session>(
          selected ? 'state?run=' + selected : 'state',
          'GET',
          undefined,
          controller.signal,
        )
        if (controller.signal.aborted) return
        if (!opened.current) {
          const next = routes.indexOf(location.hash.slice(1))
          if (next >= 0) setTab(next)
          else if (s.chat?.length) setTab(5)
          opened.current = true
        }
        update(s)
        disconnect(false)
        if (
          s.active ||
          s.models.jobs.some((j) => ['preparing', 'exporting', 'queued'].includes(j.status))
        )
          interval = 300
      } catch {
        if (controller.signal.aborted) return
        disconnect(true)
      }
      timer = window.setTimeout(poll, interval)
    }
    poll()
    return () => {
      controller.abort()
      window.clearTimeout(timer)
    }
  }, [selected, version])
  if (!state)
    return (
      <main className="loading">
        <img src="/mark.svg" alt="" />
        {offline ? 'Waiting to reconnect to the local trainer…' : 'Loading SwarmLab…'}
      </main>
    )
  const { run, active } = state
  const current = run ? { ...state, run } : null
  const chatTab = tab === 5
  const rosterTab = tab === 6
  const toolsTab = tab === 7
  const hubTab = tab === 8
  const jobs = state.chat || []
  const chatActive = jobs.find((j) => ['training', 'encoding'].includes(j.status))
  const chatJob = jobs.find((j) => j.id === jobId) ?? jobs[0] ?? null
  const modelsTab = !chatTab && !rosterTab && !toolsTab && !hubTab && (tab === 4 || !run)
  const globalPage = modelsTab || tab === 3 || chatTab || rosterTab || toolsTab || hubTab
  const live = run?.status === 'training' || run?.status === 'pausing'
  const device =
    state.devices.find(
      (d) =>
        d.id ===
        (active
          ? state.runs.find((r) => r.id === active)?.device.id
          : globalPage
            ? state.auto
            : run?.device.id),
    ) ?? state.devices[0]
  const close = () => {
    show(undefined)
    fail('')
    setFocus(undefined)
  }
  const view = (id: number) => {
    select(id)
    refresh((v) => v + 1)
    navigate(0)
    close()
    window.scrollTo(0, 0)
  }
  const command = async (action: string, config?: Config) => {
    work(true)
    fail('')
    try {
      const result = await request<{ id: number }>(action, 'POST', config)
      view(result.id)
    } catch (e) {
      fail((e as Error).message)
    } finally {
      work(false)
    }
  }
  const agentDetails = (i: number) => {
    pick(i)
    show('agent')
  }
  const newRun = () => {
    seed.current = crypto.getRandomValues(new Uint32Array(1))[0] % 1000000
    close()
    show('new')
  }
  return (
    <>
      <header className="topbar">
        <div className="shell top">
          <button
            className="brand"
            onClick={() => (run ? view(active ?? state.runs[0].id) : navigate(4))}
          >
            <img src="/mark.svg" alt="" />
            SwarmLab
          </button>
          <nav aria-label="Main">
            {(run ? [0, 6, 5, 8, 4, 1, 2, 3, 7] : [4, 5, 8, 6, 7]).map((i) => {
              const { name, Icon } = tabs[i]
              return (
                <button
                  key={name}
                  className={run && [1, 2, 3, 4].includes(i) ? 'nav-secondary' : undefined}
                  aria-current={i === (modelsTab ? 4 : tab) ? 'page' : undefined}
                  onClick={() => {
                    navigate(i)
                    setFocus(undefined)
                  }}
                >
                  <Icon />
                  {name}
                </button>
              )
            })}
            {run && (
              <label className="nav-more" data-active={[1, 2, 3, 4].includes(tab)}>
                {[1, 2, 3, 4].includes(tab) ? tabs[tab].name : 'More'}
                <ChevronDown />
                <select
                  aria-label="More views"
                  value={[1, 2, 3, 4].includes(tab) ? tab : ''}
                  onChange={(event) => {
                    navigate(+event.target.value)
                    setFocus(undefined)
                  }}
                >
                  <option disabled value="">
                    More views
                  </option>
                  {[4, 1, 2, 3].map((i) => (
                    <option key={i} value={i}>
                      {tabs[i].name}
                    </option>
                  ))}
                </select>
              </label>
            )}
          </nav>
          <div className="system row">
            <button className="chip" onClick={() => show('compute')} title="Compute and GPU utilization">
              <i className="dot" />
              <Cpu />
              {gpu(device)}
              <ChevronDown />
            </button>
            <button
              className="icon"
              aria-label="How training works"
              title="How training works"
              onClick={() => show('help')}
            >
              <CircleHelp />
            </button>
          </div>
        </div>
      </header>
      <main className="shell">
        {offline && (
          <div className="warning">
            Local trainer disconnected. Showing the last saved readings while reconnecting…
          </div>
        )}
        {error && !modal && <div className="warning">{error}</div>}
        {run?.error && !globalPage && <div className="warning">{run.error}</div>}
        <div className="page-head">
          <div>
            <div className="row heading">
              <h1>{tabs[modelsTab ? 4 : tab].title}</h1>
              {!globalPage && run && <Status run={run} />}
            </div>
            {hubTab ? (
              <div className="subtitle">Browse Hugging Face for uncensored and abliterated models of every type.</div>
            ) : toolsTab ? (
              <div className="subtitle">Inspect local trainer status and open SwarmLab utilities.</div>
            ) : rosterTab ? (
              <div className="subtitle">Coordinate an offline review of your team’s safeguards.</div>
            ) : chatTab ? (
              <div className="subtitle">Fine-tune Qwen3 on peer posts and round reviews.</div>
            ) : modelsTab ? (
              <div className="subtitle">Test first, train if needed, then save the verified model.</div>
            ) : tab === 3 || !run ? (
              <div className="subtitle">
                {state.runs.length} saved run{state.runs.length !== 1 ? 's' : ''} on this machine
              </div>
            ) : (
              <div className="subtitle">
                <button onClick={() => navigate(3)}>
                  {runName(run.id)}
                  <ChevronDown />
                </button>
                {run.model && (
                  <span className="source-model" title={run.model.tag || run.model.name}>
                    {run.model.tag ? 'Qwen3 8B · Flight LoRA' : run.model.name}
                  </span>
                )}
                <span>
                  <Flag />
                  {run.status === 'completed' ? 'HVT-01 accessed' : 'Reach HVT-01'}
                </span>
                <span>
                  <Timer />
                  {duration(run.elapsed)}
                </span>
              </div>
            )}
          </div>
          {rosterTab || toolsTab || hubTab ? null : chatTab ? (
            jobs.length > 1 && (
              <div className="row actions">
                <select
                  className="chat-history"
                  value={chatJob.id}
                  aria-label="Training dataset"
                  onChange={(e) => setJob(+e.target.value)}
                >
                  {jobs.map((j) => (
                    <option key={j.id} value={j.id}>
                      #{j.id} · {j.name} · {j.status}
                    </option>
                  ))}
                </select>
              </div>
            )
          ) : (
            <div className="actions row">
              {!globalPage && (
                <button className="btn" onClick={() => show('details')}>
                  <SlidersHorizontal />
                  Run details
                </button>
              )}
              {chatActive ? (
                <button
                  className="btn primary"
                  onClick={() => {
                    navigate(5)
                    setJob(chatActive.id)
                  }}
                >
                  View training
                </button>
              ) : active && (globalPage || active !== run?.id) ? (
                <button className="btn primary" onClick={() => view(active)}>
                  View active run
                </button>
              ) : live ? (
                <button
                  className="btn primary"
                  disabled={busy || run.status === 'pausing' || offline}
                  onClick={() => command(`runs/${run.id}/pause`)}
                >
                  <Pause />
                  {run.status === 'pausing' ? 'Pausing…' : 'Pause training'}
                </button>
              ) : (
                <>
                  {(run?.status === 'paused' || run?.status === 'failed') && !globalPage && (
                    <button
                      className="btn"
                      disabled={busy || offline}
                      onClick={() => command(`runs/${run.id}/resume`)}
                    >
                      <Play />
                      Resume
                    </button>
                  )}
                  <button className="btn primary" onClick={newRun} disabled={busy || offline}>
                    <Plus />
                    New run
                  </button>
                </>
              )}
            </div>
          )}
        </div>
        {hubTab && <Hub />}
        {toolsTab && <Tools state={state} offline={offline} compute={() => show('compute')} />}
        {rosterTab && <AssuranceRoster />}
        {chatTab && (
          <ChatTraining
            key={chatJob?.id ?? 0}
            job={chatJob}
            inbox={state.models.inbox}
            refresh={(id) => {
              if (id) setJob(id)
              refresh((v) => v + 1)
            }}
          />
        )}
        {modelsTab && (
          <ModelCenter models={state.models} onView={view} refresh={() => refresh((v) => v + 1)} />
        )}
        {tab === 0 && current && run && (
          <>
            <ModelBar
              models={state.models}
              onOpen={() => navigate(4)}
              onView={view}
              refresh={() => {
                select(undefined)
                refresh((v) => v + 1)
              }}
            />
            <Metrics run={run} points={state.points} />
            <div className="layout">
              <Arena
                key={run.id}
                rid={run.id}
                seq={run.seq}
                onPick={agentDetails}
                focus={focus}
                setFocus={setFocus}
              />
              <Roster
                state={current}
                onPick={agentDetails}
                focus={focus}
                setFocus={setFocus}
                showAll={() => {
                  navigate(1)
                  setFocus(undefined)
                }}
              />
              <Performance points={state.points} />
              <Feed events={run.events} open={() => show('feed')} />
            </div>
          </>
        )}
        {tab === 1 && current && (
          <>
            <Roster all state={current} onPick={agentDetails} />
            <div className="note">
              Select an agent to inspect its reward and arrival history. Arrival shows how often that
              agent reached the simulated vault.
            </div>
          </>
        )}
        {tab === 2 && current && run && (
          <>
            <div className="objective">
              <BadgeCheck />
              Stop when at least {run.config.threshold}% of trials succeed in {run.config.consecutive}{' '}
              consecutive tests.
              <b>
                {run.streak} / {run.config.consecutive} passes
              </b>
            </div>
            <Evaluations
              key={run.id}
              state={current}
              choose={(n) => {
                inspect(n)
                show('replay')
              }}
            />
          </>
        )}
        {tab === 3 && <Runs runs={state.runs} choose={view} />}
      </main>
      {modal === 'new' && (
        <Modal title="New training run" close={close}>
          <NewRun
            state={state}
            close={close}
            initial={{ ...state.defaults, seed: seed.current }}
            start={(c) => command('runs', c)}
            busy={busy}
            error={error}
          />
        </Modal>
      )}
      {modal === 'compute' && (
        <Modal title="Local compute" close={close}>
          <Compute state={state} />
        </Modal>
      )}
      {modal === 'details' && run && (
        <Modal title="Run details" close={close}>
          <Details run={run} />
        </Modal>
      )}
      {modal === 'agent' && current && (
        <Modal title="Agent details" close={close} wide>
          <AgentDetails state={current} i={agent} />
        </Modal>
      )}
      {modal === 'replay' && run && (
        <Modal title={'Evaluation #' + seq} close={close} wide>
          <Arena compact seq={seq} rid={run.id} onPick={agentDetails} />
        </Modal>
      )}
      {modal === 'feed' && run && (
        <Modal title="Recent run activity" close={close}>
          <Feed events={run.events} />
        </Modal>
      )}
      {modal === 'help' && (
        <Modal title="How training works" close={close}>
          <div className="modal-body help">
            <h3>Coordinate an offline review</h3>
            <p>
              Use Roster to review self-reported evidence across eight areas. Operators and analysts pass
              results to area leads for reconciliation and sign-off. The team follows fixed rules. It has
              no access to external systems.
            </p>
            <h3>Train on swarm conversations</h3>
            <p>
              Use Training for a swarm JSONL file. The app selects round reviews and peer
              classifications, reserves a validation split and trains a Qwen3 response adapter. The
              charts compare predictions with the supplied labels. The flight simulation has its own
              model and tests.
            </p>
            <h3>Drop in a model</h3>
            <p>
              Models watches the inbox while the local server is running. Each new model is tested before
              training. Passing weights stay frozen during confirmation tests. When all pass, the ready
              folder receives a separate checkpoint. Qwen jobs train a flight-specific LoRA adapter.
            </p>
            <h3>Reach HVT-01 together</h3>
            <p>
              HVT-01 is a fictional vault at the center of a 2D arena. Each agent starts with a different
              velocity. All must dock within 32 steps to earn team access. The simulation has no
              connection to an external target.
            </p>
            <h3>Train and evaluate</h3>
            <p>
              A shared neural controller learns to steer the swarm. Every few updates, a fresh set of
              flights tests it. The run ends when enough consecutive tests pass. Open Run details to
              check the goal or export the results.
            </p>
            <h3>Read the replay</h3>
            <p>
              The arena shows the first successful flight of an evaluation, or the first trial if none
              succeeded. Solid lines show past movement and dashed lines show the rest of the recorded
              flight. The contour lines are decorative.
            </p>
            <h3>Pause and resume</h3>
            <p>
              Closing this tab leaves training running locally. Pause to save your progress and free the
              worker for another run. Reopen any paused run from Run history to resume it.
            </p>
          </div>
        </Modal>
      )}
    </>
  )
}

createRoot(document.getElementById('root')!).render(<App />)
