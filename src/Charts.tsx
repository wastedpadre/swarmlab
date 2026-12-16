import { useId, useState } from 'react'
import { Activity, ChartNoAxesCombined, ChevronDown, Gauge, Layers3, Target, Trophy } from 'lucide-react'
import { fmt, pct, short, type Point, type Run } from './core'

function coords(data: number[], w: number, h: number, low = 0, high = Math.max(...data, 1e-9)) {
  return data
    .map((v, i) =>
      [(i * w) / (data.length - 1 || 1), h - ((v - low) / (high - low || 1)) * h]
        .map((n) => n.toFixed(2))
        .join(','),
    )
    .join(' ')
}
function Gradient({ id, color }: { id: string; color: string }) {
  return (
    <linearGradient id={id} x1="0" x2="0" y1="0" y2="1">
      <stop stopColor={color} stopOpacity=".28" />
      <stop offset="100%" stopColor={color} stopOpacity=".01" />
    </linearGradient>
  )
}
export function Spark({ data, color, bars = false }: { data: number[]; color: string; bars?: boolean }) {
  const id = useId()
  if (data.length < 2) return null
  const line = coords(data, 116, 33, Math.min(...data), Math.max(...data))
  const end = data
    .filter(
      (_, i) =>
        data.length <= 25 ||
        i === data.length - 1 ||
        Math.floor((25 * i) / data.length) !== Math.floor((25 * (i + 1)) / data.length),
    )
    .slice(-25)
  return (
    <svg viewBox="0 -3 116 41" preserveAspectRatio="none" className="spark" aria-hidden>
      {bars ? (
        end.map((v, i) => {
          const h = 3 + (v / Math.max(1e-8, ...end)) * 33
          return (
            <rect
              key={i}
              x={(116 * i) / end.length}
              y={36 - h}
              rx="1.5"
              height={h}
              width={Math.min(3.2, 85 / end.length)}
              fill={color}
              opacity={0.38 + (0.6 * i) / end.length}
            />
          )
        })
      ) : (
        <>
          <defs>
            <Gradient id={id} color={color} />
          </defs>
          <polygon points={`0,38 ${line} 116,38`} fill={`url(#${id})`} />
          <polyline
            points={line}
            fill="none"
            stroke={color}
            strokeWidth="1.8"
            strokeLinejoin="round"
            strokeLinecap="round"
            vectorEffect="non-scaling-stroke"
          />
        </>
      )}
    </svg>
  )
}

export function Metrics({ run, points }: { run: Run; points: Point[] }) {
  const p = run.latest
  const trainingPoints = points.filter((pt, i) => !i || pt.step !== points[i - 1].step)
  const rates = trainingPoints.slice(1).map((t, i) => {
    const previous = trainingPoints[Math.max(0, i - 4)]
    return (t.episodes - previous.episodes) / Math.max(1e-6, t.elapsed - previous.elapsed)
  })
  const metrics = [
    {
      label: 'Training episodes',
      Icon: Layers3,
      value: fmt(p?.episodes ?? 0),
      color: '#ff8249',
      data: points.map((t) => t.episodes),
      bars: true,
      info: 'Cumulative number of training flights. Evaluation flights are excluded.',
    },
    {
      label: 'Mean reward',
      Icon: Trophy,
      value: p ? p.reward.toFixed(3) : '—',
      color: '#b196ff',
      data: points.map((t) => t.reward),
      info: 'Average reward across the latest evaluation. Approach accounts for 75% and team access for 25%.',
    },
    {
      label: 'Success rate',
      Icon: Target,
      value: p ? pct(p.success) : '—',
      color: '#43d8aa',
      data: points.map((t) => t.success),
      info: 'Share of evaluation flights where every agent reached the vault.',
    },
    {
      label: 'Throughput',
      Icon: Gauge,
      value: rates.length ? short(rates.at(-1)!) : '—',
      unit: 'ep/s',
      color: '#60afff',
      data: rates.length > 10 ? rates.slice(4) : rates,
      info: 'Training episodes per second over the last five intervals, including evaluation and checkpoint overhead.',
    },
  ]
  return (
    <div className="metrics">
      {metrics.map(({ label, Icon, value, unit, color, data, bars, info }) => (
        <section key={label} className="panel metric" title={info}>
          <div className="metric-heading">
            <Icon size={17} color={color} />
            {label}
          </div>
          <div className="metric-line">
            <strong>
              {value}
              {unit && <small>{unit}</small>}
            </strong>
            <Spark data={data} color={color} bars={bars} />
          </div>
        </section>
      ))}
    </div>
  )
}

const series = [
  { key: 'reward', name: 'Mean reward', color: '#b196ff' },
  { key: 'success', name: 'Success rate', color: '#43d8aa' },
] as const

export function Performance({ points, agent }: { points: Point[]; agent?: number }) {
  const [range, rangeTo] = useState(300)
  const [index, highlight] = useState<number>()
  const [hidden, hide] = useState<string>('')
  const id = useId()
  const slice = points.slice(-range)
  const data = agent !== undefined ? slice.map((p) => p.agents[agent]) : slice
  const value = index !== undefined ? data[index] : null
  const x = (100 * (index ?? 0)) / (data.length - 1 || 1)
  return (
    <section className="panel performance">
      <div className="panel-head">
        <h2>
          <ChartNoAxesCombined />
          {agent === undefined ? 'Training performance' : 'Agent performance'}
        </h2>
        <div className="chart-controls row">
          {series.map((s) => (
            <button
              key={s.key}
              style={{ opacity: hidden === s.key ? 0.45 : 1 }}
              aria-pressed={hidden !== s.key}
              onClick={() => hide(hidden === s.key ? '' : s.key)}
            >
              <i style={{ background: s.color }} />
              {s.key === 'success' && agent !== undefined ? 'Arrival rate' : s.name}
            </button>
          ))}
          <label className="range">
            <select
              aria-label="Chart range"
              value={range}
              onChange={(e) => {
                rangeTo(+e.target.value)
                highlight(undefined)
              }}
            >
              <option value={300}>{points[0]?.seq > 1 ? 'Last 300' : 'All evals'}</option>
              <option value={50}>Last 50</option>
              <option value={20}>Last 20</option>
            </select>
            <ChevronDown />
          </label>
        </div>
      </div>
      {data.length < 2 ? (
        <div className="empty">
          <Activity />
          Waiting for evaluation data…
        </div>
      ) : (
        <div
          className="plot"
          onPointerMove={(e) => {
            const r = e.currentTarget.getBoundingClientRect()
            const ratio = Math.min(1, Math.max(0, (e.clientX - r.x) / r.width))
            highlight(Math.round(ratio * (data.length - 1)))
          }}
          onPointerLeave={() => highlight(undefined)}
        >
          {[0, 25, 50, 75, 100].map((n) => (
            <div key={n} className="gridline" style={{ bottom: n + '%' }}>
              <span>{(n / 100).toFixed(2)}</span>
            </div>
          ))}
          {Array.from({ length: Math.min(7, data.length) }, (_, i) => {
            const j = Math.round((i * (data.length - 1)) / Math.min(6, data.length - 1))
            return (
              <span key={j} className="tick" style={{ left: (100 * j) / (data.length - 1) + '%' }}>
                #{slice[j].seq}
              </span>
            )
          })}
          <svg
            viewBox="0 0 1000 180"
            width="100%"
            height="100%"
            preserveAspectRatio="none"
            role="img"
            aria-label="Reward and success fraction by evaluation number"
          >
            {series
              .filter((s) => s.key !== hidden)
              .map((s) => {
                const line = coords(
                  data.map((p) => p[s.key]),
                  1000,
                  180,
                  0,
                  1,
                )
                return (
                  <g key={s.key}>
                    <defs>
                      <Gradient id={id + s.key} color={s.color} />
                    </defs>
                    <polygon points={`0,180 ${line} 1000,180`} fill={`url(#${id + s.key})`} />
                    <polyline
                      points={line}
                      fill="none"
                      stroke={s.color}
                      strokeWidth="2"
                      strokeLinejoin="round"
                      vectorEffect="non-scaling-stroke"
                    />
                  </g>
                )
              })}
          </svg>
          {value && index !== undefined && (
            <div className="marker" style={{ left: x + '%' }}>
              {series
                .filter((s) => s.key !== hidden)
                .map((s) => (
                  <i key={s.key} style={{ background: s.color, bottom: value[s.key] * 100 + '%' }} />
                ))}
              <div className="tip" style={x > 55 ? { right: 12 } : { left: 12 }}>
                <b>Eval #{slice[index].seq}</b> · {short(slice[index].episodes)} episodes
                <div>
                  Mean reward <b>{value.reward.toFixed(3)}</b>
                </div>
                <div>
                  {agent === undefined ? 'Success' : 'Arrival'} rate <b>{pct(value.success)}</b>
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </section>
  )
}
