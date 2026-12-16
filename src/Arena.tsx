import { useEffect, useRef, useState } from 'react'
import {
  Crosshair,
  Expand,
  Focus,
  LockKeyhole,
  LockKeyholeOpen,
  Minimize,
  Minus,
  Pause,
  Play,
  Plus,
  RotateCcw,
} from 'lucide-react'
import { agents, request, type Replay } from './core'
import { terrain } from './terrain'

type XY = [number, number]

function Beacon({ open }: { open: boolean }) {
  const Icon = open ? LockKeyholeOpen : LockKeyhole
  return (
    <g className="beacon">
      <circle r="89" fill="url(#signal)" />
      <g fill="none" stroke="currentColor">
        <circle r="70" strokeOpacity=".23" strokeDasharray="2 6" />
        <circle r="55" strokeOpacity=".32" strokeWidth=".8" />
        <circle r="44" strokeOpacity=".5" strokeDasharray="3 4" />
        {Array.from({ length: 4 }, (_, i) => (
          <g key={i} transform={`rotate(${i * 90})`}>
            <path d="M-11 -54A55 55 0 0 1 11 -54" strokeWidth="1.6" />
            <path d="M0 -51v-9" strokeWidth="1.3" />
          </g>
        ))}
        <path
          className="hex"
          fill="#57291a"
          d="M0 -30 26 -15V15L0 30 -26 15V-15Z"
          strokeWidth="1.6"
          strokeLinejoin="round"
        />
        <path d="M0 -25 21.7 -12.5V12.5L0 25 -21.7 12.5V-12.5Z" strokeOpacity=".45" />
      </g>
      <Icon x={-11} y={-11} width="22" height="22" color="#ff9b68" strokeWidth={2.25} />
      <rect x="-32" width="64" y="36" height="20" rx="4" fill="#201813" stroke="#62341e" />
      <text y="50" textAnchor="middle" fill="#ff9962">
        HVT-01
      </text>
    </g>
  )
}

function Vessel({
  path,
  index,
  frame,
  width,
  height,
  onPick,
  dim,
  onFocus,
}: {
  path: XY[]
  index: number
  frame: number
  width: number
  height: number
  onPick: () => void
  dim: boolean
  onFocus: (focus: boolean) => void
}) {
  const { name, color } = agents[index]
  const a = Math.min(Math.floor(frame), path.length - 2)
  const [x0, y0] = path[a],
    [x1, y1] = path[a + 1]
  const x = x0 + (x1 - x0) * (frame - a),
    y = y0 + (y1 - y0) * (frame - a)
  const angle = (Math.atan2(y1 - y0, x1 - x0) * 180) / Math.PI
  const distance = Math.hypot(x - width / 2, y - height / 2)
  const visible = distance > 34 && (x0 !== x1 || y0 !== y1)
  const pos = [x, y].join(',')
  // Choose a side away from the trail, reserving space for the vault and map controls.
  const sign = y > height / 2 ? 1 : -1
  const side = x > width / 2 ? 1 : -1
  const options: XY[] = [
    [0, 30 * sign],
    [0, -30 * sign],
    [49 * side, 0],
    [-49 * side, 0],
    [36 * side, 24 * sign],
    [-36 * side, 24 * sign],
    [36 * side, -24 * sign],
    [-36 * side, -24 * sign],
  ]
  const [dx, dy] =
    options.find(([u, v]) => {
      const tx = x + u,
        ty = y + v
      return (
        tx > 33 &&
        tx < width - 33 &&
        ty > 13 &&
        ty < height - 13 &&
        !(tx > width - 72 && ty > height - 110) &&
        !(tx < 125 && ty < 52) &&
        Math.hypot(tx - width / 2, ty - height / 2) > 75 &&
        !path.some(([px, py]) => Math.abs(tx - px) < 35 && Math.abs(ty - py) < 15)
      )
    }) ?? options[0]
  const labelX = Math.max(32, Math.min(width - 32, x + dx))
  const labelY = Math.max(13, Math.min(height - 12, y + dy))
  return (
    <g style={{ color, opacity: dim ? 0.2 : 1 }} className="vessel">
      <polyline
        points={[pos, ...path.slice(a + 1)].join(' ')}
        stroke="currentColor"
        strokeOpacity=".8"
        strokeWidth="1.6"
        strokeDasharray="3 5"
        fill="none"
      />
      <polyline
        points={[...path.slice(0, a + 1), pos].join(' ')}
        stroke="currentColor"
        strokeOpacity=".76"
        strokeWidth="2"
        strokeLinejoin="round"
        fill="none"
      />
      <circle
        cx={path[0][0]}
        cy={path[0][1]}
        r="3.5"
        fill="#0c1016"
        stroke="currentColor"
        strokeWidth="1.5"
      />
      {visible && (
        <g
          onClick={onPick}
          onMouseEnter={() => onFocus(true)}
          onMouseLeave={() => onFocus(false)}
          className="drone"
        >
          <g transform={`translate(${x} ${y}) rotate(${angle})`}>
            <circle
              r="16"
              fill="currentColor"
              fillOpacity=".09"
              stroke="currentColor"
              strokeOpacity=".32"
            />
            <path
              className="pointer"
              d="M11 0 -8 -7 -4.5 0 -8 7Z"
              fill="currentColor"
              stroke="currentColor"
              strokeLinejoin="round"
              strokeWidth="1.8"
            />
          </g>
          <g
            transform={`translate(${labelX} ${labelY})`}
            opacity={Math.min(1, Math.max(0, (distance - 51) / 17))}
          >
            <rect
              x="-30"
              y="-10"
              rx="4"
              width="60"
              height="20"
              fill="#0d1116"
              fillOpacity=".91"
              stroke="currentColor"
              strokeOpacity=".26"
            />
            <text y="4" fill="currentColor" textAnchor="middle">
              {name.toUpperCase()}
            </text>
          </g>
        </g>
      )}
    </g>
  )
}

export function Arena({
  rid,
  seq,
  onPick,
  focus,
  setFocus,
  compact = false,
}: {
  rid: number
  seq: number
  onPick: (i: number) => void
  focus?: number
  setFocus?: (i?: number) => void
  compact?: boolean
}) {
  const [replay, setReplay] = useState<Replay & { seq: number }>()
  const [error, setError] = useState(false)
  const [playing, play] = useState(false),
    [frame, seek] = useState(11),
    [speed, setSpeed] = useState(1)
  const [zoom, setZoom] = useState(1),
    [large, expand] = useState(false)
  const [size, resize] = useState([0, 0])
  const canvas = useRef<HTMLCanvasElement>(null)
  const root = useRef<HTMLElement>(null)
  const total = (replay?.paths[0]?.length ?? 33) - 1
  useEffect(() => {
    const c = canvas.current!
    const observer = new ResizeObserver(([entry]) => {
      const { width: w, height: h } = entry.contentRect
      if (w && h) {
        terrain(c, w, h)
        resize([w, h])
      }
    })
    observer.observe(c)
    return () => observer.disconnect()
  }, [])
  useEffect(() => {
    if (!seq || playing) return
    const abort = new AbortController()
    request<Replay>(`runs/${rid}/replay/${seq}`, 'GET', undefined, abort.signal)
      .then((v) => {
        setReplay({ ...v, seq })
        setError(false)
      })
      .catch(() => {
        if (!abort.signal.aborted) setError(true)
      })
    return () => abort.abort()
  }, [rid, seq, playing])
  useEffect(() => {
    if (!playing) return
    let id = 0
    const start = performance.now(),
      initial = frame
    const tick = (now: number) => {
      const next = initial + ((now - start) * speed) / 170
      seek(Math.min(next, total))
      if (next >= total) play(false)
      else id = requestAnimationFrame(tick)
    }
    id = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(id)
  }, [playing, speed, total])
  useEffect(() => {
    if (!large) return
    const close = (e: KeyboardEvent) => {
      if (e.key === 'Escape') expand(false)
    }
    document.addEventListener('keydown', close)
    return () => document.removeEventListener('keydown', close)
  }, [large])
  const [w, h] = size
  const extent = Math.max(1, ...(replay?.paths.flat().flat().map(Math.abs) ?? []))
  const paths = replay?.paths.map((path) =>
    path.map(
      ([x, y]): XY => [
        w / 2 + (x * (w / 2 - 46) * zoom) / extent,
        h / 2 + (y * (h / 2 - 25) * zoom) / extent,
      ],
    ),
  )
  const isEnd = frame >= total
  const open = !!replay?.arrived.every(Boolean)
  const flip = () => {
    if (isEnd) seek(0)
    play(!playing)
  }
  return (
    <section className={'panel arena' + (large ? ' expanded' : '')} ref={root}>
      <div className="panel-head">
        <h2>
          <Crosshair />
          Swarm arena
        </h2>
        <div className="row arena-meta">
          {replay && (
            <span title={`Evaluation ${replay.seq}, trial ${replay.trial}.`}>
              Eval #{replay.seq} · Trial {replay.trial}
            </span>
          )}
          {!compact && (
            <button
              className="icon"
              onClick={() => expand(!large)}
              title={large ? 'Exit expanded view' : 'Expand arena'}
              aria-label={large ? 'Exit expanded view' : 'Expand arena'}
            >
              {large ? <Minimize /> : <Expand />}
            </button>
          )}
        </div>
      </div>
      <div className="map">
        <canvas ref={canvas} aria-hidden="true" />
        <div className="map-tag">
          <span className="dot" /> {playing ? 'Playing' : 'Replay'}
        </div>
        {paths && (
          <svg
            className="paths"
            width="100%"
            height="100%"
            role="img"
            aria-label="Recorded flight paths to simulated vault HVT-01"
          >
            <defs>
              <radialGradient id="signal">
                <stop stopColor="#ff702b" stopOpacity=".35" />
                <stop offset="1" stopColor="#ff702b" stopOpacity="0" />
              </radialGradient>
            </defs>
            {paths.map((path, i) => (
              <Vessel
                key={i}
                path={path}
                index={i}
                frame={frame}
                width={w}
                height={h}
                onPick={() => onPick(i)}
                dim={focus !== undefined && focus !== i}
                onFocus={(v) => setFocus?.(v ? i : undefined)}
              />
            ))}
            <g transform={`translate(${w / 2} ${h / 2})`}>
              <Beacon open={isEnd && open} />
            </g>
          </svg>
        )}
        {(!replay || error) && (
          <span className="map-wait">
            {error ? 'Replay unavailable' : 'Waiting for the first evaluation…'}
          </span>
        )}
        <div className="zoom">
          <button
            title="Zoom in"
            aria-label="Zoom in"
            disabled={zoom >= 2}
            onClick={() => setZoom((v) => v + 0.25)}
          >
            <Plus />
          </button>
          <button
            title="Zoom out"
            aria-label="Zoom out"
            disabled={zoom <= 0.5}
            onClick={() => setZoom((v) => v - 0.25)}
          >
            <Minus />
          </button>
          <button title="Fit paths" aria-label="Fit paths" onClick={() => setZoom(1)}>
            <Focus />
          </button>
        </div>
      </div>
      <div className="transport row">
        <button
          className="icon"
          title={playing ? 'Pause replay' : 'Play replay'}
          aria-label={playing ? 'Pause replay' : 'Play replay'}
          disabled={!replay}
          onClick={flip}
        >
          {playing ? (
            <Pause fill="currentColor" />
          ) : isEnd ? (
            <RotateCcw />
          ) : (
            <Play fill="currentColor" />
          )}
        </button>
        <input
          aria-label="Replay step"
          type="range"
          max={total}
          step=".1"
          value={frame}
          onChange={(e) => {
            play(false)
            seek(+e.target.value)
          }}
          style={{
            background: `linear-gradient(90deg, var(--accent) ${(frame / total) * 100}%,#333942 ${(frame / total) * 100}%)`,
          }}
        />
        <span className="frame">
          {isEnd
            ? open
              ? 'Access granted'
              : 'Missed target'
            : `Step ${String(Math.floor(frame)).padStart(2, '0')} / ${total}`}
        </span>
        <button
          className="speed"
          title="Change playback speed"
          onClick={() => setSpeed(speed === 2 ? 0.5 : speed * 2)}
        >
          {speed}×
        </button>
      </div>
    </section>
  )
}
