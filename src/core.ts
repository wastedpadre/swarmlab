export type Config = {
  agents: number
  seed: number
  batch: number
  device: string
  interval: number
  trials: number
  threshold: number
  consecutive: number
}
export type Device = { id: string; name: string; totalMb: number; capability: string }
export type Point = {
  seq: number
  step: number
  episodes: number
  at: number
  elapsed: number
  success: number
  reward: number
  rate: number
  scheduled: boolean
  streak: number
  agents: { success: number; reward: number }[]
}
export type Run = {
  id: number
  model?: { id: number; name: string; tag: string | null }
  status: 'training' | 'pausing' | 'paused' | 'completed' | 'failed'
  created: number
  config: Config
  device: Device
  elapsed: number
  step: number
  seq: number
  streak: number
  best: number
  latest: Point | null
  error: string | null
}
export type Activity = { at: number; kind: string; text: string }
export type State = {
  chat: import('./ChatTraining').ChatJob[]
  models: import('./Models').Models
  active: number | null
  run: Run & { events: Activity[] }
  runs: Run[]
  points: Point[]
  defaults: Config
  devices: Device[]
  auto: string
  telemetry: Record<string, Record<string, number | null>>
}
export type Session = Omit<State, 'run'> & { run: State['run'] | null }
export type Replay = { trial: number; paths: [number, number][][]; arrived: boolean[] }
export const agents = [
  { name: 'Atlas', color: '#51b0ff' },
  { name: 'Nova', color: '#c294ff' },
  { name: 'Echo', color: '#3de2b1' },
  { name: 'Orion', color: '#ffd062' },
  { name: 'Vega', color: '#ff729b' },
  { name: 'Lyra', color: '#60e0f5' },
  { name: 'Sol', color: '#ff9f74' },
  { name: 'Juno', color: '#bcdf69' },
]
export const fmt = (n: number) => n.toLocaleString('en-US')
export const short = (n: number) =>
  n.toLocaleString('en-US', { notation: 'compact', maximumFractionDigits: 2 })
export const pct = (v: number) => (100 * v).toFixed(1) + '%'
export const time = (ms: number) => new Date(ms).toLocaleTimeString('en-GB', { hour12: false })
export const date = (ms: number) =>
  new Date(ms).toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' })
export const duration = (s: number) =>
  s < 60 ? s.toFixed(1) + 's' : Math.floor(s / 60) + 'm ' + Math.floor(s % 60) + 's'
export const runName = (id: number) => 'Run #' + String(id).padStart(3, '0')
export const gpu = (device: Device) =>
  device.id === 'cpu' ? 'CPU' : device.name.replace(/NVIDIA (GeForce )?/, '')
export async function request<T>(
  path: string,
  method = 'GET',
  data?: unknown,
  signal?: AbortSignal,
): Promise<T> {
  const res = await fetch('/api/' + path, {
    method,
    signal,
    headers: { 'Content-Type': 'application/json', 'X-SwarmLab': '1' },
    body: data ? JSON.stringify(data) : undefined,
  })
  if (!res.ok) {
    const msg = (await res.json().catch(() => ({}))).detail
    throw new Error(typeof msg === 'string' ? msg : 'Check the run settings and try again.')
  }
  return res.json()
}
