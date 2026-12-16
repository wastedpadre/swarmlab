/// <reference types="vite/client" />
import { Boxes, BrainCircuit, Cpu, Download, FileText, Network } from 'lucide-react'
import type { Session } from './core'
import guide from '../README.md?raw'

export function Tools({ state, offline, compute }: {
  state: Session
  offline: boolean
  compute: () => void
}) {
  const report = {
    trainer: offline ? 'disconnected' : 'connected',
    devices: state.devices.map(d => d.name),
    savedRuns: state.runs.length,
    modelJobs: state.models.jobs.length,
    trainingJobs: state.chat?.length ?? 0,
  }
  const links = [
    { href: '#models', Icon: Boxes, name: 'Models', detail: 'Import a model and review automation jobs.' },
    { href: '#training', Icon: BrainCircuit, name: 'Training', detail: 'Manage datasets and fine-tuning jobs.' },
    { href: '#roster', Icon: Network, name: 'Roster', detail: 'Open the offline review team.' },
    { href: 'data:text/plain;charset=utf-8,' + encodeURIComponent(guide), Icon: FileText,
      name: 'Download README', detail: 'Save the setup and training guide.', download: 'SwarmLab-README.md' },
  ]
  return (
    <div className="tool-grid">
      <section className="panel">
        <h2>Local trainer</h2>
        <dl>
          <dt>Connection</dt><dd style={{color: offline ? 'var(--accent)' : 'var(--green)'}}>{offline ? 'Disconnected' : 'Connected'}</dd>
          <dt>Devices</dt><dd>{report.devices.join(', ') || 'None reported'}</dd>
          <dt>Saved runs</dt><dd>{report.savedRuns}</dd>
          <dt>Model jobs</dt><dd>{report.modelJobs}</dd>
          <dt>Training jobs</dt><dd>{report.trainingJobs}</dd>
        </dl>
        <button onClick={compute}><Cpu />Inspect compute usage</button>
        <a download="SwarmLab-status.json" href={'data:application/json,' + encodeURIComponent(JSON.stringify(report, null, 2))}>
          <Download />Download {offline ? 'last known ' : ''}status
        </a>
      </section>
      <section className="panel">
        <h2>Workspace</h2>
        {links.map(({ href, Icon, name, detail, download }) => (
          <a key={name} href={href} download={download}><Icon /><span>{name}<small>{detail}</small></span></a>
        ))}
      </section>
    </div>
  )
}
