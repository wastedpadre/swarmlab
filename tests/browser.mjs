import { chromium } from 'playwright'
import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { once } from 'node:events'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { createInterface } from 'node:readline'

const data = await mkdtemp(join(tmpdir(), 'swarmlab-test-'))
const host = '127.0.0.1'
const server = spawn(
  process.platform === 'win32' ? '.venv/Scripts/python.exe' : '.venv/bin/python',
  [
    '-u',
    '-c',
    `
import threading, socket, sys
from app import app, uvicorn
srv=uvicorn.Server(uvicorn.Config(app,access_log=False,timeout_graceful_shutdown=5))
def stop():
    sys.stdin.readline()
    srv.should_exit=True
threading.Thread(target=stop,daemon=True).start()
with socket.socket() as sock:
    sock.bind(('127.0.0.1',0))
    sock.listen(128)
    print(sock.getsockname()[1])
    srv.run(sockets=[sock])
`,
  ],
  {
    env: { ...process.env, SWARMLAB_DATA: data },
    stdio: ['pipe', 'pipe', 'inherit'],
    windowsHide: true,
  },
)
const done = once(server, 'exit')
let browser
try {
  const port = (await once(createInterface({ input: server.stdout }), 'line'))[0]
  assert.match(port, /^\d+$/)
  const url = 'http://' + host + ':' + port
  browser = await chromium.launch(process.env.PLAYWRIGHT_BUNDLED ? {} : { channel: 'chrome' })
  const page = await browser.newPage({ viewport: { width: 1366, height: 840 } })
  const errors = []
  page.on('pageerror', (e) => errors.push(e.message))
  page.on('response', (r) => {
    if (r.status() >= 400) errors.push(r.url() + ' ' + r.status())
  })
  const click = (text) => page.getByRole('button', { name: text, exact: true }).first().click()
  const close = () => click('Close dialog')
  const wait = async (status) => page.waitForSelector('.heading .status.' + status, { timeout: 90000 })
  await page.goto(url)
  await page.waitForSelector('.model-inbox')
  await click('Roster')
  await page.getByText('51 reviewers · 8 areas · 40 checks').waitFor()
  await click('Use sample')
  await click('Run review')
  await page.locator('.assure-heading').getByText('Action required').waitFor()
  const report = page.waitForEvent('download')
  await click('Full report')
  assert.equal((await report).suggestedFilename(), 'review-report.json')
  await click('Training')
  await page.locator('.chat-drop').waitFor()
  await click('Models')
  await click('New run')
  await page.getByRole('dialog').getByLabel('Random seed').fill('42')
  await click('Start training')
  await wait('completed')
  await page.waitForSelector('.vessel')
  await page.setViewportSize({ width: 320, height: 820 })
  await page.getByLabel('More views').selectOption({ label: 'Evaluations' })
  await page.locator('.objective').waitFor()
  await click('Overview')
  await page.setViewportSize({ width: 1366, height: 840 })
  await page.waitForSelector('.vessel')
  const initial = await (await fetch(url + '/api/state')).json()
  assert.equal(initial.run.streak, 3)
  assert.equal(initial.points.at(0).success, 0)
  assert(initial.points.slice(-3).every((p) => p.success >= 0.9))
  assert.equal(await page.locator('.vessel').count(), 5)
  await click('Play replay')
  await page.waitForSelector('button[aria-label="Pause replay"]')
  await click('Pause replay')
  await click('Expand arena')
  await click('Zoom in')
  await click('Fit paths')
  await page.keyboard.press('Escape')
  await page.locator('.arena.expanded').waitFor({ state: 'detached' })
  await page.locator('.chip').click()
  await page.waitForSelector('dialog .device')
  await close()
  await click('Run details')
  const download = page.waitForEvent('download')
  await page.getByText('Export results CSV').click()
  assert.equal((await download).suggestedFilename(), 'swarm-001.csv')
  const checkpoint = page.waitForEvent('download')
  await page.getByText('Save checkpoint').click()
  assert.equal((await checkpoint).suggestedFilename(), 'swarm-001.pt')
  await close()
  await click('View all')
  await page.locator('.agent-list button').first().click()
  await page.waitForSelector('dialog .plot')
  await close()
  await click('Evaluations')
  if (initial.run.seq > 50) {
    await page.getByTitle('Older', { exact: true }).click()
    await page.getByText('Baseline', { exact: true }).waitFor()
    await page.getByTitle('Newer', { exact: true }).click()
  }
  await click('Replay')
  await page.waitForSelector('dialog .vessel')
  await close()
  await click('New run')
  await page.getByLabel('Swarm size').selectOption('8')
  await page.getByLabel('Random seed').fill('50')
  await page.getByLabel('Compute device').selectOption('cpu')
  await page.getByLabel('Episodes per update').selectOption('1024')
  await page.getByLabel('Required success').fill('80')
  await click('Start training')
  await wait('training')
  await page.waitForFunction(() => document.querySelectorAll('.vessel').length === 8)
  await click('Pause training')
  await wait('paused')
  await page.reload()
  await wait('paused')
  await click('Resume')
  await wait('training')
  await wait('completed')
  const latest = await (await fetch(url + '/api/state')).json()
  assert.equal(latest.run.id, 2)
  assert.equal(latest.run.config.agents, 8)
  assert.equal(latest.run.device.id, 'cpu')
  assert(latest.run.latest.success >= 0.8)
  assert.equal(latest.runs.length, 2)
  for (const width of [320, 390, 760, 921, 1150, 1920]) {
    await page.setViewportSize({ width, height: 820 })
    await page.waitForTimeout(120)
    assert(
      await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth),
      'Overflow at ' + width,
    )
  }
  await click('Run history')
  await click('Run #001')
  await page.waitForFunction(() => document.querySelectorAll('.vessel').length === 5)
  await click('Models')
  await page.setViewportSize({ width: 1200, height: 900 })
  await page.getByLabel('Required success').fill('70')
  await click('Save settings')
  await page.getByText('Saved for new models').waitFor()
  const upload = page.getByLabel('Choose model files')
  await upload.setInputFiles('examples/swarm-001.pt')
  await page.locator('.model-job').getByText('No training needed').waitFor()
  const ready = page.waitForEvent('download')
  await page.getByRole('link', { name: 'Download' }).click()
  assert.match((await ready).suggestedFilename(), /^ready-.*\.pt$/)
  await upload.setInputFiles('examples/swarm-001.pt')
  await page.getByText('1 duplicate skipped').waitFor()
  if (process.env.SWARMLAB_TEST_GGUF) {
    await upload.setInputFiles(process.env.SWARMLAB_TEST_GGUF)
    await page.locator('#model-job-2').getByText('ready', { exact: true }).waitFor({ timeout: 240000 })
    await click('Queue Qwen3 8B')
    await page.getByText(/Existing job #2/).waitFor()
    const end = await (await fetch(url + '/api/state')).json()
    assert.equal(end.models.jobs.length, 2)
    assert.equal(end.models.jobs[0].status, 'ready')
    assert(end.models.jobs[0].step > 0)
    assert.equal(end.run.model.tag, 'huihui_ai/qwen3-abliterated:8b-v2')
    console.log('GGUF import, adaptation and export verified.', end.models.jobs[0])
  }
  assert.deepEqual(errors, [])
  console.log(
    'Browser checks passed. First and second success rates',
    initial.run.latest.success,
    latest.run.latest.success,
  )
} finally {
  await browser?.close()
  server.stdin.end('\n')
  await done
  await rm(data, { recursive: true, force: true })
}
