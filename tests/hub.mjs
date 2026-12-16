// Drive the Hub tab against a live server. Usage: node tests/hub.mjs [port]
// Searches Hugging Face for real, opens a repo and downloads only its README,
// so nothing large lands on disk.
import { chromium } from 'playwright'
import assert from 'node:assert/strict'

const port = process.argv[2] || '8787'
const shots = process.env.HUB_SHOTS
const browser = await chromium.launch({ channel: 'chrome' })
try {
  const page = await browser.newPage({ viewport: { width: 1366, height: 900 } })
  page.setDefaultTimeout(20000)
  const errors = []
  page.on('pageerror', (e) => errors.push(e.message))
  await page.goto(`http://127.0.0.1:${port}/#hub`)
  await page.getByRole('heading', { name: 'Model hub', exact: true }).waitFor()
  await page.locator('.hub-card').first().waitFor()
  const first = await page.locator('.hub-card').count()
  assert.ok(first > 20, 'Expected many uncensored results, got ' + first)
  console.log('results', first, await page.locator('.hub-count').innerText())
  if (shots) await page.screenshot({ path: shots + '/hub-grid.png' })

  // Type filter narrows to image generators.
  await page.getByLabel('Model type').selectOption('text-to-image')
  await page.waitForFunction(() =>
    [...document.querySelectorAll('.hub-card .hub-badges b')].every((b) => b.textContent === 'Text to image'),
  )
  const images = await page.locator('.hub-card').count()
  assert.ok(images > 0)
  console.log('text-to-image', images)

  // Load more appends without duplicates.
  const search = (fn) => Promise.all([page.waitForResponse((r) => r.url().includes('/api/hub/search')), fn()])
  await search(() => page.getByLabel('Model type').selectOption(''))
  await page.waitForTimeout(100)
  const before = await page.locator('.hub-card').count()
  await search(() => page.getByRole('button', { name: 'Load more' }).click())
  await page.waitForFunction((n) => document.querySelectorAll('.hub-card').length > n, before)
  console.log('before load more', before)
  const ids = await page.locator('.hub-card .hub-name').allInnerTexts()
  assert.equal(new Set(ids).size, ids.length, 'Duplicate cards after Load more')
  console.log('after load more', ids.length)

  // Open a repo and queue its README, then cancel.
  await page.locator('.hub-card').first().click()
  await page.locator('.hub-files li').first().waitFor()
  if (shots) await page.screenshot({ path: shots + '/hub-detail.png' })
  await page.getByLabel('Filter files').fill('README')
  await page.locator('.hub-files input[type=checkbox]').first().check()
  await page.getByRole('button', { name: /^Download 1/ }).click()
  await page.locator('.hub-notice').waitFor()
  await page.keyboard.press('Escape')
  await page.locator('.hub-downloads li').first().waitFor()
  await page.waitForFunction(() => document.querySelector('.hub-downloads li')?.dataset.status === 'done')
  console.log('download', await page.locator('.hub-downloads li').first().innerText())

  for (const width of [360, 768, 1500]) {
    await page.setViewportSize({ width, height: 900 })
    const extra = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)
    assert.equal(extra, 0, 'Horizontal overflow at ' + width)
  }
  if (shots) {
    await page.setViewportSize({ width: 390, height: 900 })
    await page.screenshot({ path: shots + '/hub-mobile.png' })
  }
  assert.deepEqual(errors, [])
  console.log('passed')
} finally {
  await browser.close()
}
