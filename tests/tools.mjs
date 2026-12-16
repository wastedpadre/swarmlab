import {chromium} from 'playwright'
import assert from 'node:assert/strict'
import {readFile} from 'node:fs/promises'
const browser=await chromium.launch({channel:'chrome'})
try {
 const page=await browser.newPage()
 page.setDefaultTimeout(6000)
 page.on('pageerror', e=>console.error(e.message))
 for(const port of [8787,5173]){
  await page.goto('http://127.0.0.1:'+port+'/#tools')
  const heading=page.getByRole('heading',{name:'Tools',exact:true})
  await heading.waitFor()
  console.log(port,await page.locator('nav').innerText())
  for(const width of [320,390,600,921,1050,1366,1500]){
   await page.setViewportSize({width,height:800})
   const extra=await page.evaluate(()=>document.documentElement.scrollWidth-innerWidth)
   assert.equal(extra,0,'Horizontal overflow at '+width)
   assert.ok(await page.locator('nav').evaluate(n=>n.getBoundingClientRect().right <= n.nextElementSibling.getBoundingClientRect().left+1 || n.getBoundingClientRect().top >= n.nextElementSibling.getBoundingClientRect().bottom),'Nav overlap at '+width)
  }
  for(const name of ['Download status','Download README']){
   const [download]=await Promise.all([page.waitForEvent('download'),page.getByText(name,{exact:false}).first().click()])
   const contents=await readFile(await download.path(),'utf8')
   if(name==='Download status')assert.equal(JSON.parse(contents).trainer,'connected')
   else assert.match(contents,/SwarmLab/)
  }
  await page.getByText('Inspect compute usage').click()
  await page.getByRole('dialog').waitFor()
  await page.keyboard.press('Escape')
  await page.locator('.tool-grid a[href="#models"]').click()
  await page.getByRole('heading',{name:'Model automation'}).first().waitFor()
  await page.locator('nav button').filter({hasText:'Tools'}).click()
  await heading.waitFor()
  await page.route('**/api/state*',async route=>{
   const response=await route.fetch()
   const state=await response.json()
   await route.fulfill({response,json:{...state,run:null,runs:[],active:null}})
  })
  await page.reload()
  await heading.waitFor()
  await page.locator('nav button').filter({hasText:'Tools'}).waitFor()
  await page.unrouteAll({behavior:'wait'})
  console.log('passed',port)
 }
} finally {await browser.close()}
