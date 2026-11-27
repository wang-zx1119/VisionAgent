import { resolve } from 'node:path'
import { expect, test } from '@playwright/test'

test.beforeEach(async ({ page }) => {
  await page.addInitScript(() => {
    if (localStorage.getItem('va.locale')===null) localStorage.setItem('va.locale', JSON.stringify('zh'))
  })
})

test('benchmark viewer loads measured rows and downloads a scoped report', async ({ page, request }) => {
  const response = await request.get('/api/benchmarks')
  expect(response.ok()).toBeTruthy()
  const evidence = await response.json()
  expect(evidence.rows.length).toBeGreaterThan(3)
  await page.setViewportSize({width:1440,height:900})
  await page.goto('/')
  await page.getByRole('button',{name:'基准测试',exact:true}).click()
  await expect(page.getByRole('heading',{name:'基准测试'})).toBeVisible()
  await expect(page.getByText('torch_cpu',{exact:false}).first()).toBeVisible()
  await page.getByRole('combobox',{name:'实验分组'}).selectOption('RTX 3060 scheduler comparison')
  await expect(page.getByRole('cell',{name:/resource-aware/})).toBeVisible()
  const download=page.waitForEvent('download')
  await page.getByRole('link',{name:'Backend microbenchmark'}).click()
  expect((await download).suggestedFilename()).toBe('inference.json')
  await page.screenshot({path:resolve(import.meta.dirname,'../../../var/step4-screens/benchmark.png')})
})
