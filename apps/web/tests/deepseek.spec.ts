import { resolve } from 'node:path'
import { expect, test } from '@playwright/test'

test.beforeEach(async ({ page }) => {
  await page.addInitScript(() => {
    if (localStorage.getItem('va.locale')===null) localStorage.setItem('va.locale', JSON.stringify('zh'))
  })
})

test('live DeepSeek plans visual tools and shows results and usage in Studio', async ({ page }) => {
  test.skip(!process.env.VA_LIVE_BROWSER_TEST, 'Requires the budgeted isolated DeepSeek app.')
  test.setTimeout(180_000)
  await page.goto('/')
  await expect(page.getByText('引擎在线')).toBeVisible()
  await page.getByRole('button', {name: '新建会话'}).click()
  await page.getByRole('combobox', {name: '执行模式'}).selectOption('agent')
  await page.locator('input[type=file]').setInputFiles(resolve(import.meta.dirname, '../../../examples/sample.jpg'))
  await expect(page.getByRole('img', {name: 'sample.jpg'})).toBeVisible()
  await page.getByRole('textbox', {name: '分析指令'}).fill('检测附件里的猫，只分割猫，并生成掩码。')
  await page.getByRole('button', {name: '运行分析'}).click()
  await expect(page.getByText('在线 Agent')).toBeVisible()
  await expect(page.locator('.status-pill')).toHaveText('已完成', {timeout: 130_000})
  await expect(page.getByText(/模型用量 · [1-9][0-9]* tokens/)).toBeVisible()
  await page.getByRole('tab', {name:'实例分割',exact:true}).click()
  await expect(page.getByRole('img', {name:'实例分割掩码叠加'})).toBeVisible()
  await page.screenshot({path:resolve(import.meta.dirname,'../../../var/step4-screens/live-agent.png')})
  await page.getByRole('tab', {name:'工作流',exact:true}).click()
  await expect.poll(() => page.locator('.analysis-node').count()).toBeGreaterThanOrEqual(2)
  await page.screenshot({path:resolve(import.meta.dirname,'../../../var/step4-screens/live-dag.png')})
})
