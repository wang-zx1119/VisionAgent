import { resolve } from 'node:path'
import { expect, test } from '@playwright/test'

const fixture = (file: string) => resolve(import.meta.dirname, '../../../examples', file)

test.beforeEach(async ({ page }) => {
  await page.addInitScript(() => localStorage.setItem('va.locale', JSON.stringify('zh')))
  await page.goto('/')
  await expect(page.getByText('引擎在线')).toBeVisible()
  await expect(page.getByText('测试 Provider', { exact: true }).first()).toBeVisible()
  await page.getByRole('button', { name: '新建会话' }).click()
  await expect(page.getByRole('button', { name: '新会话', exact: true }).first()).toBeVisible()
})

test('image upload, SSE, visual results, export and history', async ({ page }) => {
  await expect(page.getByRole('heading', { name: '今天想探索什么？' })).toBeVisible()
  await page.locator('input[type=file]').setInputFiles(fixture('sample.jpg'))
  await expect(page.getByRole('img', { name: 'sample.jpg' })).toBeVisible()
  await page.getByRole('textbox', { name: '分析指令' }).fill('识别并统计图片中的所有物体')
  const sse = page.waitForResponse(response => response.url().endsWith('/events') &&
    (response.headers()['content-type'] ?? '').includes('text/event-stream'))
  await page.getByRole('button', { name: '运行分析' }).click()
  await sse
  await expect(page.getByText('目标检测与计数')).toBeVisible()
  await expect(page.getByText('已完成', { exact: true })).toBeVisible()
  await expect(page.getByText('2 个目标')).toBeVisible()
  await expect(page.getByRole('img', { name: '目标检测可视化' })).toBeVisible()
  await page.getByRole('button', { name: '原图', exact: true }).click()
  await expect(page.getByRole('img', { name: '检测源图' })).toBeVisible()
  await page.getByRole('button', { name: '检测图', exact: true }).click()
  await page.getByText('结构化检测结果').click()
  await expect(page.getByRole('cell', { name: 'cat' })).toBeVisible()
  const download = page.waitForEvent('download')
  await page.getByRole('link', { name: 'detections.json' }).click()
  expect((await download).suggestedFilename()).toBe('detections.json')
  await expect(page.getByRole('link', { name: 'analysis-report.txt' })).toBeVisible()
  await page.locator('.editor-pane').first().evaluate(node => { node.scrollTop = 0 })
  await page.screenshot({ path: resolve(import.meta.dirname, '../../../var/studio-acceptance.png') })
  await page.reload()
  await page.getByRole('navigation', { name: '历史任务' }).getByRole('button', {
    name: '识别并统计图片中的所有物体',
  }).click()
  await expect(page.getByText('2 个目标')).toBeVisible()
})

test('category-specific plan and validated arguments', async ({ page }) => {
  await page.getByRole('button', { name: /指定类别检测/ }).click()
  await expect(page.getByRole('img', { name: 'sample.jpg' })).toBeVisible()
  await page.getByRole('button', { name: '运行分析' }).click()
  await expect(page.getByText('1 个目标')).toBeVisible()
  await page.getByText('目标检测与计数').click()
  await expect(page.locator('.trace-list pre')).toContainText('"person"')
})

test('video preview, timestamp extraction and actual detection', async ({ page }) => {
  await page.getByRole('button', { name: /视频帧分析/ }).click()
  const video = page.locator('video')
  await expect(video).toBeVisible()
  await expect.poll(() => video.evaluate(node => (node as HTMLVideoElement).duration)).toBe(3)
  await page.getByRole('button', { name: '运行分析' }).click()
  await expect(page.getByText('提取视频帧')).toBeVisible()
  await page.getByRole('tab', { name: '视频帧' }).click()
  await expect(page.getByRole('img', { name: 'frame-20.png' })).toBeVisible()
  await page.getByRole('tab', { name: '目标检测' }).click()
  await expect(page.getByRole('img', { name: '目标检测可视化' })).toBeVisible()
  await expect(page.getByText('已完成', { exact: true })).toBeVisible()
})

test('invalid upload and failed tool surface clear errors', async ({ page }) => {
  await page.locator('input[type=file]').setInputFiles({
    name: 'invalid.jpg', mimeType: 'image/jpeg', buffer: Buffer.from('invalid file'),
  })
  await expect(page.getByRole('alert')).toContainText('Image cannot be decoded')
  await page.locator('input[type=file]').setInputFiles(fixture('sample.jpg'))
  await expect(page.getByRole('img', { name: 'sample.jpg' })).toBeVisible()
  await page.getByRole('textbox', { name: '分析指令' }).fill('测试无效参数')
  await page.getByRole('button', { name: '运行分析' }).click()
  await expect(page.getByRole('alert')).toContainText('All requested tool calls failed')
  await expect(page.locator('.status-pill')).toHaveText('失败')
})
