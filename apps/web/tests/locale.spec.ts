import { resolve } from 'node:path'
import { expect, test } from '@playwright/test'

test.use({locale:'zh-CN', viewport:{width:1440,height:900}})
const screenshot=(name:string)=>resolve(import.meta.dirname,'../../../var/localization-qa',name+'.png')

test('English is the default and explicit language choices persist', async ({page})=>{
  await page.goto('/')
  const heading=page.getByRole('heading',{name:'What would you like to explore?'})
  await expect(heading).toBeVisible()
  await expect(page.locator('html')).toHaveAttribute('lang','en')
  await expect(page.getByText('From visual perception to spatial intelligence.')).toBeVisible()
  await expect(page.getByText('Engine online')).toBeVisible()
  expect(await page.evaluate(()=>navigator.language)).toBe('zh-CN')
  const typography=await heading.evaluate(async node=>{
    await document.fonts.load('600 48px Newsreader',node.textContent??'')
    const style=getComputedStyle(node)
    return {font:style.fontFamily,lineHeight:parseFloat(style.lineHeight),width:node.getBoundingClientRect().width,
      fontLoaded:[...document.fonts].some(face=>face.family==='Newsreader'&&face.status==='loaded')}
  })
  expect(typography.font).toMatch(/^Newsreader/)
  expect(typography.fontLoaded).toBe(true)
  expect(typography.lineHeight).toBeGreaterThan(48)
  expect(typography.width).toBeGreaterThanOrEqual(760)
  await page.screenshot({path:screenshot('home-en')})

  await page.getByRole('button',{name:'Settings',exact:true}).click()
  const language=page.getByRole('combobox',{name:'Language',exact:true})
  await expect(language.locator('option')).toHaveText(['English','简体中文'])
  await expect(language).toHaveValue('en')
  await language.selectOption('zh')
  await expect(page.locator('html')).toHaveAttribute('lang','zh-CN')
  await expect(page.getByRole('combobox',{name:'语言',exact:true})).toHaveValue('zh')
  await page.reload()
  await expect(page.getByRole('heading',{name:'今天想探索什么？'})).toBeVisible()
  await expect(page.locator('html')).toHaveAttribute('lang','zh-CN')
  await page.getByRole('button',{name:'设置',exact:true}).click()
  await page.getByRole('combobox',{name:'语言',exact:true}).selectOption('en')
  await page.reload()
  await expect(heading).toBeVisible()
  await expect(page.locator('html')).toHaveAttribute('lang','en')
})

test('English workspace shows a real local detection and translates its controls', async ({page})=>{
  await page.goto('/')
  await page.getByRole('button',{name:'Detect and count',exact:true}).click()
  await expect(page.getByRole('textbox',{name:'Analysis prompt'})).toHaveValue('Detect and count all objects in the image')
  await expect(page.locator('.composer').getByText('sample.jpg')).toBeVisible()
  await page.getByRole('button',{name:'Run analysis',exact:true}).click()
  await expect(page.locator('.status-pill')).toHaveText('Completed',{timeout:60000})
  await expect(page.getByRole('img',{name:'Object detection overlay'})).toBeVisible()
  await expect(page.getByText('Completed visual analysis')).toBeVisible()
  await page.screenshot({path:screenshot('workspace-en')})
  await page.getByRole('tab',{name:'Workflow',exact:true}).click()
  await expect(page.getByRole('combobox',{name:'Plan version'})).toBeVisible()
  await page.getByRole('button',{name:'Resource inspector',exact:true}).click()
  await expect(page.getByRole('heading',{name:'Scheduler and queue'})).toBeVisible()
})
