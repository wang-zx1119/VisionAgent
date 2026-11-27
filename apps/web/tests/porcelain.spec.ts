import { mkdir, writeFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { expect, test, type Page } from '@playwright/test'

test.beforeEach(async ({ page }) => {
  await page.addInitScript(() => {
    if (localStorage.getItem('va.locale')===null) localStorage.setItem('va.locale', JSON.stringify('zh'))
  })
})

const shots=resolve(import.meta.dirname,'../../../var/step4-screens')
const capture=(page:Page,name:string)=>page.screenshot({path:resolve(shots,name+'.png')})

test('Porcelain viewports, local fonts, persistent themes and component preview',async({page})=>{
  const evidence=[]
  for(const [width,height] of [[1440,900],[1920,1080],[2560,1440],[860,720],[460,760]]) {
    await page.setViewportSize({width,height})
    await page.goto('/')
    await expect(page.getByRole('heading',{name:'今天想探索什么？'})).toBeVisible()
    await expect(page.getByText('引擎在线')).toBeVisible()
    await expect(page.locator('.quick-actions').getByRole('button',{name:'实例分割'})).toBeVisible()
    const geometry=await page.evaluate(async()=>{
      await document.fonts.load('600 48px "Noto Serif SC"','今天想探索什么？')
      await document.fonts.ready
      const field=document.querySelector('.home-content .composer')!.getBoundingClientRect()
      const main=document.querySelector('.main-area')!.getBoundingClientRect()
      return {width:innerWidth,height:innerHeight,dpr:devicePixelRatio,visualScale:visualViewport?.scale,
        composer:{x:field.x,y:field.y,width:field.width,height:field.height},mainWidth:main.width,
        pageWidth:document.documentElement.scrollWidth,
        localSerif:document.fonts.check('600 48px "Noto Serif SC"','今天想探索什么？')}
    })
    evidence.push(geometry)
    expect(geometry.width).toBe(width)
    expect(geometry.visualScale).toBe(1)
    expect(geometry.pageWidth).toBeLessThanOrEqual(width)
    expect(geometry.localSerif).toBe(true)
    if(width>=1440)expect(geometry.composer.width).toBeGreaterThanOrEqual(760)
    await capture(page,`home-${width}x${height}`)
  }
  await mkdir(shots,{recursive:true})
  await writeFile(resolve(shots,'viewports.json'),JSON.stringify(evidence,null,2)+'\n')
  await page.getByRole('button',{name:'切换资源管理器'}).click()
  await expect(page.locator('.explorer-panel')).toBeVisible()
  await page.getByRole('button',{name:'切换资源管理器'}).click()
  await expect(page.locator('.explorer-panel')).toBeHidden()

  await page.setViewportSize({width:1440,height:900})
  await page.goto('/?components')
  await expect(page.getByRole('heading',{name:'Porcelain 组件'})).toBeVisible()
  await capture(page,'component-gallery-light')
  await page.getByRole('button',{name:'Dark'}).click()
  await page.reload()
  await expect(page.locator('html')).toHaveAttribute('data-theme','dark')
  await capture(page,'component-gallery-dark')
  await page.getByRole('button',{name:'打开对话框'}).click()
  await expect(page.getByRole('dialog',{name:'组件对话框'})).toBeVisible()
  await page.keyboard.press('Escape')
  await expect(page.getByRole('dialog',{name:'组件对话框'})).toBeHidden()
  await page.getByRole('button',{name:'设置',exact:true}).click()
  await page.getByRole('combobox',{name:'语言'}).selectOption('en')
  await expect(page.getByRole('heading',{name:'Settings',exact:true})).toBeVisible()
  await page.getByRole('combobox',{name:'Theme'}).selectOption('light')
  await page.getByRole('button',{name:'Home',exact:true}).click()
  await expect(page.getByRole('heading',{name:'What would you like to explore?'})).toBeVisible()
})

test('plan version, node inspection, replay and resource telemetry',async({page,request})=>{
  const created=await request.post('/api/sessions',{data:{title:'计划版本验收'}})
  const {id}=await created.json()
  const base='/api/sessions/'+id
  const media=await request.post(base+'/media?filename=sample.mp4',{
    data:await (await request.get('/examples/sample.mp4')).body(),
  })
  expect(media.ok()).toBe(true)
  const {id:artifact}=await media.json()
  const response=await request.post(base+'/tasks',{data:{prompt:'提取代表帧并检查图像尺寸',input_ids:[artifact],
    plan:{goal:'提取代表帧',nodes:[
      {id:'metadata',tool:'media_metadata',parameters:{artifact_id:artifact}},
      {id:'frame',tool:'extract_frame',parameters:{artifact_id:artifact,frame:9000}},
      {id:'read',tool:'media_metadata',parameters:{artifact_id:{$artifact:{node:'frame',kind:'image'}}}},
    ]},
  }})
  expect(response.ok()).toBe(true)
  await page.addInitScript(session=>localStorage.setItem('va.session-id',JSON.stringify(session)),id)
  await page.goto('/')
  await page.getByRole('navigation',{name:'历史任务'}).getByRole('button',{name:'提取代表帧并检查图像尺寸'}).click()
  await expect(page.locator('.status-pill')).toHaveText('已完成')
  await page.getByRole('tab',{name:'工作流',exact:true}).click()
  await expect(page.locator('.analysis-node')).toHaveCount(3)
  await page.locator('.analysis-node').filter({has:page.getByText('frame',{exact:true})}).click()
  await expect(page.getByText('输出文件',{exact:true}).last()).toBeVisible()
  await expect(page.locator('.node-inspector')).toContainText('frame-30.png')
  await page.getByRole('combobox',{name:'计划版本'}).selectOption('1')
  await expect(page.locator('.node-inspector')).toContainText('outside the video duration')
  await page.getByRole('combobox',{name:'计划版本'}).selectOption('latest')
  await page.getByRole('button',{name:'重跑节点及下游'}).click()
  await expect(page.locator('.status-pill')).toHaveText('已完成')
  await expect(page.locator('.node-inspector')).toContainText('frame-30.png')
  await capture(page,'workflow-replan')
  await page.getByRole('button',{name:'资源检查器',exact:true}).click()
  await expect(page.getByRole('heading',{name:'调度与队列'})).toBeVisible()
  await expect(page.getByText(/CPU 2 · GPU 1 · API 1/)).toBeVisible()
  await capture(page,'resources')
})
