import { useState } from 'react'
import { Check, FileImage, Moon, PanelTop, Play, Search, Sun, X } from 'lucide-react'
import type { Theme } from './panels'
import { useCopy } from './locale'

export function ComponentGallery({theme,setTheme}:{theme:Theme;setTheme:(value:Theme)=>void}) {
  const t=useCopy()
  const [tab,setTab]=useState('viewer')
  const [attached,setAttached]=useState(true)
  const [dialog,setDialog]=useState(false)
  const [value,setValue]=useState('')
  return <article className="settings-page component-gallery">
    <header><PanelTop size={22}/><h1>{t('Porcelain 组件','Porcelain components')}</h1><span className="spacer"/>
      <button className="secondary" onClick={()=>setTheme(theme==='dark'?'light':'dark')}>
        {theme==='dark'?<Sun size={15}/>:<Moon size={15}/>} {theme==='dark'?'Light':'Dark'}
      </button>
    </header>
    <section><h2>{t('色彩','Colors')}</h2><div className="color-swatches">{['base','layer','panel','border','ink','muted','mineral-500','accent','active','good-base'].map(token=>
      <figure key={token}><span style={{background:'var(--'+token+')'}}/><figcaption>{token}</figcaption></figure>)}</div></section>
    <section><h2>{t('输入与操作','Inputs and actions')}</h2>
      <div className="gallery-row">
        <button className="primary" onClick={()=>setDialog(true)}><Play size={14}/>{t('打开对话框','Open dialog')}</button>
        <button className="secondary" onClick={()=>{setValue('');setAttached(true)}}>{t('重置','Reset')}</button>
        <button className="secondary" disabled>{t('不可用','Unavailable')}</button>
        <button className="icon-button" aria-label={t('删除附件','Remove attachment')} title={t('删除附件','Remove attachment')} onClick={()=>setAttached(false)}><X size={15}/></button>
      </div>
      <div className="composer gallery-composer"><label className="gallery-field"><Search size={14}/>
        <input aria-label={t('搜索预览','Search preview')} placeholder={t('搜索文件或任务','Search files or tasks')} value={value} onChange={event=>setValue(event.target.value)}/></label>
        <textarea aria-label={t('任务输入预览','Task input preview')} placeholder={t('描述你想分析的内容…','Describe what to analyze…')} rows={2}/>
        <div className="gallery-row">{attached&&<button className="secondary" onClick={()=>setAttached(false)}><FileImage size={14}/>room.jpg <X size={12}/></button>}
          <select aria-label={t('推理质量预览','Inference quality preview')}><option>Balanced</option><option>Fast</option><option>Precise</option></select></div>
      </div>
    </section>
    <section><h2>{t('面板与状态','Panels and states')}</h2><div className="editor-tabs" role="tablist" aria-label={t('组件标签页','Component tabs')}>
      {['viewer','logs'].map(item=><div className="tab" data-selected={tab===item} key={item}>
        <button role="tab" aria-selected={tab===item} onClick={()=>setTab(item)}>{item==='viewer'?t('视图','Viewer'):t('日志','Logs')}</button></div>)}
      </div>
      <div className="gallery-row"><span className="status-pill" data-state="completed"><Check size={13}/> {t('已完成','Completed')}</span>
        <span className="status-pill" data-state="running">{t('运行中','Running')}</span><span className="status-pill" data-state="paused">{t('已暂停','Paused')}</span>
        <span className="status-pill" data-state="failed">{t('失败','Failed')}</span></div>
      {tab==='viewer'?<p className="muted">{value?t('搜索预览 · ','Search preview · ')+value:t('请选择工作区中的文件。','Select a file in the workspace.')}</p>:<pre className="muted">[Studio] Viewer ready</pre>}
    </section>
    {dialog&&<div className="palette-overlay" onMouseDown={()=>setDialog(false)}><section role="dialog" aria-modal="true" aria-label={t('组件对话框','Component dialog')}
      className="sample-dialog" onMouseDown={event=>event.stopPropagation()} onKeyDown={event=>{if(event.key==='Escape')setDialog(false)}}>
      <p>{t('确认之后返回组件预览。','Confirm to return to the component preview.')}</p><button autoFocus className="primary" onClick={()=>setDialog(false)}>{t('确定','OK')}</button>
    </section></div>}
  </article>
}
