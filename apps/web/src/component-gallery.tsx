import { useState } from 'react'
import { Check, FileImage, Moon, PanelTop, Play, Search, Sun, X } from 'lucide-react'
import type { Theme } from './panels'

export function ComponentGallery({theme,setTheme}:{theme:Theme;setTheme:(value:Theme)=>void}) {
  const [tab,setTab]=useState('视图')
  const [attached,setAttached]=useState(true)
  const [dialog,setDialog]=useState(false)
  const [value,setValue]=useState('')
  return <article className="settings-page component-gallery">
    <header><PanelTop size={22}/><h1>Porcelain 组件</h1><span className="spacer"/>
      <button className="secondary" onClick={()=>setTheme(theme==='dark'?'light':'dark')}>
        {theme==='dark'?<Sun size={15}/>:<Moon size={15}/>} {theme==='dark'?'Light':'Dark'}
      </button>
    </header>
    <section><h2>色彩</h2><div className="color-swatches">{['base','layer','panel','border','ink','muted','mineral-500','accent','active','good-base'].map(token=>
      <figure key={token}><span style={{background:'var(--'+token+')'}}/><figcaption>{token}</figcaption></figure>)}</div></section>
    <section><h2>输入与操作</h2>
      <div className="gallery-row">
        <button className="primary" onClick={()=>setDialog(true)}><Play size={14}/>打开对话框</button>
        <button className="secondary" onClick={()=>{setValue('');setAttached(true)}}>重置</button>
        <button className="secondary" disabled>不可用</button>
        <button className="icon-button" aria-label="删除附件" title="删除附件" onClick={()=>setAttached(false)}><X size={15}/></button>
      </div>
      <div className="composer gallery-composer"><label className="gallery-field"><Search size={14}/>
        <input aria-label="搜索预览" placeholder="搜索文件或任务" value={value} onChange={event=>setValue(event.target.value)}/></label>
        <textarea aria-label="任务输入预览" placeholder="描述你想分析的内容…" rows={2}/>
        <div className="gallery-row">{attached&&<button className="secondary" onClick={()=>setAttached(false)}><FileImage size={14}/>room.jpg <X size={12}/></button>}
          <select aria-label="推理质量预览"><option>Balanced</option><option>Fast</option><option>Precise</option></select></div>
      </div>
    </section>
    <section><h2>面板与状态</h2><div className="editor-tabs" role="tablist" aria-label="组件标签页">
      {['视图','日志'].map(item=><div className="tab" data-selected={tab===item} key={item}>
        <button role="tab" aria-selected={tab===item} onClick={()=>setTab(item)}>{item}</button></div>)}
      </div>
      <div className="gallery-row"><span className="status-pill" data-state="completed"><Check size={13}/> 已完成</span>
        <span className="status-pill" data-state="running">运行中</span><span className="status-pill" data-state="paused">已暂停</span>
        <span className="status-pill" data-state="failed">失败</span></div>
      {tab==='视图'?<p className="muted">{value?'搜索预览 · '+value:'请选择工作区中的文件。'}</p>:<pre className="muted">[Studio] Viewer ready</pre>}
    </section>
    {dialog&&<div className="palette-overlay" onMouseDown={()=>setDialog(false)}><section role="dialog" aria-modal="true" aria-label="组件对话框"
      className="sample-dialog" onMouseDown={event=>event.stopPropagation()} onKeyDown={event=>{if(event.key==='Escape')setDialog(false)}}>
      <p>确认之后返回组件预览。</p><button autoFocus className="primary" onClick={()=>setDialog(false)}>确定</button>
    </section></div>}
  </article>
}
