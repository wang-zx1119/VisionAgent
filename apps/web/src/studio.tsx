import { lazy, Suspense, useEffect, useRef, useState, type FormEvent, type PointerEvent, type ReactNode } from 'react'
import Markdown from 'react-markdown'
import {
  Activity, ArrowRight, BarChart3, Boxes, ChevronDown, ChevronRight, CircleAlert, Cpu, File, FileImage,
  Files, Film, GitBranch, HardDrive, History, Home, Layers, Maximize2, Minimize2, PanelBottom, Pause, Play,
  PanelLeftClose, PanelRightClose, Paperclip, Pencil, Plus, ScanLine, Search, Send, Settings,
  SlidersHorizontal, Square, Terminal, X,
} from 'lucide-react'
import {
  api, json, sessionRoute, taskRoute, terminal, type Artifact, type GraphSnapshot, type Profile, type Session, type System, type Task, type Trace,
} from './api'
import { ModelsPanel, PreferencesPanel, type Theme } from './panels'
import { FileLink, SplitIcon, Viewer, type Tab } from './viewers'
import { useTrace } from './useTrace'
import { Resources } from './resources'
import { ComponentGallery } from './component-gallery'
import { BenchmarkPanel } from './benchmark'
import { LocaleContext, useCopy, type Locale } from './locale'

const WorkflowEditor = lazy(()=>import('./workflow'))

const presets = [
  { icon:ScanLine,title:'检测与计数',en:'Detect and count',prompt:'识别并统计图片中的所有物体',promptEn:'Detect and count all objects in the image',file:'sample.jpg' },
  { icon:FileImage,title:'指定类别检测',en:'Detect people',prompt:'只检测图片中的人物',promptEn:'Detect only people in the image',file:'sample.jpg' },
  { icon:Film,title:'视频帧分析',en:'Analyze a video frame',prompt:'提取视频第 1 秒的画面并检测物体',promptEn:'Extract the frame at 1 second and detect objects',file:'sample.mp4' },
]
const statusNames:Record<string,[string,string]> = { pending:['排队中','Queued'],running:['执行中','Running'],paused:['已暂停','Paused'],completed:['已完成','Completed'],failed:['失败','Failed'],cancelled:['已取消','Cancelled'] }
const tools:Record<string,[string,string]> = { detect_objects:['目标检测与计数','Detect and count objects'],extract_frame:['提取视频帧','Extract video frame'],
  media_metadata:['读取媒体信息','Read media metadata'],detect_open_vocab:['开放词汇检测','Open-vocabulary detection'],segment_instances:['实例分割','Segment instances'],
  estimate_depth:['相对深度估计','Estimate relative depth'],make_point_cloud:['生成点云','Generate point cloud'],track_video:['追踪与计数','Track and count'],
  reconstruct_scene:['多视角重建','Reconstruct multiple views'],train_inspection:['训练正常参考','Train normal reference'],inspect_samples:['异常质检','Inspect anomalies'],
  create_dataset:['创建数据集','Create dataset'],auto_label_dataset:['批量标注','Label in batch'],export_dataset:['导出数据集','Export dataset'] }
const resultNames:Record<string,[string,string]> = { detections:['目标检测','Detections'],mask:['实例分割','Instance segmentation'],depth:['相对深度','Relative depth'],point_cloud:['三维点云','3D point cloud'],
  video:['视频分析','Video analysis'],inspection:['异常质检','Anomaly inspection'],dataset:['数据集','Dataset'],frame:['视频帧','Video frame'],image:['图像结果','Image result'],table:['分析表','Analysis table'],report:['报告','Report'] }

const demoNames:Record<string,[string,string]> = {
  objects:['开放词汇检测与实例分割','Open-vocabulary detection and instance segmentation'],
  traffic:['交通流量与视频追踪','Traffic analysis and video tracking'],
  room:['室内空间与三维点云','Indoor geometry and 3D point clouds'],
  sfm:['多视角稀疏重建','Sparse multi-view reconstruction'],
  inspection:['工业异常质检','Industrial anomaly inspection'],
  dataset:['批量标注与数据集导出','Batch annotation and dataset export'],
  nearest:['最近三个物体的独立点云','Individual point clouds for the three nearest objects'],
}

function copyName(t:(zh:string,en:string)=>string, names:Record<string,[string,string]>, key:string, fallback=key) {
  const label=names[key]
  return label?t(...label):fallback
}

type Demo = { id:string;title:string;files:{name:string;url:string}[];ready:boolean }
type ToolSpec = { id:string;name:string;description:string;input_schema:{properties?:Record<string,{description?:string;default?:unknown}>;required?:string[]} }
type Output = 'output' | 'trace' | 'logs' | 'errors'
type SearchHits = { tasks:{id:string;session_id:string;prompt:string}[];artifacts:(Artifact&{session_id:string})[] }

function saved<T>(key:string, fallback:T):T {
  try {return JSON.parse(localStorage.getItem('va.'+key)??'null')??fallback} catch {return fallback}
}
function useSaved<T>(key:string, fallback:T) {
  const [value,setValue]=useState<T>(()=>saved(key,fallback))
  useEffect(()=>{localStorage.setItem('va.'+key,JSON.stringify(value))},[key,value])
  return [value,setValue] as const
}
function resizer(set:(value:number)=>void,value:number,sign=1,vertical=false) {
  const p=(event:PointerEvent)=>vertical?event.clientY:event.clientX
  return {
    role:'separator', 'aria-orientation':(vertical?'horizontal':'vertical') as 'horizontal'|'vertical',
    onPointerDown:(event:PointerEvent<HTMLDivElement>)=>{
      const element=event.currentTarget
      element.dataset.dragPosition=String(p(event))
      element.dataset.dragSize=String(value)
      element.setPointerCapture(event.pointerId)
    },
    onPointerMove:(event:PointerEvent<HTMLDivElement>)=>{
      const element=event.currentTarget
      if(element.hasPointerCapture(event.pointerId)) {
        const next=Number(element.dataset.dragSize)+sign*(p(event)-Number(element.dataset.dragPosition))
        set(Math.max(vertical?100:170,Math.min(vertical?420:560,next)))
      }
    },
  }
}

function Brand({ iconOnly=false }: {iconOnly?:boolean}) {
  return <span className="brand">
    <svg width="24" height="24" viewBox="0 0 24 24" aria-hidden="true"><path d="M3 5.5 12 21 21 5.5h-5.2L12 12.3 8.2 5.5H3Z"
      fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinejoin="round"/><circle cx="12" cy="4" r="1.5" fill="currentColor"/></svg>
    {!iconOnly&&<strong>VisionAgent <span>Studio</span></strong>}</span>
}

function IconButton({label,children,onClick,active=false}:{label:string;children:ReactNode;onClick:()=>void;active?:boolean}) {
  return <button type="button" className="icon-button" aria-label={label} title={label} data-selected={active} onClick={onClick}>{children}</button>
}

function TraceList({events}:{events:Trace[]}) {
  const t=useCopy()
  const outcomes=new Map(events.filter(e=>e.type==='tool_result'||e.type==='tool_error').map(e=>[e.payload.call_id,e]))
  return <div className="trace-list">{events.filter(e=>e.type==='tool_started').map(e=>{
    const outcome=outcomes.get(e.payload.call_id)
    const progress=events.filter(p=>p.type==='progress'&&p.payload.name===e.payload.name).at(-1)
    return <details key={e.id}>
      <summary><span className={'dot '+(outcome?.type==='tool_error'?'bad':outcome?'ok':'')}/>
        <span>{copyName(t, tools, e.payload.name??'')}</span><small>{outcome?.payload.elapsed_ms!==undefined?
          `${outcome.payload.elapsed_ms} ms`:outcome?.type==='tool_error'?t('失败','Failed'):
          progress?`${progress.payload.done}/${progress.payload.total}`:t('运行中','Running')}</small></summary>
      <pre>{e.payload.arguments}</pre>{outcome?.payload.error&&<p className="error-text">{outcome.payload.error}</p>}
    </details>
  })}</div>
}

export function Studio() {
  const [theme,setTheme]=useSaved<Theme>('theme','light')
  const [mode,setMode]=useSaved<'workflow'|'agent'>('mode','workflow')
  const [profile,setProfile]=useSaved<Profile>('profile','balanced')
  const [traceRevision,setTraceRevision]=useState(0)
  const [graph,setGraph]=useState<GraphSnapshot|null>(null)
  const [preset,setPreset]=useState<string>()
  const [preview,setPreview]=useState<Demo|null>(null)
  const [locale,setLocale]=useSaved<Locale>('locale','en')
  const [left,setLeft]=useSaved('explorer',true)
  const [right,setRight]=useSaved('agent',true)
  const [leftWidth,setLeftWidth]=useSaved('explorerWidth',232)
  const [rightWidth,setRightWidth]=useSaved('agentWidth',340)
  const [outHeight,setOutHeight]=useSaved('outHeight',165)
  const [splitWidth,setSplitWidth]=useSaved('splitWidth',420)
  const [output,setOutput]=useSaved<Output|null>('output',null)
  const [outputFilter,setOutputFilter]=useState('')
  const [outputSince,setOutputSince]=useState(0)
  const [view,setView]=useState(()=>new URLSearchParams(location.search).has('components')?'components':'home')
  const [mobileLeft,setMobileLeft]=useState(false)
  const [mobileRight,setMobileRight]=useState(false)
  const [palette,setPalette]=useState(false)
  const [filter,setFilter]=useState('')
  const [searchHits,setSearchHits]=useState<SearchHits>()
  const [maximized,setMaximized]=useState(false)
  const [system,setSystem]=useState<System|null>(null)
  const [sessions,setSessions]=useState<Session[]>([])
  const [session,setSession]=useState<Session|null>(null)
  const [sessionTitle,setSessionTitle]=useState<string|null>(null)
  const [tasks,setTasks]=useState<Task[]>([])
  const [selected,setSelected]=useState<Task|null>(null)
  const [artifacts,setArtifacts]=useState<Artifact[]>([])
  const [tabs,setTabs]=useState<Tab[]>([])
  const [activeTab,setActiveTab]=useState('')
  const [split,setSplit]=useState('')
  const [prompt,setPrompt]=useState('')
  const [pending,setPending]=useState<Artifact[]>([])
  const [toolList,setTools]=useState<ToolSpec[]>([])
  const [tool,setTool]=useState('')
  const [params,setParams]=useState('{}')
  const [demos,setDemos]=useState<Demo[]>([])
  const [showDemos,setShowDemos]=useState(false)
  const [error,setError]=useState('')
  const [busy,setBusy]=useState(false)
  const [loading,setLoading]=useState(true)
  const file = useRef<HTMLInputElement>(null)
  const {events,reconnecting}=useTrace(selected,traceRevision)
  const newest=events.filter(event=>event.type==='status').at(-1)?.payload
  const status=newest?.status??selected?.status
  const active=status==='pending'||status==='running'
  const failure=status==='failed'?(newest?.error??selected?.error):null
  const phase=events.filter(event=>event.type==='status'&&event.payload.status==='pending').at(-1)?.id??0
  const answer=newest?.answer??selected?.answer??events.filter(e=>e.id>phase&&e.type==='text').map(e=>e.payload.delta??'').join('')
  const outputs=events.filter(e=>e.type==='tool_result'&&e.payload.result)
  const report=events.filter(e=>e.type==='report').at(-1)?.payload.artifact
  const testMode=system?.provider.mode==='test'
  const usage=events.filter(event=>event.type==='usage').map(event=>event.payload)
  const metered=usage.some(row=>typeof row.estimated_peak_cny==='number')
  const usedTokens=usage.reduce((sum,row)=>sum+(row.total_tokens??0),0)
  const estimatedCny=usage.reduce((sum,row)=>sum+(row.estimated_peak_cny??0),0)
  const isGraph=!!selected&&selected.provider!=='test'
  const workflowOpen=activeTab==='workflow'&&isGraph
  const current=tabs.find(tab=>tab.id===activeTab)
  const canRun=mode==='agent'?system?.provider.llm_ready&&!testMode:!!tool||!!preset||testMode
  const other=tabs.find(tab=>tab.id===split)
  const t=(cn:string,en:string)=>locale==='zh'?cn:en
  const tabTitle=(tab:Tab)=>tab.result?copyName(t,resultNames,tab.result.kind):tab.title
  const demoTitle=(demo:Demo)=>copyName(t,demoNames,demo.id,demo.title)
  const refreshSystem=()=>api<System>('/system').then(setSystem).catch(error=>setError(error.message))

  useEffect(()=>{document.documentElement.dataset.theme=theme},[theme])
  useEffect(()=>{document.documentElement.lang=locale==='zh'?'zh-CN':'en'},[locale])
  useEffect(()=>{
    Promise.all([refreshSystem(),api<Session[]>('/sessions').then(rows=>{
      setSessions(rows)
      setSession(rows.find(row=>row.id===saved('session-id',''))??rows[0]??null)
    })])
      .catch(error=>setError(error.message)).finally(()=>setLoading(false))
    api<ToolSpec[]>('/tools').then(setTools).catch(()=>{})
    api<Demo[]>('/demos').then(setDemos).catch(()=>{})
  },[])
  useEffect(()=>{
    if(!session)return
    localStorage.setItem('va.session-id',JSON.stringify(session.id))
    let ignore=false
    const path=sessionRoute(session.id)
    Promise.all([api<Task[]>(path+'/tasks'),api<Artifact[]>(path+'/artifacts')])
      .then(([rows,files])=>{if(!ignore){setTasks(rows);setArtifacts(files)}}).catch(error=>{if(!ignore)setError(error.message)})
    return()=>{ignore=true}
  },[session?.id])
  useEffect(()=>{
    if(!selected||!status||(!terminal(status)&&status!=='paused'))return
    let ignore=false
    api<Task>(taskRoute(selected)).then(row=>{if(!ignore)setTasks(rows=>rows.map(task=>task.id===row.id?row:task))}).catch(()=>{})
    api<Artifact[]>(sessionRoute(selected.session_id)+'/artifacts').then(rows=>{if(!ignore)setArtifacts(rows)}).catch(()=>{})
    void refreshSystem()
    return()=>{ignore=true}
  },[status,selected?.id])
  const graphEvent=events.filter(item=>['plan','node','status','checkpoint_reused'].includes(item.type)).at(-1)?.id
  useEffect(()=>{
    if(!selected||!isGraph)return
    let stale=false
    api<GraphSnapshot>(taskRoute(selected)+'/graph').then(data=>{if(!stale)setGraph(data)}).catch(()=>{})
    return()=>{stale=true}
  },[selected?.id,graphEvent,traceRevision])
  const lastResult=outputs.at(-1)
  useEffect(()=>{
    if(!lastResult?.payload.result)return
    const result=lastResult.payload.result
    const virtual:Tab={id:'r'+lastResult.id,title:result.kind,result}
    setTabs(tabs=>{
      const newTabs=outputs.map(({id,payload})=>({id:'r'+id,title:payload.result!.kind,result:payload.result}))
      return [...tabs,...newTabs.filter(item=>!tabs.some(tab=>tab.id===item.id))]
    })
    if(result.kind!=='table'||outputs.length===1)setActiveTab(current=>current==='workflow'?current:virtual.id)
  },[lastResult?.id])
  useEffect(()=>{
    const keyboard=(event:KeyboardEvent)=>{
      if((event.ctrlKey||event.metaKey)&&(event.key.toLowerCase()==='k'||event.key.toLowerCase()==='p')){
        event.preventDefault();setPalette(value=>!value);setFilter('')
      }
      if(event.key==='Escape'){setPalette(false);setMaximized(false);setPreview(null)}
    }
    window.addEventListener('keydown',keyboard)
    return()=>window.removeEventListener('keydown',keyboard)
  },[])
  useEffect(()=>{
    setSearchHits(undefined)
    if(!palette||!filter.trim())return
    let stale=false
    const timer=setTimeout(()=>{
      api<SearchHits>('/search?q='+encodeURIComponent(filter.trim().slice(0,120)))
        .then(hits=>{if(!stale)setSearchHits(hits)}).catch(()=>{})
    },180)
    return()=>{stale=true;clearTimeout(timer)}
  },[palette,filter])

  function selectSession(item:Session) {
    if(session?.id===item.id)return
    setSession(item);setSelected(null);setTasks([]);setArtifacts([]);setPending([]);setTabs([]);setActiveTab('');setSplit('')
    setSessionTitle(null);setPreset(undefined)
  }
  async function createSession(title=t('新会话','New session')) {
    const row=await api<Session>('/sessions',json({title}))
    setSessions(rows=>[row,...rows])
    selectSession(row)
    return row
  }
  async function operation(work:()=>Promise<void>) {
    setBusy(true);setError('')
    try{await work()}catch(error){setError((error as Error).message)}finally{setBusy(false)}
  }
  async function upload(files:File[],target?:Session) {
    if(files.length+pending.length>12)throw Error(t('每次最多添加 12 个文件。','Attach at most 12 files.'))
    const workspace=target??session??await createSession()
    const result:Artifact[]=[]
    for(const image of files) {
      const item=await api<Artifact>(sessionRoute(workspace.id)+'/media?filename='+encodeURIComponent(image.name),
        {method:'POST',body:image})
      result.push(item)
      setArtifacts(rows=>[item,...rows.filter(row=>row.id!==item.id)])
    }
    return result
  }
  async function exampleFile(entry:{url:string;name:string}) {
    const response=await fetch(entry.url)
    if(!response.ok)throw Error(t('示例素材不可用。','Sample media is unavailable.'))
    return new window.File([await response.blob()],entry.name,{type:response.headers.get('Content-Type')??''})
  }
  function openArtifact(item:Artifact) {
    setArtifacts(rows=>rows.some(row=>row.id===item.id)?rows:[item,...rows])
    setTabs(rows=>rows.some(row=>row.id===item.id)?rows:[...rows,{id:item.id,title:item.name,artifact:item}])
    setActiveTab(item.id);setView('work');setPalette(false)
  }
  function openTask(row:Task) {
    setView('work');setSelected(row);setError('');setPalette(false);setOutputSince(0)
  }
  async function queue(workspace:Session,body:Record<string,unknown>) {
    const row=await api<Task>(sessionRoute(workspace.id)+'/tasks',json({...body,locale}))
    setTasks(rows=>[row,...rows.filter(item=>item.id!==row.id)])
    openTask(row);setRight(true);setPending([]);setPrompt('');setPreset(undefined)
  }
  function command(path:string) {
    if(!selected)return
    void operation(async()=>{
      const row=await api<Task>(taskRoute(selected)+path,{method:'POST'})
      setSelected(row)
      if(path==='/resume'||path.endsWith('/retry'))setTraceRevision(value=>value+1)
      else if(isGraph)setGraph(await api<GraphSnapshot>(taskRoute(row)+'/graph'))
    })
  }
  function run(form:FormEvent) {
    form.preventDefault()
    if((!prompt.trim()&&!tool)||active||busy||!canRun)return
    void operation(async()=>{
      const workspace=session??await createSession()
      const body:Record<string,unknown>={prompt:prompt.trim()||copyName(t,tools,tool),input_ids:pending.map(item=>item.id),profile}
      if(mode==='agent')body.agent=true
      else if(tool){
        const values=JSON.parse(params)
        if(!values.artifact_id) values.artifact_id=pending[0]?.id
        body.tool=tool;body.parameters=values
      } else if(preset&&!testMode) {
        const artifact=pending[0]?.id
        if(!artifact)throw Error(t('先添加用于分析的媒体。','Attach media first.'))
        if(preset==='sample.mp4')body.plan={goal:body.prompt,profile,nodes:[
          {id:'frame',tool:'extract_frame',parameters:{artifact_id:artifact,seconds:1}},
          {id:'detect',tool:'detect_objects',parameters:{artifact_id:{$artifact:{node:'frame',kind:'image'}}}},
        ]}
        else {
          body.tool='detect_objects'
          body.parameters={artifact_id:artifact,...([presets[1].prompt,presets[1].promptEn].includes(prompt)?{labels:['person']}:{})}
        }
      }
      await queue(workspace,body)
    })
  }
  function runDirect(name:string,parameters:Record<string,unknown>) {
    if(!session||active)return
    const ids=[...new Set(Object.values(parameters).flat().filter(item=>typeof item==='string'&&/^[0-9a-f]{32}$/.test(item)))]
    void operation(()=>queue(session,{prompt:copyName(t,tools,name),input_ids:ids,tool:name,parameters,profile}))
  }
  function runDemo(demo:Demo) {
    if(!demo.ready||active)return
    void operation(async()=>{
      const workspace=await createSession(demoTitle(demo))
      const files=await upload(await Promise.all(demo.files.map(exampleFile)),workspace)
      await queue(workspace,{prompt:demoTitle(demo),input_ids:files.map(item=>item.id),demo:demo.id,profile})
      setShowDemos(false);setPreview(null)
    })
  }
  const composer=<form className="composer" aria-label={t('任务输入','Task composer')} onSubmit={run}
    onDragOver={event=>{event.preventDefault()}} onDrop={event=>{
      event.preventDefault();void operation(async()=>{const files=await upload(Array.from(event.dataTransfer.files));setPending(rows=>[...rows,...files])})
    }}>
    {!!pending.length&&<div className="attachments">{pending.map(item=><div key={item.id} className="attachment">
      {item.mime.startsWith('video/')?<video src={item.url} controls preload="metadata" aria-label={item.name}/>:
        item.mime.startsWith('image/')?<img src={item.url} alt={item.name}/>:<File size={18}/>}
      <div><span>{item.name}</span><IconButton label={t(`移除 ${item.name}`,`Remove ${item.name}`)} onClick={()=>setPending(rows=>rows.filter(row=>row.id!==item.id))}><X size={13}/></IconButton></div>
    </div>)}</div>}
    <textarea aria-label={t('分析指令','Analysis prompt')} value={prompt} maxLength={8000} rows={2}
      placeholder={t('描述你想分析的内容，或拖入文件…','Describe the analysis or drop a file…')} onChange={event=>setPrompt(event.target.value)}/>
    {mode==='workflow'&&tool&&<details className="tool-params"><summary>{t('工具参数（JSON）','Tool parameters (JSON)')}</summary>
      <span>{toolList.find(item=>item.id===tool)?.description}</span>
      <textarea aria-label={t('工具参数 JSON','Tool arguments JSON')} value={params} onChange={event=>setParams(event.target.value)}/></details>}
    <div className="compose-row">
      <input ref={file} type="file" multiple hidden accept=".jpg,.jpeg,.png,.webp,.mp4,.webm,.mov,.avi"
        onChange={event=>{const files=Array.from(event.target.files??[]);event.target.value='';
          if(files.length)void operation(async()=>{const items=await upload(files);setPending(rows=>[...rows,...items])})}}/>
      <IconButton label={t('添加媒体','Attach media')} onClick={()=>file.current?.click()}><Paperclip size={17}/></IconButton>
      <label className="tool-select"><select aria-label={t('执行模式','Execution mode')} value={mode}
        onChange={event=>setMode(event.target.value as 'workflow'|'agent')}>
        <option value="workflow">Workflow</option><option value="agent">Agent</option>
      </select></label>
      {mode==='workflow'&&<label className="tool-select select-tool"><SlidersHorizontal size={14}/><select aria-label={t('工具选择','Tool selection')} value={tool}
        onChange={event=>{
          const name=event.target.value;setTool(name)
          const schema=toolList.find(item=>item.id===name)?.input_schema
          setParams(JSON.stringify(Object.fromEntries(Object.entries(schema?.properties??{})
            .filter(([key,meta])=>key!=='artifact_id'&&(meta.default!==undefined||schema?.required?.includes(key)))
            .map(([key,meta])=>[key,meta.default??null])),null,2))
        }}><option value="">{t('选择工具','Select tool')}</option>{toolList.map(item=><option key={item.id} value={item.id}>{item.name}</option>)}</select></label>}
      <label className="tool-select select-profile"><select aria-label={t('推理质量','Inference quality')} value={profile}
        onChange={event=>setProfile(event.target.value as Profile)}>
        <option value="fast">Fast</option><option value="balanced">Balanced</option><option value="precise">Precise</option>
      </select></label>
      <span className="spacer"/>
      {active&&selected?<button type="button" className="secondary" onClick={()=>command('/cancel')}>
        <Square size={13}/>{t('取消任务','Cancel')}</button>:
        <button className="primary" disabled={busy||loading||(!prompt.trim()&&!tool)||!canRun}>
          <Send size={15}/>{t('运行分析','Run analysis')}</button>}
    </div>
  </form>
  const errors=error||failure
  const fileRows=artifacts
  const logged=events.filter(event=>event.id>outputSince).filter(e=>output==='errors'?e.type==='tool_error'||e.payload.status==='failed':
    output==='logs'?['status','progress','usage'].includes(e.type):output==='output'?['text','report'].includes(e.type):true)
  return <LocaleContext.Provider value={locale}><div className="studio-shell">
    <header className="titlebar">
      <Brand/>
      <button className="command-bar" onClick={()=>{setFilter('');setPalette(true)}}><Search size={14}/>
        {t('搜索文件、会话或操作','Search files, sessions or actions')}<kbd>Ctrl K</kbd></button>
      <div className="title-actions"><IconButton label={t('切换资源管理器','Toggle explorer')} active={left} onClick={()=>matchMedia('(max-width: 570px)').matches?setMobileLeft(!mobileLeft):setLeft(!left)}><PanelLeftClose size={16}/></IconButton>
        <IconButton label={t('切换 Agent 面板','Toggle Agent panel')} active={right} onClick={()=>matchMedia('(max-width: 570px)').matches?setMobileRight(!mobileRight):setRight(!right)}><PanelRightClose size={16}/></IconButton>
        <IconButton label={t('切换输出面板','Toggle output')} active={!!output} onClick={()=>setOutput(output?null:'trace')}><PanelBottom size={16}/></IconButton></div>
    </header>
    <div className="shell-body">
      <nav className="activities" aria-label={t('工作区导航','Workspace navigation')}>
        <IconButton label={t('首页','Home')} active={view==='home'} onClick={()=>setView('home')}><Home size={19}/></IconButton>
        <IconButton label={t('工作区','Workspace')} active={view==='work'} onClick={()=>setView('work')}><Files size={19}/></IconButton>
        <IconButton label={t('示例项目','Examples')} active={showDemos} onClick={()=>{setView('home');setShowDemos(!showDemos)}}><Layers size={19}/></IconButton>
        <IconButton label={t('资源检查器','Resource inspector')} active={view==='resources'} onClick={()=>setView('resources')}><Activity size={19}/></IconButton>
        <IconButton label={t('基准测试','Benchmarks')} active={view==='benchmarks'} onClick={()=>setView('benchmarks')}><BarChart3 size={19}/></IconButton>
        <span className="spacer"/>
        <IconButton label={t('模型管理','Models')} active={view==='models'} onClick={()=>setView('models')}><HardDrive size={19}/></IconButton>
        <IconButton label={t('设置','Settings')} active={view==='settings'} onClick={()=>setView('settings')}><Settings size={19}/></IconButton>
      </nav>
      {(left||mobileLeft)&&!maximized&&<><aside className="explorer-panel" data-mobile-open={mobileLeft} style={{width:leftWidth}}>
        <div className="pane-title"><span>{view==='home'?t('会话','Sessions'):t('资源管理器','Explorer')}</span>
          {session&&<IconButton label={t('重命名当前会话','Rename session')} onClick={()=>setSessionTitle(session.title)}><Pencil size={14}/></IconButton>}
          <IconButton label={t('创建会话','Create session')} onClick={()=>void operation(async()=>{await createSession();setView('home')})}><Plus size={16}/></IconButton></div>
        {session&&sessionTitle!==null&&<form className="session-rename" onSubmit={event=>{
          event.preventDefault()
          if(!sessionTitle.trim())return
          void operation(async()=>{
            const updated=await api<Session>(sessionRoute(session.id),json({title:sessionTitle.trim()},'PATCH'))
            setSession(updated)
            setSessions(rows=>rows.map(row=>row.id===updated.id?updated:row))
            setSessionTitle(null)
          })
        }}><input aria-label={t('会话名称','Session name')} value={sessionTitle} autoFocus maxLength={100}
          onChange={event=>setSessionTitle(event.target.value)}/><button type="submit">{t('保存','Save')}</button>
          <IconButton label={t('取消重命名','Cancel rename')} onClick={()=>setSessionTitle(null)}><X size={13}/></IconButton></form>}
        {view==='home'&&<button className="tree-row new-analysis" onClick={()=>void operation(async()=>{await createSession();setView('home')})}>
          <Plus size={15}/>{t('新建会话','New session')}</button>}
        <details open={view==='home'}><summary><ChevronDown size={13}/>{t('最近会话','Recent sessions')}</summary>
          {sessions.map(row=><button className="tree-row" data-selected={session?.id===row.id} key={row.id}
            onClick={()=>selectSession(row)}><Layers size={14}/><span>{row.title}</span></button>)}
          {!sessions.length&&<small className="tree-empty">{t('暂无会话','No sessions yet')}</small>}
          {view!=='home'&&<button className="tree-row" onClick={()=>void operation(async()=>{await createSession();setView('home')})}><Plus size={14}/>{t('新建会话','New session')}</button>}
        </details>
        {view==='work'&&[['inputs',t('输入文件','Inputs')],['outputs',t('输出文件','Outputs')]].map(([group,label])=>
          <details open key={group}><summary><ChevronDown size={13}/>{label}</summary>
            {fileRows.filter(item=>(group==='outputs')===Boolean(item.task_id)).map(item=><button className="tree-row"
              data-selected={activeTab===item.id} key={item.id} title={item.name} onClick={()=>{openArtifact(item);setMobileLeft(false)}}>
              {item.mime.startsWith('image/')?<FileImage size={14}/>:item.mime.startsWith('video/')?<Film size={14}/>:<File size={14}/>}
              <span>{item.name}</span></button>)}
            {!fileRows.some(item=>(group==='outputs')===Boolean(item.task_id))&&<small className="tree-empty">{t('暂无文件','No artifacts')}</small>}
          </details>)}
        <details open><summary><History size={13}/>{t('历史任务','Task history')}</summary>
          <nav aria-label={t('历史任务','Task history')}>{tasks.map(row=><button className="tree-row" key={row.id}
            data-selected={selected?.id===row.id} onClick={()=>openTask(row)}><span className={'dot '+(row.status==='completed'?'ok':'')}/>
            <span>{row.prompt}</span></button>)}</nav>
          {!tasks.length&&<small className="tree-empty">{t('本会话暂无任务','No tasks in this session')}</small>}
        </details>
      </aside><div className="resize-handle" {...resizer(setLeftWidth,leftWidth)}/></>}
      <main className="main-area">
        {view==='home'&&<div className="home-page">
          <div className="home-content" data-gallery={showDemos}><div className="home-brand"><Brand iconOnly/></div>
            <h1>{t('今天想探索什么？','What would you like to explore?')}</h1>
            <p>{t('从图像、视频到空间，选择一个文件开始分析。','From visual perception to spatial intelligence.')}</p>
            {composer}
            {errors&&<p role="alert" className="error-text home-error">{errors}</p>}
            {mode==='agent'&&!system?.provider.llm_ready&&<p className="home-note"><button type="button" className="text-action" onClick={()=>setView('settings')}>{t('在设置中连接在线规划模型','Connect a planner in Settings')}</button></p>}
            <div className="quick-actions">{presets.map(({icon:Icon,title,en,prompt:text,promptEn,file})=><button key={file+title} disabled={busy||loading}
              onClick={()=>{
                setPrompt(t(text,promptEn));setMode('workflow');setTool('')
                if(pending.length)setPreset(file)
                else void operation(async()=>{
                  const items=await upload([await exampleFile({url:'/examples/'+file,name:file})])
                  setPending(items);setPreset(file)
                })
              }}>
              <Icon size={15}/>{t(title,en)}</button>)}
              {demos.filter(demo=>['objects','room'].includes(demo.id)).map(demo=><button key={demo.id}
                disabled={busy||!demo.ready||active} onClick={()=>runDemo(demo)}>
                {demo.id==='objects'?<ScanLine size={15}/>:<Boxes size={15}/>}
                {demo.id==='objects'?t('实例分割','Segmentation'):t('深度与点云','Depth & point cloud')}
              </button>)}
              <button onClick={()=>setShowDemos(!showDemos)}><Layers size={15}/>{t('示例项目','Example projects')}<ChevronDown size={13}/></button></div>
            {showDemos&&<div className="demo-list">{demos.map(demo=><div className="demo-card" key={demo.id}>
              <button className="demo-preview" type="button" disabled={!demo.ready} aria-label={t('预览样例','Preview sample')+' '+demo.id}
                onClick={()=>setPreview(demo)}>{demo.files[0]?.name.endsWith('.mp4')?
                <video src={demo.files[0].url} muted preload="metadata"/>:
                demo.ready&&<img src={demo.files[0]?.url} alt="" loading="lazy"/>}</button>
              <button className="demo-run" disabled={busy||!demo.ready} onClick={()=>runDemo(demo)}>
                <span>{demoTitle(demo)}</span>{!demo.ready&&<small>{t('待安装素材','Media required')}</small>}<ArrowRight size={14}/>
              </button>
            </div>)}</div>}
          </div></div>}
        {view==='settings'&&<PreferencesPanel theme={theme} setTheme={setTheme} locale={locale} setLocale={setLocale} refresh={()=>void refreshSystem()}/>}
        {view==='models'&&<ModelsPanel locale={locale} gpu={system?.hardware.gpus[0]}/>}
        {view==='resources'&&<Resources locale={locale} profile={profile}/>}
        {view==='benchmarks'&&<BenchmarkPanel locale={locale}/>}
        {view==='components'&&<ComponentGallery theme={theme} setTheme={setTheme}/>}
        {view==='work'&&<>
          <div className="editor-tabs" role="tablist" aria-label={t('结果标签页','Result tabs')}>
            {isGraph&&<div className="tab" data-selected={workflowOpen}><button role="tab" aria-selected={workflowOpen}
              onClick={()=>setActiveTab('workflow')}><GitBranch size={14}/>{t('工作流','Workflow')}</button></div>}{tabs.map(tab=><div className="tab" key={tab.id} data-selected={tab.id===activeTab}>
            <button role="tab" aria-selected={tab.id===activeTab} onClick={()=>setActiveTab(tab.id)}><File size={13}/>{tabTitle(tab)}</button>
            <IconButton label={t(`关闭 ${tabTitle(tab)}`,`Close ${tabTitle(tab)}`)} onClick={()=>{
              setTabs(rows=>rows.filter(item=>item.id!==tab.id))
              if(activeTab===tab.id)setActiveTab(tabs.filter(item=>item.id!==tab.id).at(-1)?.id??'')
              if(split===tab.id)setSplit('')
            }}><X size={13}/></IconButton></div>)}</div>
          <div className="crumb"><span>{session?.title??t('工作区','Workspace')}</span><ChevronRight size={13}/><strong>{workflowOpen?t('工作流','Workflow'):current?tabTitle(current):t('视觉编辑器','Visual editor')}</strong>
            <div className="spacer"/>
            {current?.artifact?.task_id&&tasks.some(row=>row.id===current.artifact?.task_id)&&
              <button className="source-task" onClick={()=>openTask(tasks.find(row=>row.id===current.artifact?.task_id)!)}>
                {t('来源任务','Source task')}</button>}
            <IconButton label={t('比较分屏','Split comparison')} active={!!split} onClick={()=>{
              setSplit(split?'':tabs.find(tab=>tab.id!==activeTab)?.id??'')
            }}><SplitIcon size={16}/></IconButton><IconButton label={t('最大化画布','Maximize canvas')} active={maximized}
              onClick={()=>setMaximized(!maximized)}>{maximized?<Minimize2 size={16}/>:<Maximize2 size={16}/>}</IconButton></div>
          <div className="editors">{workflowOpen?<Suspense fallback={<div className="editor-empty">{t('正在加载工作流…','Loading workflow…')}</div>}>
            <WorkflowEditor key={selected?.id} snapshot={graph?.task_id===selected?.id?graph:null} status={status}
              command={command} open={openArtifact}/></Suspense>:current&&session?<div className="editor-pane" key={current.id}>
            <Viewer tab={current} session={session.id} open={openArtifact} run={runDirect}/></div>:
            <div className="editor-empty"><ScanLine size={32}/><p>{active?t('工具正在处理媒体…','Processing media…'):
              t('打开资源文件或发起分析。','Open an artifact or start an analysis.')}</p></div>}
            {!workflowOpen&&other&&other.id!==current?.id&&session&&<><div className="resize-handle" {...resizer(setSplitWidth,splitWidth,-1)}/>
              <div className="editor-pane second" style={{width:splitWidth}} key={other.id}><div className="viewer-bar">
                <select aria-label={t('分屏文件','Split editor file')} value={split} onChange={event=>setSplit(event.target.value)}>
                  {tabs.filter(tab=>tab.id!==activeTab).map(tab=><option key={tab.id} value={tab.id}>{tabTitle(tab)}</option>)}</select>
                <IconButton label={t('关闭分屏','Close split editor')} onClick={()=>setSplit('')}><X size={14}/></IconButton></div>
                <Viewer tab={other} session={session.id} open={openArtifact} run={runDirect}/></div></>}
          </div>
          {output&&!maximized&&<><div className="resize-handle horizontal" {...resizer(setOutHeight,outHeight,-1,true)}/>
            <section className="output-panel" style={{height:outHeight}}>
              <div className="viewer-bar">{([['output','Output'],['trace','Agent Trace'],['logs','System Logs'],['errors','Errors']] as const).map(([key,label])=>
                <button key={key} data-selected={key===output} onClick={()=>setOutput(key)}>{label}</button>)}
                <span className="spacer"/><input aria-label="过滤日志" value={outputFilter} placeholder={t('过滤','Filter')} onChange={event=>setOutputFilter(event.target.value)}/>
                <button onClick={()=>setOutputSince(events.at(-1)?.id??0)}>{t('清空显示','Clear view')}</button>
                <IconButton label={t('关闭输出','Close output')} onClick={()=>setOutput(null)}><X size={14}/></IconButton></div>
              {output==='trace'&&!outputFilter&&outputSince===0?<TraceList events={events}/>:<pre>{logged.map(entry=>
                [entry.type,entry.payload.name,entry.payload.error,entry.payload.delta,entry.payload.status,entry.payload.stage].filter(Boolean).join(' · '))
                  .filter(line=>line.toLowerCase().includes(outputFilter.toLowerCase())).join('\n')}</pre>}
            </section></>}
        </>}
      </main>
      {view==='work'&&(right||mobileRight)&&!maximized&&<><div className="resize-handle" {...resizer(setRightWidth,rightWidth,-1)}/><aside className="agent-panel" data-mobile-open={mobileRight} style={{width:rightWidth}}>
        <div className="pane-title"><span><Activity size={15}/> Agent</span>
          {status&&<span className="status-pill" data-state={status}>{copyName(t,statusNames,status)}</span>}
          <IconButton label={t('折叠 Agent 面板','Collapse Agent panel')} onClick={()=>{setRight(false);setMobileRight(false)}}><PanelRightClose size={15}/></IconButton></div>
        <div className="agent-content">
          {selected?<><div className="task-prompt"><span>{selected.provider==='workflow'?t('本地工作流','Local workflow'):selected.provider==='test'?t('测试 Provider','Test provider'):t('在线 Agent','Online Agent')}</span>
            <p>{selected.prompt}</p></div>
            {reconnecting&&<p>{t('正在重连事件流…','Reconnecting to events…')}</p>}
            {isGraph&&<div className="task-controls">
              <button type="button" className="secondary" onClick={()=>setActiveTab('workflow')}><GitBranch size={14}/>{t('查看计划','View plan')}</button>
              {active&&<button type="button" className="secondary" disabled={busy||graph?.pausing}
                onClick={()=>command('/pause')}><Pause size={13}/>{graph?.pausing?t('等待检查点','Pausing…'):t('暂停','Pause')}</button>}
              {status==='paused'&&<button type="button" className="primary" disabled={busy}
                onClick={()=>command('/resume')}><Play size={13}/>{t('继续','Resume')}</button>}
            </div>}
            {selected.provider==='live'&&active&&<p className="agent-stage">{outputs.length||events.some(row=>row.type==='plan')?t('执行视觉工具','Running visual tools'):t('正在规划','Planning')}</p>}
            {!!usage.length&&<details className="usage-summary"><summary>{t('模型用量','Model usage')} · {usedTokens} tokens{metered?' · ≈ ¥'+estimatedCny.toFixed(4):''}</summary>
              {usage.map((row,i)=><p key={i}>{row.stage} · {row.total_tokens??'—'} tokens</p>)}</details>}
            <TraceList events={events}/>
            {(answer||active||failure)&&<section className="task-report"><strong>{t('分析报告','Analysis report')}</strong>
              {failure?<p role="alert" className="error-text">{failure}</p>:<div className="markdown" aria-live="polite"><Markdown allowedElements={['p','strong','em','ul','ol','li','pre','code','blockquote','h2','h3']}>
                {answer||t('正在运行…','Running…')}</Markdown></div>}
              {report&&<FileLink artifact={report}/>}</section>}
            {!!outputs.length&&<div className="agent-results">{outputs.map(event=><button key={event.id}
              onClick={()=>setActiveTab('r'+event.id)}>{copyName(t,resultNames,event.payload.result!.kind)}<ArrowRight size={13}/></button>)}</div>}
          </>:<p className="muted">{t('上传媒体、引用文件，或选择本地工具。','Attach media, reference a file or select a local tool.')}</p>}
        </div>
        {current?.artifact&&!pending.some(item=>item.id===current.artifact?.id)&&<button className="reference-button"
          onClick={()=>setPending(rows=>[...rows,current.artifact!])}><Paperclip size={14}/>{t('引用当前文件','Reference current file')}</button>}
        {error&&<div role="alert" className="error-banner"><CircleAlert size={15}/>{error}<IconButton label={t('关闭错误提示','Dismiss error')} onClick={()=>setError('')}><X size={13}/></IconButton></div>}
        {composer}
      </aside></>}
    </div>
    <footer className="statusbar">
      <span className={'dot '+(system?'ok':'')}/>{system?t('引擎在线','Engine online'):t('正在连接','Connecting')}
      {testMode&&<span className="status-test">{t('测试 Provider','Test provider')}</span>}<span className="spacer"/>
      <button onClick={()=>setOutput(output?null:'trace')}><Terminal size={13}/> {t('输出','Output')}</button>
      <button onClick={()=>setView('models')}><Cpu size={13}/> {system?.detector.selected_device.toUpperCase()??'—'}</button>
      {current?.artifact&&<span className="status-file" title={current.artifact.name}>
        {current.artifact.name} · {Math.max(1,Math.round(current.artifact.size/1024))} KiB</span>}
      <span>v0.4</span>
    </footer>
    {preview&&<div className="palette-overlay" onMouseDown={()=>setPreview(null)}>
      <section className="sample-dialog" role="dialog" aria-modal="true" aria-label={demoTitle(preview)} onMouseDown={event=>event.stopPropagation()}>
        <div className="viewer-bar"><strong>{demoTitle(preview)}</strong><span className="spacer"/>
          <IconButton label={t('关闭预览','Close preview')} onClick={()=>setPreview(null)}><X size={15}/></IconButton></div>
        <div className="sample-files">{preview.files.map(file=>file.name.endsWith('.mp4')?
          <video key={file.name} src={file.url} controls preload="metadata"/>:<img key={file.name} src={file.url} alt={file.name}/>)}</div>
        <button className="primary" onClick={()=>runDemo(preview)} disabled={busy||active}><Play size={14}/>{t('运行示例','Run example')}</button>
      </section></div>}
    {palette&&<div className="palette-overlay" onMouseDown={()=>setPalette(false)}><div role="dialog" aria-label={t('命令面板','Command palette')}
      className="palette" onMouseDown={event=>event.stopPropagation()}>
      <div className="viewer-bar"><Search size={16}/><input autoFocus value={filter} placeholder={t('搜索文件、会话或操作','Search files, sessions or actions')}
        onChange={event=>setFilter(event.target.value)}/><IconButton label={t('关闭搜索','Close search')} onClick={()=>setPalette(false)}><X size={16}/></IconButton></div>
      <div className="palette-list">{[{label:t('设置','Settings'),id:'settings'},{label:t('模型管理','Models'),id:'models'},
        {label:t('首页','Home'),id:'home'}].filter(item=>item.label.toLowerCase().includes(filter.toLowerCase())).map(item=>
        <button key={item.id} onClick={()=>{setView(item.id);setPalette(false);setFilter('')}}>{item.label}</button>)}
        {(searchHits?.artifacts??fileRows.slice(0,100)).map(item=><button key={item.id} onClick={()=>{
          if('session_id' in item) {
            const workspace=sessions.find(row=>row.id===item.session_id)
            if(workspace)selectSession(workspace)
          }
          openArtifact(item);setFilter('')
        }}><File size={15}/>{item.name}</button>)}
        {searchHits?.tasks.map(item=><button key={item.id} onClick={()=>void operation(async()=>{
          const workspace=sessions.find(row=>row.id===item.session_id)
          if(!workspace)return
          selectSession(workspace)
          openTask(await api<Task>(sessionRoute(workspace.id)+'/tasks/'+item.id))
          setFilter('')
        })}><History size={15}/>{item.prompt}</button>)}
        {sessions.filter(row=>row.title.toLowerCase().includes(filter.toLowerCase())).slice(0,30).map(row=><button key={row.id}
          onClick={()=>{selectSession(row);setPalette(false);setFilter('')}}><Boxes size={15}/>{row.title}</button>)}</div>
    </div></div>}
  </div></LocaleContext.Provider>
}
