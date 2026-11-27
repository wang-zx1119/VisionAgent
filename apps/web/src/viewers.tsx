import { lazy, Suspense, useEffect, useRef, useState, type MouseEvent } from 'react'
import { Check, Copy, Download, Minus, Plus, RotateCcw, Scan, SplitSquareHorizontal, Trash2 } from 'lucide-react'
import { api, artifactUrl, json, type Artifact, type Result } from './api'

const PointCloud = lazy(() => import('./PointCloud'))

export type Tab = { id: string; title: string; artifact?: Artifact; result?: Result }
type Box = { box?: number[]; label?: string; confidence?: number; instance_id?: number; mask_artifact_id?: string; area_pixels?: number }
type Dataset = { title: string; classes: string[]; samples: {
  artifact_id: string; width: number; height: number; status: string; annotations: Box[]
}[] }

export function FileLink({ artifact, label }: { artifact: Artifact; label?: string }) {
  return <a className="file-action" href={artifact.url+'?download=true'} download><Download size={14}/>{label ?? artifact.name}</a>
}

function ImageStage({ src, alt, boxes, width = 0, height = 0, children, layers, onPoint }: {
  src: string; alt: string; boxes?: Box[]; width?: number; height?: number;
  children?: React.ReactNode; layers?: React.ReactNode; onPoint?: (x: number,y: number) => void
}) {
  const [zoom,setZoom] = useState(1)
  const [selected,setSelected] = useState(-1)
  function point(event: MouseEvent<HTMLImageElement>) {
    if (!onPoint) return
    const rect = event.currentTarget.getBoundingClientRect()
    onPoint(Math.min(width-1,Math.max(0,Math.floor((event.clientX-rect.left)*width/rect.width))),
            Math.min(height-1,Math.max(0,Math.floor((event.clientY-rect.top)*height/rect.height))))
  }
  return <>
    <div className="image-stage">
      <div className="media-bound" style={{ width: zoom===1 ? undefined : zoom*75+'%' }}>
        <img src={src} alt={alt} onClick={point} className={onPoint ? 'pixel-picker' : ''}/>
        {layers}
        {width>0 && height>0 && boxes?.map((item,i) => {
          if (!item.box) return null
          const [x1,y1,x2,y2] = item.box
          return <button className={'box-overlay ' + (selected===i?'selected':'')} key={i}
            style={{ left:x1/width*100+'%',top:y1/height*100+'%',width:(x2-x1)/width*100+'%',height:(y2-y1)/height*100+'%' }}
            title={item.label} aria-label={`检测框 ${item.label ?? i}`} onClick={() => setSelected(i)}>
              <span>{item.label}{typeof item.confidence==='number' && ' '+Math.round(item.confidence*100)+'%'}</span>
            </button>
        })}
      </div>
    </div>
    <div className="viewer-bar footer-bar">
      <button aria-label="缩小" onClick={() => setZoom(value=>Math.max(0.75,value-0.25))}><Minus size={14}/></button>
      <button aria-label="放大" onClick={() => setZoom(value=>Math.min(4,value+0.25))}><Plus size={14}/></button>
      <button aria-label="重置缩放" onClick={() => { setZoom(1); setSelected(-1) }}><RotateCcw size={14}/></button>
      <small>{Math.round(zoom*100)}%</small>{selected>=0 && <span>{boxes?.[selected]?.label}</span>}
      {children}
    </div>
  </>
}

function DetectionView({ result, session, open }: { result: Result; session: string; open:(item:Artifact)=>void }) {
  const [mode,setMode] = useState('annotated')
  const [hidden,setHidden] = useState<string[]>([])
  const [opacity,setOpacity] = useState(.48)
  const data = result.data
  const original = artifactUrl(session,String(data.source_artifact_id))
  const painted = result.artifacts.find(item=>item.kind==='annotation')
  const mask = result.kind==='mask'
  const boxes = (data.detections ?? data.instances ?? []) as Box[]
  const counts = Object.entries((data.counts ?? {}) as Record<string,number>)
  return <div className="analysis-view">
    <div className="viewer-bar">
      <span><Scan size={15}/> {mask?'实例分割':'目标检测'}</span>
      <button data-selected={mode==='annotated'} onClick={()=>setMode('annotated')}>{mask?'掩码叠加':'检测图'}</button>
      <button data-selected={mode==='original'} onClick={()=>setMode('original')}>原图</button>
      <button data-selected={mode==='interactive'} onClick={()=>setMode('interactive')}>交互框</button>
      {mask&&<button data-selected={mode==='layers'} onClick={()=>setMode('layers')}>图层</button>}
      <div className="spacer"/><span>{String(data.device ?? '')} · {String(data.inference_ms ?? '—')} ms</span>
    </div>
    <ImageStage src={mode==='annotated' ? painted?.url ?? original : original}
      alt={mode==='annotated' ? (mask?'实例分割掩码叠加':'目标检测可视化') : '检测源图'}
      boxes={mode==='interactive'?boxes:undefined} width={Number(data.width)} height={Number(data.height)}
      layers={mode==='layers'&&boxes.map((box,index)=>box.mask_artifact_id&&!hidden.includes(box.mask_artifact_id)&&
        <span key={box.mask_artifact_id} className="live-mask" style={{opacity,maskImage:
          `url("${artifactUrl(session,box.mask_artifact_id)}")`,background:['#7782ef','#ed9c52','#59b396'][index%3]}}/>)}>
      <strong>{String(data.total)} 个目标</strong>{counts.map(([name,count])=><span className="pill" key={name}>{name} {count}</span>)}
    </ImageStage>
    {mode==='layers'&&<div className="viewer-bar"><label>透明度<input type="range" min="0" max="1" step=".05"
      value={opacity} onChange={event=>setOpacity(+event.target.value)}/></label>
      {boxes.map(box=>box.mask_artifact_id&&<label key={box.mask_artifact_id}><input type="checkbox"
        checked={!hidden.includes(box.mask_artifact_id)} onChange={event=>setHidden(event.target.checked?
          hidden.filter(id=>id!==box.mask_artifact_id):[...hidden,box.mask_artifact_id!])}/>{box.label} #{box.instance_id}</label>)}</div>}
    <details className="viewer-details"><summary>{mask?'实例属性':'结构化检测结果'}</summary>
      <table><thead><tr><th>ID</th><th>类别</th><th>置信度 / 面积</th><th>XYXY</th></tr></thead>
        <tbody>{boxes.map((item,i)=><tr key={i}><td>{item.instance_id}</td><td>{item.label}</td>
          <td>{item.confidence!==undefined?(item.confidence*100).toFixed(1)+'%':item.area_pixels}</td>
          <td>{item.box?.map(value=>value.toFixed(1)).join(', ')}</td></tr>)}</tbody></table>
    </details>
    <div className="asset-strip">{result.artifacts.map(item=><span key={item.id}>
      {item.kind==='mask' && <button onClick={()=>open(item)}>{item.name}</button>} <FileLink artifact={item}/></span>)}</div>
  </div>
}

function DepthView({ result, session }: { result:Result; session:string }) {
  const [view,setView] = useState('depth')
  const [palette,setPalette] = useState('magma')
  const [sample,setSample] = useState('')
  const [query,setQuery] = useState('')
  const [colored,setColored] = useState<string>()
  const luma = result.artifacts.find(item=>item.kind==='depth_luma')
  const data = result.data
  const base = artifactUrl(session,String(data.depth_id))+'/depth'
  useEffect(()=>{
    if (!luma) return
    const image = new Image()
    let cancelled = false
    image.onload = () => {
      if (cancelled) return
      const canvas = document.createElement('canvas')
      canvas.width=image.width;canvas.height=image.height
      const context = canvas.getContext('2d')
      if (!context) return
      context.drawImage(image,0,0)
      const pixels=context.getImageData(0,0,image.width,image.height)
      const colors = palette==='turbo' ? [[39,12,73],[37,178,219],[123,226,64],[239,98,34],[116,5,13]]
        : palette==='viridis' ? [[68,1,84],[59,82,139],[33,145,140],[94,201,98],[253,231,37]]
        : [[0,0,4],[78,18,123],[181,55,121],[251,134,97],[252,253,191]]
      for(let index=0;index<pixels.data.length;index+=4) {
        const scaled=pixels.data[index]/255*(colors.length-1)
        const lower=Math.min(colors.length-2,Math.floor(scaled)), mix=scaled-lower
        for(let channel=0;channel<3;channel++) pixels.data[index+channel]=colors[lower][channel]*(1-mix)+colors[lower+1][channel]*mix
      }
      context.putImageData(pixels,0,0)
      setColored(canvas.toDataURL('image/png'))
    }
    image.src=luma.url
    return ()=>{ cancelled=true }
  },[luma,palette])
  const get = (point: string) => fetch(base+point).then(async response=>{
    const value = await response.json()
    if (!response.ok) throw Error(value.detail)
    setSample(typeof value.value==='number' ? `(${value.x}, ${value.y}) · ${value.value.toFixed(3)}`
      : `中位数 ${value.median.toFixed(3)} · 均值 ${value.mean.toFixed(3)} · ${value.count} px`)
  }).catch(error=>setSample(error.message))
  const depth = result.artifacts.find(item=>item.kind==='depth')
  return <div className="analysis-view">
    <div className="viewer-bar"><button data-selected={view==='depth'} onClick={()=>setView('depth')}>深度图</button>
      <button data-selected={view==='original'} onClick={()=>setView('original')}>原图</button>
      <select aria-label="深度颜色映射" value={palette} onChange={event=>setPalette(event.target.value)}>
        {['magma','turbo','viridis'].map(name=><option key={name}>{name}</option>)}</select>
      <span className="spacer"/><span>相对逆深度 · 数值越大越近</span>
    </div>
    <ImageStage src={view==='depth'?colored??depth?.url??'':artifactUrl(session,String(data.source_artifact_id))}
      alt={view==='depth'?'深度估计图':'深度源图'} width={Number(data.width)} height={Number(data.height)}
      onPoint={(x,y)=>void get(`?x=${x}&y=${y}`)}>
      <span aria-live="polite">{sample || '点击图像读取深度值'}</span>
    </ImageStage>
    <form className="viewer-bar" onSubmit={event=>{
      event.preventDefault()
      const bounds=query.split(/[, ]+/).map(Number)
      if(bounds.length!==4 || !bounds.every(Number.isInteger)) {setSample('请输入 4 个整数坐标。');return}
      void get(`?x=${bounds[0]}&y=${bounds[1]}&x2=${bounds[2]}&y2=${bounds[3]}`)
    }}><input aria-label="深度区域 XYXY" value={query} onChange={event=>setQuery(event.target.value)} placeholder="区域 x1,y1,x2,y2"/>
      <button>区域统计</button></form>
    <div className="asset-strip">{result.artifacts.map(item=><FileLink key={item.id} artifact={item}/>)}</div>
  </div>
}

function VideoView({ result, session,open }: { result:Result;session:string;open:(item:Artifact)=>void }) {
  const asset = result.artifacts.find(item=>item.mime.startsWith('video/'))
  const [original,setOriginal] = useState(false)
  const player = useRef<HTMLVideoElement>(null)
  const events = (result.data.events ?? []) as { type:string;seconds:number;track_id:number }[]
  return <>
    <div className="viewer-bar"><span>视频与时间轴</span>{asset && <>
      <button data-selected={!original} onClick={()=>setOriginal(false)}>结果视频</button>
      <button data-selected={original} onClick={()=>setOriginal(true)}>原始视频</button></>}
      <span className="spacer"/>{'tracks' in result.data && <span>{String(result.data.tracks)} 条轨迹 · {String(result.data.crossings)} 次跨线</span>}</div>
    {asset && <video className="video-editor" aria-label="视频预览" ref={player} controls preload="metadata"
      src={original?artifactUrl(session,String(result.data.source_artifact_id)):asset.url}/>}
    <div className="asset-strip">{events.slice(0,40).map((entry,index)=>
      <button key={index} title={entry.type} onClick={()=>{
        if(player.current) player.current.currentTime=Math.max(0,entry.seconds-(original?0:Number(result.data.start_seconds??0)))
      }}>{entry.seconds.toFixed(2)}s · #{entry.track_id} {entry.type}</button>)}</div>
    <div className="asset-strip">{result.artifacts.map(item=>item.mime.startsWith('image/')?
      <button key={item.id} onClick={()=>open(item)}>{item.name}</button>:<FileLink key={item.id} artifact={item}/>)}</div>
  </>
}

function InspectionView({result,session}:{result:Result;session:string}) {
  const list=(result.data.samples??[]) as {source_artifact_id:string;heatmap_id:string;score:number;anomaly:boolean;regions:Box[]}[]
  const [index,setIndex]=useState(0)
  const [opacity,setOpacity]=useState(.55)
  const [reference,setReference]=useState(false)
  const row=list[index]
  const referenceId=(result.data.reference_ids as string[]|undefined)?.[0]
  if(!row) return <Structured value={result.data}/>
  return <>
    <div className="viewer-bar"><label>样本 <select value={index} onChange={event=>setIndex(+event.target.value)}>
      {list.map((item,i)=><option key={item.source_artifact_id} value={i}>{i+1} · {item.anomaly?'异常':'正常'}</option>)}</select></label>
      <label>热力图 <input type="range" min="0" max="1" step=".05" value={opacity} onChange={event=>setOpacity(+event.target.value)}/></label>
      {referenceId&&<button onClick={()=>setReference(!reference)}>{reference?'查看质检图':'查看正常参考'}</button>}
      <span>评分 {row.score.toFixed(3)} · 阈值 {Number(result.data.threshold).toFixed(3)} · {row.regions.length} 个区域</span></div>
    <div className="image-stage"><div className="inspection-media">
      <img src={artifactUrl(session,reference&&referenceId?referenceId:row.source_artifact_id)} alt={reference?'正常参考':'待检测样本'}/>
      {!reference&&<img src={artifactUrl(session,row.heatmap_id)} alt="异常热力图" style={{opacity}}/>}
      {!reference&&row.regions.map((region,i)=>{const [x1,y1,x2,y2]=region.box??[0,0,0,0]
        const r=row as typeof row & {width:number;height:number}
        return <div className="inspection-region" key={i}
          style={{left:x1/r.width*100+'%',top:y1/r.height*100+'%',width:(x2-x1)/r.width*100+'%',height:(y2-y1)/r.height*100+'%'}}/>
      })}
    </div></div><div className="asset-strip">{result.artifacts.map(item=><FileLink key={item.id} artifact={item}/>)}</div>
  </>
}

function useText(url?:string) {
  const [value,setValue]=useState('')
  useEffect(()=>{
    if(!url)return
    const controller=new AbortController()
    fetch(url,{signal:controller.signal}).then(response=>{
      if(!response.ok)throw Error(`HTTP ${response.status}`)
      return response.text()
    }).then(setValue).catch(error=>{if(!controller.signal.aborted)setValue(error.message)})
    return ()=>controller.abort()
  },[url])
  return value
}

function Structured({ value, text }: { value?:unknown; text?:string }) {
  const [query,setQuery]=useState('')
  const [copied,setCopied]=useState(false)
  const payload=text??JSON.stringify(value,null,2)
  const rows=payload.slice(0,350_000).split('\n')
  return <>
    <div className="viewer-bar"><input placeholder="搜索当前文件" value={query} onChange={event=>setQuery(event.target.value)}/>
      <button onClick={()=>void navigator.clipboard.writeText(payload).then(()=>setCopied(true))}>
        {copied?<Check size={14}/>:<Copy size={14}/>} 复制</button>
      {payload.length>350_000 && <small>预览已截断，下载查看全文</small>}</div>
    <pre className="structured-editor">{rows.filter(row=>!query||row.toLowerCase().includes(query.toLowerCase())).join('\n')}</pre>
  </>
}

function DatasetView({ artifact,session,onEdit,run }: {
  artifact:Artifact;session:string;onEdit:(a:Artifact)=>void;run:(tool:string,params:Record<string,unknown>)=>void
}) {
  const raw=useText(artifact.url)
  const [index,setIndex]=useState(0)
  const [filter,setFilter]=useState('all')
  const [category,setCategory]=useState('')
  const [format,setFormat]=useState('coco-segmentation')
  const [split,setSplit]=useState('0.8,0.2,0')
  const [reviewedOnly,setReviewedOnly]=useState(false)
  const [edits,setEdits]=useState<Box[]|null>(null)
  const [error,setError]=useState('')
  let dataset:Dataset
  try { dataset=JSON.parse(raw) as Dataset; if(!dataset.samples)throw Error() } catch { return <p className="muted">正在读取标注数据…</p> }
  const visible=dataset.samples.map((item,i)=>({item,i})).filter(({item})=>
    (filter==='all'||filter===item.status)&&(!category||item.annotations.some(row=>row.label===category)))
  const selected=visible.find(row=>row.i===index)??visible[0]
  const item=selected?.item
  const filters=<><select aria-label="筛选标注状态" value={filter} onChange={event=>{setFilter(event.target.value);setEdits(null)}}>
    {['all','pending','auto','reviewed'].map(name=><option key={name}>{name}</option>)}</select>
    <select aria-label="筛选类别" value={category} onChange={event=>{setCategory(event.target.value);setEdits(null)}}>
      <option value="">所有类别</option>{dataset.classes.map(name=><option key={name}>{name}</option>)}</select></>
  if(!item)return <><div className="viewer-bar">{filters}</div><p className="viewer-empty">没有匹配的样本。</p></>
  const labels=edits??item.annotations
  return <>
    <div className="viewer-bar"><strong>{dataset.title}</strong>
      {filters}
      <select aria-label="数据集样本" value={selected.i} onChange={event=>{setIndex(+event.target.value);setEdits(null)}}>
        {visible.map(({item,i})=><option key={i} value={i}>样本 {i+1} · {item.status}</option>)}</select>
      <span>{labels.length} 个标注</span>
    </div>
    <ImageStage alt="数据集样本" src={artifactUrl(session,item.artifact_id)} boxes={labels} width={item.width} height={item.height}/>
    <div className="dataset-rows">{labels.map((label,i)=><div className="viewer-bar" key={i}>
      <select aria-label={`标注 ${i+1} 类别`} value={label.label} onChange={event=>
        setEdits(labels.map((entry,k)=>k===i?{...entry,label:event.target.value}:entry))}>
        {dataset.classes.map(name=><option key={name}>{name}</option>)}</select>
      {label.box?.map((value,k)=><input key={k} aria-label={`坐标 ${k+1}`} type="number" step="any" value={value}
        onChange={event=>setEdits(labels.map((entry,j)=>j===i?{...entry,box:entry.box?.map((v,l)=>l===k?+event.target.value:v)}:entry))}/>)}
      <button aria-label="删除标注" onClick={()=>setEdits(labels.filter((_,k)=>k!==i))}><Trash2 size={14}/></button>
    </div>)}</div>
    <div className="viewer-bar"><button onClick={()=>void api<Artifact>(
      `/sessions/${session}/datasets/${artifact.id}/samples/${item.artifact_id}`,
      json({annotations:labels,status:'reviewed'},'PATCH')).then(onEdit).catch(error=>setError(error.message))}>保存审核</button>
      <select aria-label="导出格式" value={format} onChange={event=>setFormat(event.target.value)}>
        {['coco-segmentation','coco-detection','yolo-segmentation','yolo-detection'].map(name=><option key={name}>{name}</option>)}</select>
      <input aria-label="训练验证测试比例" value={split} onChange={event=>setSplit(event.target.value)}/>
      <label><input type="checkbox" checked={reviewedOnly} onChange={event=>setReviewedOnly(event.target.checked)}/> 仅已审核</label>
      <button onClick={()=>run('export_dataset',{artifact_id:artifact.id,format,split:split.split(',').map(Number),reviewed_only:reviewedOnly})}>导出 ZIP</button>
    </div>{error&&<p role="alert" className="error-text">{error}</p>}
  </>
}

function FileView({ artifact,session,onEdit,run }: { artifact:Artifact;session:string;onEdit:(item:Artifact)=>void;run:(tool:string,params:Record<string,unknown>)=>void }) {
  const text = useText(artifact.mime==='application/json' || artifact.mime.startsWith('text/') ? artifact.url : undefined)
  return <><div className="viewer-bar"><span>{artifact.name}</span><span className="muted">{(artifact.size/1024).toFixed(1)} KB</span>
    <span className="spacer"/><FileLink artifact={artifact} label="下载"/></div>
    {artifact.kind==='dataset_data' ? <DatasetView key={artifact.id} artifact={artifact} session={session} onEdit={onEdit} run={run}/>
      : artifact.kind==='point_cloud' ? <Suspense fallback={<p>载入三维查看器…</p>}><PointCloud url={artifact.url}/></Suspense>
      : artifact.mime.startsWith('image/') ? <ImageStage src={artifact.url} alt={artifact.name}/>
      : artifact.mime.startsWith('video/') ? <video className="video-editor" controls preload="metadata" src={artifact.url}/>
      : text ? <Structured text={text}/> : <p className="viewer-empty">可下载此文件查看。</p>}
  </>
}

export function Viewer({ tab,session,open,run }: {tab:Tab;session:string;open:(item:Artifact)=>void;run:(tool:string,params:Record<string,unknown>)=>void}) {
  const result=tab.result
  if(tab.artifact) return <FileView artifact={tab.artifact} session={session} onEdit={open} run={run}/>
  if(!result) return null
  if(result.kind==='detections'||result.kind==='mask')return <DetectionView result={result} session={session} open={open}/>
  if(result.kind==='depth')return <DepthView result={result} session={session}/>
  if(result.kind==='inspection')return <InspectionView result={result} session={session}/>
  if(result.kind==='video')return <VideoView result={result} session={session} open={open}/>
  if(result.kind==='dataset' && result.artifacts[0]?.kind==='dataset_data')
    return <DatasetView key={result.artifacts[0].id} artifact={result.artifacts[0]} session={session} onEdit={open} run={run}/>
  const cloud=result.artifacts.find(item=>item.kind==='point_cloud')
  if(result.kind==='point_cloud'&&cloud) {
    const objects=result.data.objects as {instance_id:number;label:string;point_cloud_id:string}[]|undefined
    const relations=result.data.layout as {a:number;b:number;horizontal:string;vertical:string;center_distance?:number}[]|undefined
    const name=(id:number)=>objects?.find(item=>item.instance_id===id)?.label??String(id)
    return <>
    <div className="viewer-bar"><span>{result.data.geometry==='sparse_sfm'?'稀疏 SfM':result.data.geometry==='moge2_single_view'?'MoGe-2 单视角几何':'相对深度反投影'} · {String(result.data.point_count)} 点 · {result.data.scale==='learned_metric_estimate'?'模型估计米尺度':'未标定尺度'}</span>
      <span className="spacer"/><FileLink artifact={cloud} label="下载 PLY"/></div>
    <Suspense fallback={<p>载入三维查看器…</p>}><PointCloud url={cloud.url} info={result.data}/></Suspense>
    {!!objects?.length&&<div className="asset-strip">{objects.map(item=>{
      const asset=result.artifacts.find(asset=>asset.id===item.point_cloud_id)
      return asset&&<button key={item.instance_id} onClick={()=>open(asset)}>{item.label} · PLY</button>
    })}</div>}
    {!!relations?.length&&<details className="cloud-relations"><summary>目标空间关系（相对尺度）</summary>
      <table><thead><tr><th>目标 A</th><th>目标 B</th><th>A 相对于 B</th><th>中心距离</th></tr></thead>
        <tbody>{relations.map(item=><tr key={item.a+'-'+item.b}><td>{name(item.a)}</td><td>{name(item.b)}</td>
          <td>{item.horizontal==='left'?'左侧':'右侧'} · {item.vertical==='above'?'上方':'下方'}</td>
          <td>{item.center_distance?.toFixed(3)??'—'}</td></tr>)}</tbody></table></details>}
    <div className="asset-strip">{result.artifacts.map(item=><button key={item.id} onClick={()=>open(item)}>{item.name}</button>)}</div>
    </>
  }
  return <>
    {result.artifacts.filter(item=>item.mime.startsWith('image/')).map(item=><ImageStage key={item.id} src={item.url} alt={item.name}/>)}
    <Structured value={result.data}/>
    <div className="asset-strip">{result.artifacts.map(item=><FileLink key={item.id} artifact={item}/>)}</div>
  </>
}

export const SplitIcon = SplitSquareHorizontal
