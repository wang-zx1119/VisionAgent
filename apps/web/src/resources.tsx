import { useEffect, useState } from 'react'
import { Activity } from 'lucide-react'
import { api, type Profile } from './api'
import type { Locale } from './panels'

type Snapshot = {
  policy:string; gpu_budget_mib:number; gpu_name:string|null
  active:{model:string;device:string;profile:string}|null
  memory:{free_mib:number;total_mib:number;allocated_mib:number;reserved_mib:number;torch_peak_mib:number}|null
  queue:Record<string,number>;lane_capacity:Record<string,number>;counters:Record<string,number>
  models:{id:string;title:string;ready:boolean;loaded_device:string|null;metrics?:{
    backend:string;inference_ms:number;load_ms:number;peak_vram_mb:number|null
  }}[]
  detector:{id:string;loaded_device:string|null}
  events:{event:string;model:string;device:string;reason:string|null;at_ms:number}[]
}

export function Resources({locale,profile}:{locale:Locale;profile:Profile}) {
  const t=(zh:string,en:string)=>locale==='zh'?zh:en
  const [value,setValue]=useState<Snapshot>()
  const [error,setError]=useState('')
  useEffect(()=>{
    let stopped=false
    let timer:ReturnType<typeof setTimeout>
    async function refresh(){
      try{
        const next=await api<Snapshot>('/resources')
        if(!stopped){setValue(next);setError('')}
      }catch(error){if(!stopped)setError((error as Error).message)}
      finally{if(!stopped)timer=setTimeout(refresh,1500)}
    }
    void refresh()
    return()=>{stopped=true;clearTimeout(timer)}
  },[])
  const m=value?.memory
  return <article className="settings-page resources">
    <header><Activity size={22}/><h1>{t('资源检查器','Resource inspector')}</h1></header>
    {error&&<p role="alert" className="error-text">{error}</p>}
    {!value&&!error&&<p className="muted">读取实时资源…</p>}
    {value&&<>
      <section><h2>{t('GPU 显存','GPU Memory')}{value.gpu_name&&' · '+value.gpu_name}</h2>
        {m?<><meter aria-label="CUDA 显存使用" value={m.total_mib-m.free_mib} max={m.total_mib}/>
          <dl><div><dt>{t('设备占用','Device used')}</dt><dd>{Math.round(m.total_mib-m.free_mib)} MiB</dd></div>
            <div><dt>设备可用</dt><dd>{m.free_mib} / {m.total_mib} MiB</dd></div>
            <div><dt>PyTorch 分配</dt><dd>{m.allocated_mib} MiB</dd></div>
            <div><dt>PyTorch 保留</dt><dd>{m.reserved_mib} MiB</dd></div>
            <div><dt>PyTorch 峰值</dt><dd>{m.torch_peak_mib} MiB</dd></div>
            <div><dt>调度预算</dt><dd>{value.gpu_budget_mib} MiB</dd></div></dl></>:
          <p className="muted">当前运行环境未报告 CUDA 显存。</p>}
      </section>
      <section><h2>调度与队列</h2>
        <dl><div><dt>{t('当前推理质量','Selected profile')}</dt><dd>{profile}</dd></div><div><dt>缓存策略</dt><dd>{value.policy}</dd></div>
          <div><dt>任务</dt><dd>{value.queue.running??0} 执行中 · {value.queue.pending??0} 排队中</dd></div>
          <div><dt>节点并发上限</dt><dd>CPU {value.lane_capacity.cpu} · GPU {value.lane_capacity.gpu} · API {value.lane_capacity.api}</dd></div>
          <div><dt>推理</dt><dd>{value.active?Object.values(value.active).join(' · '):'空闲'}</dd></div>
          <div><dt>缓存读数</dt><dd>{value.counters.hits} 命中 · {value.counters.misses} 未命中 · {value.counters.evictions} 淘汰</dd></div>
          <div><dt>恢复计数</dt><dd>{value.counters.oom} OOM · {value.counters.cpu_fallbacks} CPU 回退</dd></div></dl>
      </section>
      <section><h2>模型驻留</h2>
        <table><thead><tr><th>模型</th><th>状态</th><th>最近推理</th></tr></thead>
          <tbody>{value.models.map(model=><tr key={model.id}><td>{model.title}</td>
            <td>{model.loaded_device??(model.ready?'已安装':'待安装')}</td>
            <td>{model.metrics?`${model.metrics.backend} · ${model.metrics.inference_ms} ms`:'—'}</td></tr>)}
          <tr><td>{value.detector.id}</td><td>{value.detector.loaded_device??'未加载'}</td><td>—</td></tr></tbody></table>
      </section>
      <section><h2>近期缓存事件</h2>
        <ul className="resource-events">{value.events.slice(-10).reverse().map((item,index)=><li key={item.at_ms+'-'+index}>
          <span>{item.event}</span> {item.model} · {item.device}{item.reason&&' · '+item.reason}</li>)}</ul>
        {!value.events.length&&<p className="muted">尚无推理事件。</p>}
      </section>
    </>}
  </article>
}
