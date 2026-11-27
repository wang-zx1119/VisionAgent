import { useEffect, useState, type FormEvent } from 'react'
import { Check, DownloadCloud, HardDrive, Play, Settings2, XCircle } from 'lucide-react'
import { api, json } from './api'

export type Theme = 'system' | 'light' | 'dark'
import type { Locale } from './locale'
type Connection = { base_url:string;model:string;has_key:boolean;api_key?:string;
  input_rate:number|null;output_rate:number|null;clear_key?:boolean;thinking?:boolean }
type Preferences = { llm:Connection;vlm:Connection;device:string;cloud_images:boolean;
  max_cost_usd:number|null;storage:string;weight_path:string;scheduler_policy:string;gpu_budget_mib:number }

export function PreferencesPanel({theme,setTheme,locale,setLocale,refresh}: {
  theme:Theme;setTheme:(value:Theme)=>void;locale:Locale;setLocale:(value:Locale)=>void;refresh:()=>void
}) {
  const [settings,setSettings]=useState<Preferences>()
  const [notice,setNotice]=useState('')
  const [busy,setBusy]=useState(false)
  useEffect(()=>{ api<Preferences>('/settings').then(setSettings).catch(error=>setNotice(error.message)) },[])
  const t=(cn:string,en:string)=>locale==='zh'?cn:en
  const save=async(event:FormEvent)=>{
    event.preventDefault()
    setBusy(true)
    try {
      setSettings(await api<Preferences>('/settings',json(settings,'PUT')))
      setNotice(t('设置已保存。','Preferences saved.'))
      refresh()
    } catch(error) {setNotice((error as Error).message)} finally {setBusy(false)}
  }
  const probe=async(name:'llm'|'vlm'|'text'|'thinking')=>{
    setBusy(true)
    try {
      const data=await api<{supported:boolean;model:string;capability:string}>(`/settings/probe/${name}`,{method:'POST'})
      setNotice(`${data.model} · ${data.capability} · ${data.supported?t('已通过','passed'):t('未通过','failed')}`)
    } catch(error) {setNotice((error as Error).message)} finally {setBusy(false)}
  }
  const update=(name:'llm'|'vlm',change:Partial<Connection>)=>{
    if(settings) setSettings({...settings,[name]:{...settings[name],...change}})
  }
  return <div className="settings-page">
    <header><Settings2 size={21}/><h1>{t('设置','Settings')}</h1></header>
    <section><h2>{t('外观','Appearance')}</h2><div className="settings-row">
      <label>{t('主题','Theme')}<select aria-label={t('主题','Theme')} value={theme}
        onChange={event=>setTheme(event.target.value as Theme)}>
        <option value="system">{t('跟随系统','System')}</option><option value="light">{t('浅色','Light')}</option>
        <option value="dark">{t('深色','Dark')}</option></select></label>
      <label>{t('语言','Language')}<select aria-label={t('语言','Language')} value={locale} onChange={event=>setLocale(event.target.value as Locale)}>
        <option value="en">English</option><option value="zh">简体中文</option></select></label>
    </div></section>
    {settings&&<form onSubmit={save}>
      {(['llm','vlm'] as const).map(name=><section key={name}>
        <h2>{name==='llm'?t('规划模型','Planner model'):t('视觉模型','Vision-language model')}</h2>
        <div className="settings-row">
          <label>{t('提供方预设','Provider preset')}<select aria-label={t('提供方预设','Provider preset')+' '+name}
            value={settings[name].base_url==='https://api.deepseek.com'?'deepseek':settings[name].base_url?'compatible':'custom'}
            onChange={event=>{
              if(event.target.value==='deepseek')update(name,{base_url:'https://api.deepseek.com',model:'deepseek-flash'})
              if(event.target.value==='compatible')update(name,{base_url:'https://api.openai.com/v1'})
              if(event.target.value==='custom')update(name,{base_url:''})
            }}><option value="deepseek">DeepSeek</option><option value="compatible">OpenAI-compatible</option>
              <option value="custom">Custom endpoint</option></select></label>
          {settings[name].base_url==='https://api.deepseek.com'&&<label className="check-label"><input type="checkbox"
            checked={settings[name].thinking??false} onChange={event=>update(name,{thinking:event.target.checked})}/>
            {t('启用 DeepSeek 思考模式','Enable DeepSeek thinking')}</label>}
        </div>
        <div className="settings-row"><label>Base URL<input value={settings[name].base_url} onChange={event=>update(name,{base_url:event.target.value})}
          placeholder="https://provider.example/v1"/></label>
          <label>{t('模型名称','Model name')}<input value={settings[name].model} onChange={event=>update(name,{model:event.target.value})}/></label></div>
        <div className="settings-row">
          <label>API Key<input type="password" autoComplete="off" placeholder={settings[name].has_key?t('已保存，填入以替换','Saved. Enter a replacement.'):''}
            value={settings[name].api_key??''} onChange={event=>update(name,{api_key:event.target.value||undefined,clear_key:false})}/></label>
          <label className="check-label"><input type="checkbox" checked={settings[name].clear_key??false}
            onChange={event=>update(name,{clear_key:event.target.checked})}/>{t('清除已保存密钥','Clear saved key')}</label>
        </div>
        <div className="settings-row">
          {(['input_rate','output_rate'] as const).map(field=><label key={field}>{field==='input_rate'?t('输入费用','Input rate'):t('输出费用','Output rate')} · USD / 1M
            <input type="number" min="0" step="any" value={settings[name][field]??''}
              onChange={event=>update(name,{[field]:event.target.value?Number(event.target.value):null})}/></label>)}
        </div>
        <div className="viewer-bar">
          {name==='llm'&&<button type="button" disabled={busy} onClick={()=>void probe('text')}>{t('测试文本连接','Test text')}</button>}
          <button type="button" disabled={busy} onClick={()=>void probe(name)}>{name==='llm'?'测试 Function Calling':t('测试图像输入','Test image input')}</button>
          {name==='llm'&&settings[name].base_url==='https://api.deepseek.com'&&
            <button type="button" disabled={busy} onClick={()=>void probe('thinking')}>{t('测试思考模式工具回传','Test thinking round trip')}</button>}
          <small>{t('探测使用已保存的端点。','Probes use the saved endpoint.')}</small>
        </div>
      </section>)}
      <section><h2>{t('设备与权限','Device and privacy')}</h2><div className="settings-row">
        <label>{t('设备','Device')}<select value={settings.device} disabled={settings.device==='remote'}
          onChange={event=>setSettings({...settings,device:event.target.value})}>
          {['auto','cpu','cuda-low','cuda','remote'].map(value=><option key={value}>{value}</option>)}</select></label>
        <label>{t('任务成本阈值（USD）','Task cost threshold (USD)')}<input type="number" min=".000001" step="any"
          value={settings.max_cost_usd??''} onChange={event=>setSettings({...settings,max_cost_usd:event.target.value?+event.target.value:null})}/></label></div>
        <div className="settings-row"><label>{t('模型缓存策略','Model cache policy')}<select value={settings.scheduler_policy}
          onChange={event=>setSettings({...settings,scheduler_policy:event.target.value})}>
          <option value="resource-aware">Resource-aware</option><option value="lru">LRU</option><option value="no-cache">No cache</option>
        </select></label><label>{t('显存预算（MiB）','VRAM budget (MiB)')}<input type="number" min={256} max={65536}
          value={settings.gpu_budget_mib} onChange={event=>setSettings({...settings,gpu_budget_mib:Number(event.target.value)})}/></label></div>
        <label className="check-label"><input type="checkbox" checked={settings.cloud_images}
          onChange={event=>setSettings({...settings,cloud_images:event.target.checked})}/>
          {t('允许已配置的 VLM 接收选定图像或视频采样帧','Allow the configured VLM to receive selected images or sampled video frames')}</label>
        <small>{t('密钥存储','Key storage')} · {settings.storage}</small>
        <small>{t('模型目录（由 DETECTOR_WEIGHTS 设置）','Model directory (configured by DETECTOR_WEIGHTS)')} · {settings.weight_path}</small>
      </section>
      <button className="primary" disabled={busy}>{t('保存设置','Save settings')}</button>
    </form>}
    {notice&&<p role="status" className="page-notice">{notice}</p>}
  </div>
}

type Model = { id:string;title?:string;capability?:string;ready:boolean;revision?:string;license?:string;
  weight_path?:string;loaded_device?:string;error?:string;metrics?:{load_ms:number;inference_ms:number;peak_vram_mb:number|null;peak_reserved_mb:number|null};
  download?:{state:string;file?:string;bytes?:number;total_bytes?:number;error?:string} }

export function ModelsPanel({ locale,gpu }: {locale:Locale;gpu?:{name:string;memory_mb:number}}) {
  const [models,setModels]=useState<Model[]>([])
  const [device,setDevice]=useState('auto')
  const [notice,setNotice]=useState('')
  const [working,setWorking]=useState('')
  const t=(cn:string,en:string)=>locale==='zh'?cn:en
  useEffect(()=>{
    const get=()=>api<{models:Model[]}>('/model-manager').then(data=>setModels(data.models)).catch(error=>setNotice(error.message))
    void get()
    const interval=setInterval(get,1300)
    return ()=>clearInterval(interval)
  },[])
  const action=async(path:string,name:string,method='POST',body?:unknown)=>{
    setWorking(name);setNotice('')
    try {await api(path,body?json(body):{method})}
    catch(error){setNotice((error as Error).message)}
    finally{setWorking('')}
  }
  return <div className="settings-page">
    <header><HardDrive size={21}/><h1>{t('模型管理','Models')}</h1></header>
    <div className="viewer-bar">
      <label>{t('加载设备','Load device')} <select value={device} onChange={event=>setDevice(event.target.value)}>
        {['auto','cpu','cuda-low','cuda'].map(name=><option key={name}>{name}</option>)}</select></label>
      {gpu&&<small>{gpu.name.replace('NVIDIA GeForce ','')} · {gpu.memory_mb} MiB</small>}
      <button disabled={!!working} onClick={()=>void action('/model-manager/unload','unload')}>{t('卸载全部','Unload all')}</button>
    </div>
    {notice&&<p role="alert" className="page-notice">{notice}</p>}
    <div className="model-list">{models.map(model=><section key={model.id}>
      <div className="model-heading"><strong>{model.title??model.id}</strong><span className="pill">
        {model.ready?<Check size={13}/>:<XCircle size={13}/>}
        {model.loaded_device??(model.ready?t('已安装','Installed'):t('可选','Optional'))}</span></div>
      <small>{model.capability??'COCO · CPU / CUDA'}</small>
      {model.revision&&<small className="mono">{model.revision.slice(0,12)} · {model.license}</small>}
      {model.weight_path&&<small className="mono">{model.weight_path}</small>}
      {model.metrics&&<small>{t('加载','Load')} {model.metrics.load_ms} ms · {t('最近推理','Last run')} {model.metrics.inference_ms} ms
        {model.metrics.peak_vram_mb!==null && ` · ${model.metrics.peak_vram_mb} MiB allocated / ${model.metrics.peak_reserved_mb} MiB reserved`}</small>}
      {model.download?.state==='downloading'&&<div className="model-progress"><progress
        value={model.download.total_bytes?model.download.bytes:undefined} max={model.download.total_bytes||undefined}/>
        <small>{model.download.file} · {((model.download.bytes??0)/1e6).toFixed(1)} MB</small></div>}
      {model.download?.state==='error'&&<small className="error-text">{model.download.error}</small>}
      {model.error&&<small className="error-text">{model.error}</small>}
      {model.title && <div className="viewer-bar">
        {model.ready ? <button disabled={!!working} onClick={()=>void action(`/model-manager/${model.id}/load`,model.id,'POST',{device})}>
          <Play size={14}/>{t('加载模型','Load model')}</button>
          : <button disabled={!!working||model.download?.state==='downloading'}
            onClick={()=>void action(`/model-manager/${model.id}/download`,model.id)}>
            <DownloadCloud size={14}/>{t('下载权重','Download weights')}</button>}
      </div>}
    </section>)}</div>
  </div>
}
