import { useEffect, useState } from 'react'
import { BarChart3, Download } from 'lucide-react'
import { api } from './api'
import type { Locale } from './locale'

type Row = {
  id:string; group:string; samples:number; passed?:number; p50_ms?:number|null;
  p95_ms?:number|null; peak_mib?:number|null; tokens?:number|null; cny?:number|null; note?:string
}
type Report = { schema:1; title:string; environment:string; measured_at:string; rows:Row[];
  data:{id:string; label:string}[]; failures:{id:string; group:string; detail:string}[] }

function numeric(value?:number|null, places=2) {
  return value===null||value===undefined?'—':value.toFixed(places)
}
export function BenchmarkPanel({locale}:{locale:Locale}) {
  const [report,setReport]=useState<Report>()
  const [error,setError]=useState('')
  const [filter,setFilter]=useState('')
  const t=(zh:string,en:string)=>locale==='zh'?zh:en
  useEffect(()=>{
    api<Report>('/benchmarks').then(setReport).catch(error=>setError(error.message))
  },[])
  const groups=Array.from(new Set(report?.rows.map(row=>row.group)))
  return <article className="settings-page resources benchmark-panel">
    <header><BarChart3 size={22}/><h1>{t('基准测试','Benchmarks')}</h1></header>
    {error&&<p role="alert" className="error-text">{error}</p>}
    {!error&&!report&&<p className="muted">{t('读取测试记录…','Loading measured results…')}</p>}
    {report&&<>
      <p className="muted">{report.environment} · {report.measured_at}</p>
      <section><div className="viewer-bar"><strong>{report.title}</strong><span className="spacer"/>
        <select aria-label={t('实验分组','Experiment group')} value={filter} onChange={event=>setFilter(event.target.value)}>
          <option value="">{t('全部实验','All experiments')}</option>{groups.map(group=><option key={group}>{group}</option>)}</select>
      </div>
      <div className="benchmark-table"><table><thead><tr>
        <th>{t('方案','Variant')}</th><th>{t('样本','Samples')}</th><th>{t('通过','Passed')}</th>
        <th>P50 ms</th><th>P95 ms</th><th>{t('峰值 MiB','Peak MiB')}</th><th>Token</th><th>CNY</th>
      </tr></thead><tbody>{report.rows.filter(row=>!filter||row.group===filter).map(row=><tr key={row.group+row.id}>
        <td>{row.id}<small>{row.note??row.group}</small></td><td>{row.samples}</td><td>{row.passed??'—'}</td>
        <td>{numeric(row.p50_ms)}</td><td>{numeric(row.p95_ms)}</td><td>{numeric(row.peak_mib,1)}</td>
        <td>{row.tokens??'—'}</td><td>{numeric(row.cny,4)}</td>
      </tr>)}</tbody></table></div></section>
      {report.failures.length>0&&<section><h2>{t('失败案例','Failed cases')}</h2><ul className="resource-events">
        {report.failures.filter(row=>!filter||row.group===filter).map(row=><li key={row.group+row.id}>
          <span>{row.id}</span> · {row.detail}</li>)}</ul></section>}
      <section><h2>{t('原始证据','Raw evidence')}</h2><div className="asset-strip">
        {report.data.map(row=><a href={'/api/benchmarks/'+row.id} download key={row.id}><Download size={13}/> {row.label}</a>)}
      </div></section>
    </>}
  </article>
}
