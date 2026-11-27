import { useEffect, useMemo, useRef, useState } from 'react'
import { Background, Controls, Handle, Position, ReactFlow, type Edge, type Node, type NodeProps, type ReactFlowInstance } from '@xyflow/react'
import { Check, CircleAlert, Clock3, Cpu, GitBranch, LoaderCircle, Minus, X } from 'lucide-react'
import type { Artifact, GraphSnapshot, PlanNode } from './api'
import '@xyflow/react/dist/style.css'

const states: Record<string, string> = {
  pending:'待执行', ready:'就绪', running:'运行中', completed:'已完成', failed:'失败',
  skipped:'已跳过', cancelled:'已取消', invalidated:'等待重跑', retrying:'重试中',
}

type FlowNode = Node<{node:PlanNode; state:string; elapsed?:number}, 'analysis'>

function AnalysisNode({data, selected}:NodeProps<FlowNode>) {
  const {node, state, elapsed} = data
  const Icon = state==='completed'?Check:state==='failed'?CircleAlert:state==='running'?LoaderCircle:
    state==='skipped'?Minus:state==='cancelled'?X:Clock3
  return <div className="analysis-node" data-selected={selected} data-state={state}>
    {!!node.dependencies.length&&<Handle type="target" position={Position.Left}/>}
    <div className="analysis-node-state"><Icon size={14}/>{states[state]??state}</div>
    <strong>{node.id}</strong><span>{node.tool}</span>
    {elapsed!==undefined&&<small>{Math.round(elapsed)} ms</small>}
    <Handle type="source" position={Position.Right}/>
  </div>
}
const nodeTypes = {analysis:AnalysisNode}

function layout(nodes:PlanNode[], checkpoint:GraphSnapshot, selected:string) {
  const levels = new Map<string, number>()
  const byId = new Map(nodes.map(node=>[node.id,node]))
  function level(id:string):number {
    const known=levels.get(id)
    if(known!==undefined)return known
    const parents=byId.get(id)?.dependencies??[]
    const depth=parents.length?Math.max(...parents.map(level))+1:0
    levels.set(id,depth)
    return depth
  }
  const nextRow = new Map<number, number>()
  const positions = new Map<string, number>()
  const ordered = [...nodes].sort((left,right)=>level(left.id)-level(right.id))
  const flowNodes:FlowNode[]=ordered.map(node=>{
    const depth=level(node.id)
    const parents=node.dependencies.map(parent=>positions.get(parent)??0)
    const estimate=parents.length?parents.reduce((sum,y)=>sum+y,0)/parents.length:0
    const y=Math.max(nextRow.get(depth)??0,estimate)
    positions.set(node.id,y)
    nextRow.set(depth,y+132)
    const saved=checkpoint.nodes[node.id]
    return {id:node.id,type:'analysis',position:{x:depth*225,y},selected:selected===node.id,
      data:{node,state:saved?.state??'pending',elapsed:saved?.payload.elapsed_ms}}
  })
  const edges:Edge[]=nodes.flatMap(node=>node.dependencies.map(parent=>({
    id:parent+'-'+node.id, source:parent,target:node.id,animated:checkpoint.nodes[node.id]?.state==='running',
    style:{stroke:'var(--accent)',strokeWidth:1.5},
  })))
  return {flowNodes,edges}
}

export default function WorkflowEditor({snapshot, status, command, open}:{
  snapshot:GraphSnapshot|null;status?:string;command:(path:string)=>void;open:(artifact:Artifact)=>void
}) {
  const [version,setVersion]=useState<number>()
  const [selected,setSelected]=useState('')
  const container=useRef<HTMLDivElement>(null)
  const [flow,setFlow]=useState<ReactFlowInstance<FlowNode,Edge>>()
  const record=snapshot?.versions.find(item=>item.version===version)??snapshot?.versions.at(-1)
  const current=record?.version===snapshot?.versions.at(-1)?.version
  const graph=useMemo(()=>{
    if(!record||!snapshot)return null
    if(current)return layout(record.plan.nodes,snapshot,selected)
    const archived=Object.fromEntries(Object.entries(snapshot.history).flatMap(([id,items])=>{
      const node=items.slice().reverse().find(item=>item.version<=record.version)
      return node?[[id,node]]:[]
    }))
    return layout(record.plan.nodes,{...snapshot,nodes:archived},selected)
  },[record,snapshot,selected,current])
  useEffect(()=>{
    if(!flow||!container.current)return
    let frame=0
    const observer=new ResizeObserver(()=>{
      cancelAnimationFrame(frame)
      frame=requestAnimationFrame(()=>void flow.fitView({padding:0.21,maxZoom:1.45}))
    })
    observer.observe(container.current)
    return()=>{observer.disconnect();cancelAnimationFrame(frame)}
  },[flow,record?.version])
  if(!record||!graph)return <div className="editor-empty"><GitBranch size={29}/><p>等待任务生成工作流</p></div>
  const node=record.plan.nodes.find(item=>item.id===selected)
  const outcome=(current?snapshot?.nodes[selected]:snapshot?.history[selected]?.slice().reverse().find(row=>row.version<=record.version))
  const state=outcome?.state??'pending'
  const active=status==='running'||status==='pending'
  const findings=outcome?.payload.verification?.findings??[]
  return <section className="workflow-editor" aria-label="工作流编辑器">
    <div className="viewer-bar workflow-bar"><GitBranch size={15}/>
      <label>计划版本 <select aria-label="计划版本" value={version??'latest'} onChange={event=>setVersion(event.target.value==='latest'?undefined:Number(event.target.value))}>
        <option value="latest">最新 · v{snapshot?.versions.at(-1)?.version}</option>
        {snapshot?.versions.map(item=><option key={item.version} value={item.version}>v{item.version}</option>)}
      </select></label>
      <span className="spacer"/><span>{record.plan.profile}</span>
    </div>
    {record.reason!=='initial'&&<p className="revision-note">{record.reason}</p>}
    <div className="workflow-body">
      <div className="flow-canvas" ref={container}>
        <ReactFlow key={record.version} nodes={graph.flowNodes} edges={graph.edges} nodeTypes={nodeTypes}
          onInit={setFlow} onNodeClick={(_, item)=>setSelected(item.id)} onSelectionChange={({nodes})=>{if(nodes[0])setSelected(nodes[0].id)}}
          onPaneClick={()=>setSelected('')} fitView fitViewOptions={{padding:0.22,maxZoom:1.45}} minZoom={0.35} maxZoom={2}
          nodesDraggable={false} nodesConnectable={false} deleteKeyCode={null} proOptions={{hideAttribution:false}}>
          <Background gap={18} color="var(--border)"/><Controls showInteractive={false}/>
        </ReactFlow>
      </div>
      {node&&<aside className="node-inspector">
        <div><strong>{node.id}</strong><button className="icon-button" aria-label="关闭节点详情" onClick={()=>setSelected('')}><X size={15}/></button></div>
        <p>{node.tool} · {states[state]}</p>
        <p><Cpu size={13}/> {node.model??node.resources} · {node.timeout} s</p>
        {outcome?.payload.error&&<p className="error-text">{outcome.payload.error}</p>}
        {outcome?.payload.reason&&<p>{outcome.payload.reason}</p>}
        {outcome?.payload.reused&&<p>复用当前会话的产物</p>}
        {outcome?.payload.verification&&<details open><summary>校验</summary>
          {findings.length?findings.map(item=><p key={item.code}>{item.detail}</p>):<p>已通过检查</p>}
        </details>}
        {!!outcome?.payload.inputs?.length&&<details><summary>输入文件</summary>
          {outcome.payload.inputs.map(asset=><button className="tree-row" key={asset.id} onClick={()=>open(asset)}>{asset.name}</button>)}
        </details>}
        {!!outcome?.payload.result?.artifacts.length&&<details open><summary>输出文件</summary>
          {outcome.payload.result.artifacts.map(asset=><button className="tree-row" key={asset.id} onClick={()=>open(asset)}>{asset.name}</button>)}
        </details>}
        {outcome?.payload.timings&&<details><summary>阶段耗时</summary>
          {Object.entries(outcome.payload.timings).map(([stage,time])=><p key={stage}>{stage.replace('_ms','')} · {time.toFixed(2)} ms</p>)}
        </details>}
        <details><summary>输入参数</summary><pre>{JSON.stringify(node.parameters,null,2)}</pre></details>
        <details><summary>节点历史</summary>{snapshot?.history[node.id]?.map(item=><p key={item.seq}>v{item.version} · {states[item.state]}</p>)}</details>
        {current&&(active?<button className="secondary" disabled={!['pending','running','ready','retrying'].includes(state)}
          onClick={()=>command('/nodes/'+node.id+'/cancel')}>取消节点</button>:
          <button className="secondary" onClick={()=>command('/nodes/'+node.id+'/retry')}>重跑节点及下游</button>)}
      </aside>}
    </div>
  </section>
}
