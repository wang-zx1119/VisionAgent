export type Status = 'pending' | 'running' | 'paused' | 'completed' | 'failed' | 'cancelled'
export type Session = { id: string; title: string; created_at: string }
export type Artifact = { id: string; name: string; mime: string; kind: string; url: string; size: number; task_id?: string; created_at?: string }
export type Task = {
  id: string; session_id: string; status: Status; prompt: string; input_ids: string[];
  created_at: string; provider: 'test' | 'live' | 'workflow'; answer: string | null; error: string | null
}
export type Result = { kind: string; data: Record<string, unknown>; artifacts: Artifact[] }
export type Profile = 'fast' | 'balanced' | 'precise'
export type PlanNode = {
  id:string; tool:string; dependencies:string[]; parameters:Record<string,unknown>;
  model:string|null; resources:string; timeout:number; outputs:string[]
}
export type NodeState = {
  seq:number; node_id:string; version:number; state:string;
  payload:{error?:string;reason?:string;elapsed_ms?:number;reused?:string;result?:Result;inputs?:Artifact[];timings?:Record<string,number>;
    verification?:{level?:string;findings:{code:string;detail:string;severity:string}[]}}
}
export type GraphSnapshot = {
  task_id:string; pausing:boolean;
  versions:{version:number;reason:string;plan:{goal:string;profile:Profile;nodes:PlanNode[]}}[];
  nodes:Record<string,NodeState>; history:Record<string,NodeState[]>
}
export type Trace = {
  id: number; type: string; created_at: string;
  payload: {
    status?: Status; name?: string; call_id?: string; arguments?: string; round?: number;
    result?: Result; elapsed_ms?: number; delta?: string; error?: string;
    answer?: string; artifact?: Artifact; stage?: string; total_tokens?: number; estimated_usd?: number; estimated_peak_cny?: number; done?: number; total?: number
  }
}
export type System = {
  hardware: { cpu: string; cuda: boolean; gpus: { name: string; memory_mb: number }[]; torch: string | null }
  provider: { mode: 'test' | 'live'; llm_ready: boolean; llm_model: string | null; vlm_ready: boolean; vlm_model: string | null }
  detector: { id: string; selected_device: string; loaded_device: string | null; ready: boolean }
  upload_max_mb: number
}

export const terminal = (status: Status) => ['completed', 'failed', 'cancelled'].includes(status)

export async function api<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch('/api' + path, options)
  if (!response.ok) {
    const body = await response.json().catch(() => ({}))
    const detail = body.detail
    throw new Error(typeof detail === 'string' ? detail : Array.isArray(detail)
      ? detail.map(item => item.msg).join(' / ') : `HTTP ${response.status}`)
  }
  return response.json()
}

export const json = (body: unknown, method = 'POST'): RequestInit => ({
  method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
})
export const sessionRoute = (id: string) => `/sessions/${id}`
export const taskRoute = (task: Task) => `${sessionRoute(task.session_id)}/tasks/${task.id}`
export const artifactUrl = (session: string, id: string) => `/api/sessions/${session}/artifacts/${id}`
