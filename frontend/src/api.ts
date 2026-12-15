const API_BASE = import.meta.env.VITE_API_BASE_URL ?? ''

export interface Job {
  id: string
  job_type: string
  status: 'queued' | 'running' | 'completed' | 'failed' | string
  request: Record<string, unknown>
  progress: Record<string, unknown>
  result: Record<string, unknown> | null
  error: string | null
  created_at: string
  updated_at: string
}

export interface JobAccepted {
  id: string
  job_type: string
  status: string
  status_url: string
}

export interface Agent {
  name: string
  responsibility: string
}

export interface KnowledgeDocument {
  id: string
  title: string
  content: string
  created_at: string
}

export interface ModelRecord {
  provider: string
  model_type: string
  model_id: string | null
  available: boolean
  reason?: string
  details?: Record<string, string | number>
}

export interface SystemInfo {
  python_version: string
  pytorch_version: string
  cuda_available: boolean
  cuda_devices: { name: string; vram_total_mb: number }[]
  system_memory_total_mb: number
  system_memory_available_mb: number
}

export interface ModelCatalog {
  configured_provider: string | null
  models: ModelRecord[]
  fine_tuned_adapters: { path: string; model_id: string }[]
}

export interface ChatMessage {
  role: 'user' | 'assistant'
  content: string
  unverified?: boolean
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      ...(init?.body ? { 'Content-Type': 'application/json' } : {}),
      ...init?.headers,
    },
  })
  const payload: unknown = await response.json().catch(() => null)
  if (!response.ok) {
    const detail =
      typeof payload === 'object' &&
      payload !== null &&
      'detail' in payload &&
      typeof payload.detail === 'string'
        ? payload.detail
        : `Request failed (${response.status})`
    throw new Error(detail)
  }
  return payload as T
}

export interface StreamDone {
  model: { model_id: string; model_type: string; provider: string }
  chunks: number
  latency_ms: number
  time_to_first_token_ms: number
  unverified: boolean
  verification_note: string
}

export interface StreamRequest {
  prompt: string
  provider: 'custom_gpt' | 'pretrained' | 'fine_tuned'
  maxNewTokens?: number
  adapterPath?: string
  messages?: ChatMessage[]
}

/** POST to the SSE endpoint and call onText for each streamed chunk. */
export async function streamGenerate(
  { prompt, provider, maxNewTokens = 80, adapterPath, messages }: StreamRequest,
  onText: (text: string) => void,
): Promise<StreamDone> {
  const response = await fetch(`${API_BASE}/api/models/generate/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      prompt,
      provider,
      ...(messages
        ? { messages: messages.map(({ role, content }) => ({ role, content })) }
        : {}),
      max_new_tokens: maxNewTokens,
      temperature: 0.8,
      top_k: 40,
      top_p: 0.95,
      repetition_penalty: 1.1,
      ...(adapterPath ? { adapter_path: adapterPath } : {}),
    }),
  })
  if (!response.ok || !response.body) {
    const payload: unknown = await response.json().catch(() => null)
    const detail =
      typeof payload === 'object' && payload !== null && 'detail' in payload &&
      typeof payload.detail === 'string'
        ? payload.detail
        : `Request failed (${response.status})`
    throw new Error(detail)
  }
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader()
  let buffer = ''
  let done: StreamDone | null = null
  for (;;) {
    const { value, done: finished } = await reader.read()
    if (finished) break
    buffer += value
    let boundary = buffer.indexOf('\n\n')
    while (boundary !== -1) {
      const block = buffer.slice(0, boundary)
      buffer = buffer.slice(boundary + 2)
      boundary = buffer.indexOf('\n\n')
      const event = /^event: (.*)$/m.exec(block)?.[1]
      const data = /^data: (.*)$/m.exec(block)?.[1]
      if (!event || data === undefined) continue
      const payload = JSON.parse(data) as Record<string, unknown>
      if (event === 'token') onText(String(payload.text ?? ''))
      else if (event === 'done') done = payload as unknown as StreamDone
      else if (event === 'error') throw new Error(String(payload.detail ?? 'Generation failed'))
    }
  }
  if (!done) throw new Error('The generation stream ended unexpectedly.')
  return done
}

export const api = {
  health: () => request<{ status: string; database: string }>('/api/health'),
  system: () => request<SystemInfo>('/api/system'),
  models: () => request<ModelCatalog>('/api/models'),
  agents: () => request<Agent[]>('/api/agents'),
  history: (limit = 50) =>
    request<Job[]>(`/api/history?limit=${encodeURIComponent(limit)}`),
  job: (id: string, type: string) => {
    const path =
      type === 'gpt_training'
        ? `/api/gpt/training/${id}`
        : type === 'fine_tuning'
          ? `/api/finetuning/${id}`
          : type === 'agent_task'
            ? `/api/agents/tasks/${id}`
            : `/api/jobs/${id}`
    return request<Job>(path)
  },
  submitAgentTask: (task: string, approveWrite: boolean, useModel: boolean) =>
    request<JobAccepted>('/api/agents/tasks', {
      method: 'POST',
      body: JSON.stringify({
        task,
        approve_write: approveWrite,
        use_configured_model: useModel,
      }),
    }),
  trainGPT: (payload: {
    model: Record<string, number>
    training: Record<string, number>
  }) =>
    request<JobAccepted>('/api/gpt/train', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  fineTune: (allowModelDownload: boolean, use4bit: boolean) =>
    request<JobAccepted>('/api/finetuning/train', {
      method: 'POST',
      body: JSON.stringify({
        allow_model_download: allowModelDownload,
        use_4bit: use4bit,
      }),
    }),
  generate: (
    prompt: string,
    provider: 'custom_gpt' | 'pretrained' | 'fine_tuned',
    maxNewTokens = 80,
    adapterPath?: string,
    messages?: ChatMessage[],
  ) =>
    request<{
      model: { model_id: string; model_type: string }
      text: string
      unverified: boolean
      verification_note: string
    }>(
      '/api/models/generate',
      {
        method: 'POST',
        body: JSON.stringify({
          prompt,
          provider,
          ...(messages
            ? {
                messages: messages.map(({ role, content }) => ({ role, content })),
              }
            : {}),
          max_new_tokens: maxNewTokens,
          temperature: 0.8,
          top_k: 40,
          ...(adapterPath ? { adapter_path: adapterPath } : {}),
        }),
      },
    ),
  knowledge: (query = '') =>
    request<KnowledgeDocument[]>(
      `/api/knowledge?limit=100${query ? `&query=${encodeURIComponent(query)}` : ''}`,
    ),
  addKnowledge: (title: string, content: string) =>
    request<KnowledgeDocument>('/api/knowledge', {
      method: 'POST',
      body: JSON.stringify({ title, content }),
    }),
  deleteKnowledge: (id: string) =>
    request<void>(`/api/knowledge/${id}`, { method: 'DELETE' }),
}

export function getApiBase(): string {
  return API_BASE || window.location.origin
}
