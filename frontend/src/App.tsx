import { useCallback, useEffect, useMemo, useState } from 'react'
import type { FormEvent, ReactNode } from 'react'
import {
  api,
  getApiBase,
  streamGenerate,
  type Agent,
  type ChatMessage,
  type Job,
  type JobAccepted,
  type KnowledgeDocument,
  type ModelCatalog,
  type SystemInfo,
} from './api'
import { Markdown } from './Markdown'
import { ReportActions } from './ReportActions'
import { ModelDetails } from './ModelDetails'
import './App.css'

type PageId =
  | 'dashboard'
  | 'chat'
  | 'agents'
  | 'monitor'
  | 'training'
  | 'finetuning'
  | 'models'
  | 'knowledge'
  | 'history'
  | 'settings'

type ChatEntry = {
  id: string
  prompt: string
  job: Job | null
  error?: string
}

type LossPoint = {
  step: number
  train_loss: number
  validation_loss: number
}

const navigation: { id: PageId; label: string; icon: string; section: string }[] = [
  { id: 'dashboard', label: 'Overview', icon: 'grid', section: 'Workspace' },
  { id: 'chat', label: 'AI Chat', icon: 'chat', section: 'Workspace' },
  { id: 'agents', label: 'Agents', icon: 'users', section: 'Workspace' },
  { id: 'monitor', label: 'Execution monitor', icon: 'activity', section: 'Workspace' },
  { id: 'training', label: 'GPT training lab', icon: 'cpu', section: 'Models' },
  { id: 'finetuning', label: 'Fine-tuning lab', icon: 'sliders', section: 'Models' },
  { id: 'models', label: 'Model management', icon: 'layers', section: 'Models' },
  { id: 'knowledge', label: 'Knowledge base', icon: 'book', section: 'Data' },
  { id: 'history', label: 'Task history', icon: 'history', section: 'Data' },
  { id: 'settings', label: 'Settings', icon: 'settings', section: 'System' },
]

function Icon({ name, size = 18 }: { name: string; size?: number }) {
  const paths: Record<string, ReactNode> = {
    grid: <><rect x="3" y="3" width="7" height="7" rx="1" /><rect x="14" y="3" width="7" height="7" rx="1" /><rect x="3" y="14" width="7" height="7" rx="1" /><rect x="14" y="14" width="7" height="7" rx="1" /></>,
    chat: <><path d="M20 11.5a7.5 7.5 0 0 1-7.5 7.5H6l-3 2v-6a7.5 7.5 0 1 1 17-3.5Z" /><path d="M8 11h8M8 14h5" /></>,
    users: <><circle cx="9" cy="8" r="3" /><path d="M3 20v-1a6 6 0 0 1 12 0v1M16 5.2a3 3 0 0 1 0 5.6M18 14a5 5 0 0 1 3 4.6V20" /></>,
    activity: <><path d="M3 12h4l3-8 4 16 3-8h4" /><circle cx="12" cy="12" r="10" /></>,
    cpu: <><rect x="6" y="6" width="12" height="12" rx="2" /><path d="M9 9h6v6H9zM9 1v3m6-3v3M9 20v3m6-3v3M1 9h3m-3 6h3m16-6h3m-3 6h3" /></>,
    sliders: <><path d="M4 21v-7m0-4V3m8 18v-9m0-4V3m8 18v-5m0-4V3" /><path d="M2 14h4m4-6h4m4 8h4" /></>,
    layers: <><path d="m12 3 9 5-9 5-9-5 9-5Z" /><path d="m3 12 9 5 9-5M3 16l9 5 9-5" /></>,
    book: <><path d="M4 5.5A2.5 2.5 0 0 1 6.5 3H20v17H6.5A2.5 2.5 0 0 0 4 22V5.5Z" /><path d="M4 18a2.5 2.5 0 0 1 2.5-2.5H20M8 7h8" /></>,
    history: <><path d="M3 12a9 9 0 1 0 2.6-6.4L3 8" /><path d="M3 3v5h5m4-1v5l3 2" /></>,
    settings: <><circle cx="12" cy="12" r="3" /><path d="m19.4 15 .1.1 1.4 1.1-1.4 2.4-1.8-.6a8 8 0 0 1-1.6.9l-.3 1.9h-2.8l-.3-1.9a8 8 0 0 1-1.6-.9l-1.8.6-1.4-2.4 1.4-1.1A8 8 0 0 1 7 13.2l-1.9-.3v-2.8l1.9-.3a8 8 0 0 1 .9-1.6L6.5 6.4 7.9 4l1.8.6a8 8 0 0 1 1.6-.9l.3-1.9h2.8l.3 1.9a8 8 0 0 1 1.6.9l1.8-.6 1.4 2.4-1.4 1.1a8 8 0 0 1 .9 1.6l1.9.3v2.8l-1.9.3a8 8 0 0 1-.9 1.6Z" /></>,
    plus: <><path d="M12 5v14M5 12h14" /></>,
    arrow: <><path d="M5 12h14m-7-7 7 7-7 7" /></>,
    refresh: <><path d="M20 7v5h-5M4 17v-5h5" /><path d="M5.5 9a7 7 0 0 1 11.8-2L20 12M4 12l2.7 5a7 7 0 0 0 11.8-2" /></>,
    send: <><path d="m22 2-7 20-4-9-9-4Z" /><path d="M22 2 11 13" /></>,
    check: <path d="m5 12 4 4L19 6" />,
    alert: <><path d="M10.3 3.9 2.6 17.2A2 2 0 0 0 4.3 20h15.4a2 2 0 0 0 1.7-2.8L13.7 3.9a2 2 0 0 0-3.4 0Z" /><path d="M12 9v4m0 4h.01" /></>,
    search: <><circle cx="11" cy="11" r="7" /><path d="m20 20-4-4" /></>,
    trash: <><path d="M3 6h18m-2 0-.9 14H5.9L5 6m4 0V4h6v2m-5 4v6m4-6v6" /></>,
    zap: <path d="m13 2-3 9h7L9 22l3-9H5l8-11Z" />,
  }
  return (
    <svg
      aria-hidden="true"
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.7"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      {paths[name] ?? paths.grid}
    </svg>
  )
}

function formatTime(value?: string) {
  if (!value) return '—'
  const date = new Date(value)
  return new Intl.DateTimeFormat(undefined, {
    month: 'short',
    day: 'numeric',
    hour: 'numeric',
    minute: '2-digit',
  }).format(date)
}

function displayStatus(status?: string) {
  return (status ?? 'unknown').replaceAll('_', ' ')
}

function StatusBadge({ status }: { status?: string }) {
  return <span className={`status-badge status-${status ?? 'unknown'}`}>{displayStatus(status)}</span>
}

function EmptyState({
  icon,
  title,
  detail,
}: {
  icon: string
  title: string
  detail: string
}) {
  return (
    <div className="empty-state">
      <span className="empty-icon"><Icon name={icon} size={22} /></span>
      <strong>{title}</strong>
      <p>{detail}</p>
    </div>
  )
}

function LossChart({ points }: { points: LossPoint[] }) {
  if (points.length < 2) {
    return (
      <div className="chart-empty">
        <div className="chart-grid" />
        <span>Training loss will appear after the first evaluation checkpoint.</span>
      </div>
    )
  }
  const allValues = points.flatMap((point) => [point.train_loss, point.validation_loss])
  const minimum = Math.min(...allValues)
  const maximum = Math.max(...allValues)
  const spread = maximum - minimum || 1
  const coords = (value: number, index: number) => {
    const x = 12 + (index / (points.length - 1)) * 376
    const y = 132 - ((value - minimum) / spread) * 112
    return `${x},${y}`
  }
  return (
    <div className="loss-chart">
      <svg viewBox="0 0 400 150" role="img" aria-label="Training and validation loss chart">
        <path className="chart-grid-line" d="M12 20H388M12 76H388M12 132H388" />
        <polyline
          className="chart-line train-line"
          points={points.map((point, index) => coords(point.train_loss, index)).join(' ')}
        />
        <polyline
          className="chart-line validation-line"
          points={points.map((point, index) => coords(point.validation_loss, index)).join(' ')}
        />
      </svg>
      <div className="chart-legend">
        <span><i className="legend-dot train-dot" /> Training</span>
        <span><i className="legend-dot validation-dot" /> Validation</span>
        <span className="chart-range">Loss range {minimum.toFixed(2)}–{maximum.toFixed(2)}</span>
      </div>
    </div>
  )
}

function App() {
  const [page, setPage] = useState<PageId>('dashboard')
  const [apiOnline, setApiOnline] = useState(false)
  const [apiError, setApiError] = useState('')
  const [system, setSystem] = useState<SystemInfo | null>(null)
  const [catalog, setCatalog] = useState<ModelCatalog | null>(null)
  const [agents, setAgents] = useState<Agent[]>([])
  const [jobs, setJobs] = useState<Job[]>([])
  const [chatEntries, setChatEntries] = useState<ChatEntry[]>([])
  const [chatMessages, setChatMessages] = useState<ChatMessage[]>([])
  const [chatMode, setChatMode] = useState<'model' | 'agents'>('model')
  const [chatDraft, setChatDraft] = useState('')
  const [approveWrites, setApproveWrites] = useState(false)
  const [useConfiguredModel, setUseConfiguredModel] = useState(false)
  const [knowledge, setKnowledge] = useState<KnowledgeDocument[]>([])
  const [knowledgeQuery, setKnowledgeQuery] = useState('')
  const [knowledgeTitle, setKnowledgeTitle] = useState('')
  const [knowledgeContent, setKnowledgeContent] = useState('')
  const [knowledgeError, setKnowledgeError] = useState('')
  const [knowledgeBusy, setKnowledgeBusy] = useState(false)
  const [gptSteps, setGptSteps] = useState(200)
  const [gptBatch, setGptBatch] = useState(4)
  const [trainingJob, setTrainingJob] = useState<Job | null>(null)
  const [fineTuningJob, setFineTuningJob] = useState<Job | null>(null)
  const [allowModelDownload, setAllowModelDownload] = useState(false)
  const [use4bit, setUse4bit] = useState(false)
  const [generationPrompt, setGenerationPrompt] = useState('NEXUS AI is')
  const [generationProvider, setGenerationProvider] = useState<'custom_gpt' | 'pretrained' | 'fine_tuned'>('custom_gpt')
  const [generationAdapter, setGenerationAdapter] = useState('')
  const [generationResult, setGenerationResult] = useState('')
  const [generationModel, setGenerationModel] = useState('')
  const [generationError, setGenerationError] = useState('')
  const [generationBusy, setGenerationBusy] = useState(false)
  const [busy, setBusy] = useState(false)
  const [notice, setNotice] = useState('')

  const refresh = useCallback(async () => {
    try {
      const [health, systemInfo, models, recentJobs, agentList] = await Promise.all([
        api.health(),
        api.system(),
        api.models(),
        api.history(50),
        api.agents(),
      ])
      setApiOnline(health.status === 'ok')
      setApiError('')
      setSystem(systemInfo)
      setCatalog(models)
      setJobs(recentJobs)
      setAgents(agentList)
      setTrainingJob(
        recentJobs.find((job) => job.job_type === 'gpt_training') ?? null,
      )
      setFineTuningJob(
        recentJobs.find((job) => job.job_type === 'fine_tuning') ?? null,
      )
    } catch (error) {
      setApiOnline(false)
      setApiError(error instanceof Error ? error.message : 'Backend is unavailable')
    }
  }, [])

  useEffect(() => {
    const initial = window.setTimeout(() => void refresh(), 0)
    const timer = window.setInterval(() => void refresh(), 12000)
    return () => {
      window.clearTimeout(initial)
      window.clearInterval(timer)
    }
  }, [refresh])

  const replaceJob = useCallback((job: Job) => {
    setJobs((current) => [job, ...current.filter((item) => item.id !== job.id)].slice(0, 100))
    setChatEntries((current) =>
      current.map((entry) => (entry.id === job.id ? { ...entry, job } : entry)),
    )
    if (job.job_type === 'gpt_training') setTrainingJob(job)
    if (job.job_type === 'fine_tuning') setFineTuningJob(job)
  }, [])

  const watchJob = useCallback(
    async (accepted: JobAccepted) => {
      for (let attempt = 0; attempt < 900; attempt += 1) {
        await new Promise((resolve) => window.setTimeout(resolve, 1000))
        try {
          const job = await api.job(accepted.id, accepted.job_type)
          replaceJob(job)
          if (job.status === 'completed' || job.status === 'failed') return
        } catch (error) {
          setNotice(error instanceof Error ? error.message : 'Could not refresh job status')
          return
        }
      }
      setNotice(`Job ${accepted.id} is still running. Check Task history for updates.`)
    },
    [replaceJob],
  )

  const counts = useMemo(
    () => ({
      total: jobs.length,
      completed: jobs.filter((job) => job.status === 'completed').length,
      failed: jobs.filter((job) => job.status === 'failed').length,
      activeAgents: jobs.filter(
        (job) => job.job_type === 'agent_task' && ['queued', 'running'].includes(job.status),
      ).length,
    }),
    [jobs],
  )

  const recentLoss = useMemo(() => {
    const job = jobs.find(
      (item) => item.job_type === 'gpt_training' && item.status === 'completed' && item.result,
    )
    return (job?.result?.history as LossPoint[] | undefined) ?? []
  }, [jobs])

  const pageTitle = navigation.find((item) => item.id === page)?.label ?? 'Overview'

  async function submitChat(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const prompt = chatDraft.trim()
    if (!prompt) return
    setBusy(true)
    setNotice('')
    if (chatMode === 'model') {
      const userMessage: ChatMessage = { role: 'user', content: prompt }
      const messages = [...chatMessages.slice(-14), userMessage]
      setChatMessages((current) => [...current, userMessage])
      setChatDraft('')
      setChatMessages((current) => [
        ...current,
        { role: 'assistant', content: '', unverified: true },
      ])
      const updateReply = (update: (reply: ChatMessage) => ChatMessage) =>
        setChatMessages((current) => [
          ...current.slice(0, -1),
          update(current[current.length - 1]),
        ])
      try {
        await streamGenerate(
          { prompt, provider: 'pretrained', maxNewTokens: 160, messages },
          (text) => updateReply((reply) => ({ ...reply, content: reply.content + text })),
        )
      } catch (error) {
        setChatMessages((current) =>
          current[current.length - 1]?.content ? current : current.slice(0, -1),
        )
        setNotice(error instanceof Error ? error.message : 'Model response failed')
      } finally {
        setBusy(false)
      }
      return
    }
    try {
      const accepted = await api.submitAgentTask(prompt, approveWrites, useConfiguredModel)
      setChatDraft('')
      setChatEntries((current) => [{ id: accepted.id, prompt, job: null }, ...current])
      void watchJob(accepted)
    } catch (error) {
      setNotice(error instanceof Error ? error.message : 'Could not submit task')
    } finally {
      setBusy(false)
    }
  }

  async function startGPTTraining(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setBusy(true)
    setNotice('')
    try {
      const accepted = await api.trainGPT({
        model: {
          vocab_size: 256,
          max_seq_len: 128,
          n_layers: 4,
          n_heads: 4,
          d_model: 128,
          d_ff: 512,
          dropout: 0.1,
        },
        training: {
          batch_size: gptBatch,
          max_steps: gptSteps,
          learning_rate: 0.0003,
          weight_decay: 0.01,
          validation_fraction: 0.1,
          eval_interval: Math.max(1, Math.min(20, gptSteps)),
          eval_batches: 4,
          seed: 1337,
        },
      })
      setTrainingJob({
        id: accepted.id,
        job_type: accepted.job_type,
        status: accepted.status,
        request: {},
        progress: {},
        result: null,
        error: null,
        created_at: new Date().toISOString(),
        updated_at: new Date().toISOString(),
      })
      void watchJob(accepted)
    } catch (error) {
      setNotice(error instanceof Error ? error.message : 'Could not start training')
    } finally {
      setBusy(false)
    }
  }

  async function startFineTuning(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setBusy(true)
    setNotice('')
    try {
      const accepted = await api.fineTune(allowModelDownload, use4bit)
      setFineTuningJob({
        id: accepted.id,
        job_type: accepted.job_type,
        status: accepted.status,
        request: {},
        progress: {},
        result: null,
        error: null,
        created_at: new Date().toISOString(),
        updated_at: new Date().toISOString(),
      })
      void watchJob(accepted)
    } catch (error) {
      setNotice(error instanceof Error ? error.message : 'Could not start fine-tuning')
    } finally {
      setBusy(false)
    }
  }

  async function generateText(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setGenerationBusy(true)
    setGenerationError('')
    setGenerationResult('')
    try {
      const result = await streamGenerate(
        {
          prompt: generationPrompt,
          provider: generationProvider,
          maxNewTokens: 80,
          adapterPath:
            generationProvider === 'fine_tuned' ? generationAdapter || undefined : undefined,
        },
        (text) => setGenerationResult((current) => current + text),
      )
      setGenerationModel(
        `${result.model.model_id} · ${result.latency_ms} ms · first token ${result.time_to_first_token_ms} ms`,
      )
    } catch (error) {
      setGenerationError(error instanceof Error ? error.message : 'Generation failed')
    } finally {
      setGenerationBusy(false)
    }
  }

  async function loadKnowledge(query = knowledgeQuery) {
    setKnowledgeBusy(true)
    setKnowledgeError('')
    try {
      setKnowledge(await api.knowledge(query))
    } catch (error) {
      setKnowledgeError(error instanceof Error ? error.message : 'Could not load knowledge')
    } finally {
      setKnowledgeBusy(false)
    }
  }

  async function addDocument(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setKnowledgeBusy(true)
    setKnowledgeError('')
    try {
      await api.addKnowledge(knowledgeTitle.trim(), knowledgeContent.trim())
      setKnowledgeTitle('')
      setKnowledgeContent('')
      await loadKnowledge('')
    } catch (error) {
      setKnowledgeError(error instanceof Error ? error.message : 'Could not save document')
    } finally {
      setKnowledgeBusy(false)
    }
  }

  async function deleteDocument(document: KnowledgeDocument) {
    setKnowledgeError('')
    try {
      await api.deleteKnowledge(document.id)
      await loadKnowledge()
    } catch (error) {
      setKnowledgeError(error instanceof Error ? error.message : 'Could not delete document')
    }
  }

  function submitFineTuneConsent(event: FormEvent<HTMLFormElement>) {
    void startFineTuning(event)
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <button
          aria-label="Return to the NEXUS AI overview"
          className="brand"
          onClick={() => setPage('dashboard')}
          type="button"
        >
          <div className="brand-mark"><span>N</span><i /></div>
          <div><strong>NEXUS</strong><small>AI OPERATIONS</small></div>
        </button>
        <div className="workspace-switcher">
          <div className="workspace-avatar">NX</div>
          <div><strong>Local workspace</strong><small>Personal environment</small></div>
          <span className="chevron">⌄</span>
        </div>
        {['Workspace', 'Models', 'Data', 'System'].map((section) => (
          <div className="nav-section" key={section}>
            <span className="nav-section-label">{section}</span>
            {navigation.filter((item) => item.section === section).map((item) => (
              <button
                aria-label={item.label}
                className={`nav-item ${page === item.id ? 'active' : ''}`}
                key={item.id}
                onClick={() => {
                  setPage(item.id)
                  if (item.id === 'knowledge') void loadKnowledge('')
                }}
                type="button"
              >
                <Icon name={item.icon} />
                <span>{item.label}</span>
                {item.id === 'monitor' && counts.activeAgents > 0 && (
                  <b className="nav-count">{counts.activeAgents}</b>
                )}
              </button>
            ))}
          </div>
        ))}
        <div className="sidebar-bottom">
          <div className="sidebar-model">
            <div className="model-orb"><Icon name="zap" size={15} /></div>
            <div>
              <span>ACTIVE MODEL</span>
              <strong>{catalog?.configured_provider ?? 'Not configured'}</strong>
            </div>
            <span className={`tiny-dot ${apiOnline ? 'online' : ''}`} />
          </div>
          <div className="profile">
            <div className="profile-avatar">HP</div>
            <div><strong>Local operator</strong><small>Workspace admin</small></div>
            <button type="button" aria-label="Open settings" onClick={() => setPage('settings')}>
              <Icon name="settings" size={17} />
            </button>
          </div>
        </div>
      </aside>

      <main className="main-area">
        <header className="topbar">
          <div className="breadcrumb"><span>Workspace</span><b>/</b><strong>{pageTitle}</strong></div>
          <div className="topbar-actions">
            <span className={`connection ${apiOnline ? 'connected' : 'disconnected'}`}>
              <i /> {apiOnline ? 'API connected' : 'API offline'}
            </span>
            <button className="icon-button" type="button" aria-label="Refresh data" onClick={() => void refresh()}>
              <Icon name="refresh" />
            </button>
            <div className="topbar-avatar">HP</div>
          </div>
        </header>

        <div className="page-content">
          {apiError && (
            <div className="alert-banner">
              <Icon name="alert" />
              <div><strong>Backend unavailable</strong><span>{apiError}. Start the FastAPI service to enable live operations.</span></div>
              <button type="button" onClick={() => void refresh()}>Retry</button>
            </div>
          )}
          {notice && (
            <div className="notice-banner">
              <span>{notice}</span>
              <button type="button" aria-label="Dismiss" onClick={() => setNotice('')}>×</button>
            </div>
          )}

          {page === 'dashboard' && (
            <section>
              <div className="page-heading">
                <div><span className="eyebrow">OVERVIEW / LOCAL ENVIRONMENT</span><h1>AI operations, in one place.</h1><p>Monitor models, training runs, and agent work from your local NEXUS workspace.</p></div>
                <button className="button button-primary" type="button" onClick={() => setPage('chat')}><Icon name="plus" /> New task</button>
              </div>
              <div className="metric-grid">
                <MetricCard label="Recent jobs" value={counts.total.toString().padStart(2, '0')} detail="Latest 50 API jobs" icon="layers" accent="violet" />
                <MetricCard label="Completed" value={counts.completed.toString().padStart(2, '0')} detail="Jobs finished successfully" icon="check" accent="green" />
                <MetricCard label="Failed" value={counts.failed.toString().padStart(2, '0')} detail="Jobs needing attention" icon="alert" accent="red" />
                <MetricCard label="Active agents" value={counts.activeAgents.toString().padStart(2, '0')} detail="Queued or running tasks" icon="activity" accent="blue" />
              </div>
              <div className="dashboard-grid">
                <div className="panel loss-panel">
                  <div className="panel-heading"><div><span className="eyebrow">MODEL TRAINING</span><h2>Training progress</h2></div><button className="text-button" type="button" onClick={() => setPage('training')}>Open lab <Icon name="arrow" size={15} /></button></div>
                  {recentLoss.length > 0 && <div className="chart-summary"><strong>{recentLoss[recentLoss.length - 1].train_loss.toFixed(3)}</strong><span>latest training loss</span><strong>{recentLoss[recentLoss.length - 1].validation_loss.toFixed(3)}</strong><span>validation loss</span></div>}
                  <LossChart points={recentLoss} />
                </div>
                <div className="panel system-panel">
                  <div className="panel-heading"><div><span className="eyebrow">RUNTIME</span><h2>System health</h2></div><span className={`health-pill ${apiOnline ? 'healthy' : 'warning'}`}><i />{apiOnline ? 'Operational' : 'Offline'}</span></div>
                  <div className="system-row"><span><Icon name="cpu" size={16} /> GPU acceleration</span><strong>{system?.cuda_available ? 'CUDA ready' : 'CPU mode'}</strong></div>
                  <div className="system-row"><span><Icon name="layers" size={16} /> Device</span><strong>{system?.cuda_devices[0]?.name ?? 'CPU fallback'}</strong></div>
                  <div className="system-row"><span><Icon name="activity" size={16} /> Available RAM</span><strong>{system ? `${(system.system_memory_available_mb / 1024).toFixed(1)} GB` : '—'}</strong></div>
                  <div className="system-row"><span><Icon name="zap" size={16} /> PyTorch</span><strong>{system?.pytorch_version ?? '—'}</strong></div>
                  <div className="runtime-note">{system?.cuda_devices[0] ? `${system.cuda_devices[0].vram_total_mb} MiB VRAM detected` : 'GPU not required; CPU fallback is available.'}</div>
                </div>
              </div>
              <div className="panel recent-panel">
                <div className="panel-heading"><div><span className="eyebrow">ACTIVITY</span><h2>Recent tasks</h2></div><button className="text-button" type="button" onClick={() => setPage('history')}>View history <Icon name="arrow" size={15} /></button></div>
                <JobTable jobs={jobs.slice(0, 6)} onSelect={() => setPage('history')} />
              </div>
            </section>
          )}

          {page === 'chat' && (
            <section>
              <div className="page-heading"><div><span className="eyebrow">{chatMode === 'model' ? 'LOCAL PRETRAINED MODEL' : 'NEXUS AGENT WORKFLOW'}</span><h1>{chatMode === 'model' ? 'Chat with NEXUS' : 'Automate a task'}</h1><p>{chatMode === 'model' ? 'Ask SmolLM2-135M-Instruct a question. This model runs locally and does not use agent tools.' : 'Submit a task to the local planner, researcher, analyst, documenter, and reviewer.'}</p></div><span className="workflow-chip"><i /> {chatMode === 'model' ? 'SmolLM2 · local' : 'Five-agent workflow'}</span></div>
              <div className="chat-layout">
                <div className="panel chat-panel">
                  <div className="chat-mode-bar">
                    <button className={`button ${chatMode === 'model' ? 'button-primary' : 'button-secondary'}`} type="button" onClick={() => setChatMode('model')}>Model chat</button>
                    <button className={`button ${chatMode === 'agents' ? 'button-primary' : 'button-secondary'}`} type="button" onClick={() => setChatMode('agents')}>Agent task</button>
                  </div>
                  <div className="chat-feed">
                    {chatMode === 'model' ? chatMessages.length === 0 ? (
                      <EmptyState icon="chat" title="Start a model conversation" detail="SmolLM2 is a compact instruction model. It can answer basic questions, but may be inaccurate and has no access to workspace files." />
                    ) : chatMessages.map((message, index) => (
                      <div className="conversation-item" key={`${index}-${message.role}`}>
                        <div className={message.role === 'user' ? 'user-message' : 'assistant-message'}>
                          {message.role === 'user' ? <span className="profile-avatar small-avatar">HP</span> : <div className="assistant-mark">S</div>}
                          <div className="assistant-body">
                            <div className="message-label">{message.role === 'user' ? 'YOU' : `SMOLLM2 · PRETRAINED${message.unverified ? ' · UNVERIFIED' : ''}`}</div>
                            {message.role === 'user' ? <p>{message.content}</p> : <pre className="report-output">{message.content || '(The model returned an empty response.)'}</pre>}
                            {message.role === 'assistant' && message.unverified && <p className="verification-note">Not independently verified. Check important claims against reliable sources.</p>}
                          </div>
                        </div>
                      </div>
                    )) : chatEntries.length === 0 ? (
                      <EmptyState icon="chat" title="Start a workspace task" detail="Ask the agents to research approved local files and create a source-attributed report." />
                    ) : chatEntries.map((entry) => (
                      <div className="conversation-item" key={entry.id}>
                        <div className="user-message"><span className="profile-avatar small-avatar">HP</span><div><span className="message-label">YOU · {formatTime(entry.job?.created_at)}</span><p>{entry.prompt}</p></div></div>
                        <div className="assistant-message"><div className="assistant-mark">N</div><div className="assistant-body"><div className="message-label">NEXUS AGENTS <StatusBadge status={entry.job?.status ?? 'queued'} /></div>
                          {!entry.job && <p className="muted">Task accepted. Waiting for the first status update…</p>}
                          {entry.job?.status === 'queued' || entry.job?.status === 'running' ? <div className="running-state"><span className="spinner" /> Agents are {entry.job.status === 'queued' ? 'queued' : 'working'} on this task…</div> : null}
                          {entry.job?.error && <div className="inline-error"><Icon name="alert" size={16} />{entry.job.error}</div>}
                          {typeof entry.job?.result?.final_response === 'string' && <><Markdown source={entry.job.result.final_response} /><ReportActions markdown={entry.job.result.final_response} prompt={entry.prompt} createdAt={entry.job.created_at} /></>}
                          {Array.isArray(entry.job?.result?.execution_log) && <ExecutionSteps events={entry.job.result.execution_log as { agent: string; message: string }[]} />}
                        </div></div>
                      </div>
                    ))}
                  </div>
                  <form className="chat-composer" onSubmit={(event) => void submitChat(event)}>
                    <textarea value={chatDraft} onChange={(event) => setChatDraft(event.target.value)} placeholder={chatMode === 'model' ? 'Ask the local model a question…' : 'Describe a task for your agents…'} rows={3} maxLength={4000} />
                    <div className="composer-footer">
                      <div className="composer-options">
                        {chatMode === 'agents' ? <>
                          <label className="checkbox-line"><input type="checkbox" checked={useConfiguredModel} onChange={(event) => setUseConfiguredModel(event.target.checked)} /> Add optional, unverified model supplement</label>
                          <label className="checkbox-line approval-checkbox"><input type="checkbox" checked={approveWrites} onChange={(event) => setApproveWrites(event.target.checked)} /> Approve requested report writes</label>
                        </> : <span className="form-hint">Conversation context is kept in this browser session; no tools are called.</span>}
                      </div>
                      <button className="button button-primary" type="submit" disabled={busy || !chatDraft.trim() || !apiOnline}>{busy ? (chatMode === 'model' ? 'Generating…' : 'Submitting…') : (chatMode === 'model' ? 'Send' : 'Run task')} <Icon name="send" size={16} /></button>
                    </div>
                  </form>
                </div>
                <aside className="panel chat-side">
                  {chatMode === 'model' ? <>
                    <span className="eyebrow">ACTIVE CHAT MODEL</span><h3>SmolLM2-135M-Instruct</h3>
                    <p className="muted">A small open-weight model loaded locally from Hugging Face. It is separate from the educational NEXUS GPT and is not expected to match larger commercial models.</p>
                    <button className="text-button" type="button" onClick={() => setPage('models')}>View model status <Icon name="arrow" size={15} /></button>
                  </> : <>
                    <span className="eyebrow">WORKFLOW</span><h3>How the agents collaborate</h3>
                    <AgentSequence agents={agents} />
                    <div className="permission-note"><Icon name="check" size={16} /><span>File reads stay inside the project workspace. Report writes need your explicit approval.</span></div>
                  </>}
                </aside>
              </div>
            </section>
          )}

          {page === 'agents' && (
            <section>
              <div className="page-heading"><div><span className="eyebrow">WORKFLOW / SPECIALISTS</span><h1>Agent management</h1><p>Specialized agents coordinate through the local LangGraph workflow.</p></div><button className="button button-primary" onClick={() => setPage('chat')} type="button"><Icon name="plus" /> Launch task</button></div>
              <div className="agent-grid">{agents.map((agent, index) => <div className="panel agent-card" key={agent.name}><div className="agent-card-top"><div className={`agent-avatar agent-color-${index}`}>{agent.name.slice(0, 1).toUpperCase()}</div><StatusBadge status="ready" /></div><h2>{titleCase(agent.name)} Agent</h2><p>{agent.responsibility}</p><div className="agent-card-bottom"><span>LOCAL WORKFLOW</span><span className="agent-index">0{index + 1}</span></div></div>)}</div>
              <div className="panel note-panel"><Icon name="alert" /><div><strong>Model use is configurable</strong><p>The planner, researcher, and reviewer use deterministic local logic. The analyst can add a clearly labeled, unverified model-generated supplement when enabled for a task.</p></div></div>
            </section>
          )}

          {page === 'monitor' && (
            <section>
              <div className="page-heading"><div><span className="eyebrow">LIVE OPERATIONS</span><h1>Execution monitor</h1><p>Track queued and running jobs and inspect each agent&apos;s execution trace.</p></div><button className="button button-secondary" onClick={() => void refresh()} type="button"><Icon name="refresh" /> Refresh</button></div>
              <div className="monitor-summary"><MetricCard label="Queued" value={jobs.filter((job) => job.status === 'queued').length.toString()} detail="Waiting for worker" icon="history" accent="blue" /><MetricCard label="Running" value={jobs.filter((job) => job.status === 'running').length.toString()} detail="Currently executing" icon="activity" accent="violet" /><MetricCard label="Background worker" value="1" detail="Serial training queue" icon="cpu" accent="green" /></div>
              <div className="panel"><div className="panel-heading"><div><span className="eyebrow">JOB QUEUE</span><h2>Current and recent executions</h2></div></div><JobTable jobs={jobs} onSelect={() => setPage('history')} /></div>
            </section>
          )}

          {page === 'training' && (
            <section>
              <div className="page-heading"><div><span className="eyebrow">NEXUS-LLM / FROM SCRATCH</span><h1>GPT training lab</h1><p>Train the compact decoder-only Transformer on the included local sample corpus.</p></div><span className="model-type-chip">CUSTOM · EDUCATIONAL</span></div>
              <div className="training-layout">
                <div className="panel training-config">
                  <div className="panel-heading"><div><span className="eyebrow">RUN CONFIGURATION</span><h2>Training parameters</h2></div></div>
                  <form className="form-stack" onSubmit={(event) => void startGPTTraining(event)}>
                    <div className="form-grid"><label>Training steps<input type="number" min="1" max="5000" value={gptSteps} onChange={(event) => setGptSteps(Number(event.target.value))} /></label><label>Batch size<input type="number" min="1" max="32" value={gptBatch} onChange={(event) => setGptBatch(Number(event.target.value))} /></label></div>
                    <div className="config-summary"><div><span>Architecture</span><strong>4 layers · 4 heads · 128 width</strong></div><div><span>Dataset</span><strong>Local CC0 sample corpus</strong></div><div><span>Device</span><strong>{system?.cuda_available ? 'CUDA when available' : 'CPU fallback'}</strong></div></div>
                    <p className="form-hint">The model is educational and is not expected to produce coherent general-purpose answers. Training runs asynchronously.</p>
                    <button className="button button-primary full-button" type="submit" disabled={busy || !apiOnline}>{busy ? 'Starting…' : 'Start training'} <Icon name="arrow" size={16} /></button>
                  </form>
                </div>
                <div className="panel training-progress">
                  <div className="panel-heading"><div><span className="eyebrow">TRAINING STATUS</span><h2>Loss metrics</h2></div>{trainingJob && <StatusBadge status={trainingJob.status} />}</div>
                  {trainingJob ? <><div className="progress-metrics"><div><span>Current step</span><strong>{String(trainingJob.progress.step ?? '—')}</strong></div><div><span>Train loss</span><strong>{Number(trainingJob.progress.train_loss ?? 0).toFixed(3)}</strong></div><div><span>Validation loss</span><strong>{Number(trainingJob.progress.validation_loss ?? 0).toFixed(3)}</strong></div></div><LossChart points={(trainingJob.result?.history as LossPoint[] | undefined) ?? []} />{trainingJob.result?.checkpoint && <div className="checkpoint-info"><Icon name="check" size={15} /> Checkpoint saved to <code>{String(trainingJob.result.checkpoint)}</code></div>}{trainingJob.error && <div className="inline-error"><Icon name="alert" size={16} />{trainingJob.error}</div>}</> : <EmptyState icon="activity" title="No active training run" detail="Configure a small run and start training to see progress here." />}
                </div>
              </div>
              <div className="panel generation-panel"><div className="panel-heading"><div><span className="eyebrow">INFERENCE</span><h2>Try a model</h2></div><span className="muted-small">No model downloads happen here</span></div>
                <form className="generate-form" onSubmit={(event) => void generateText(event)}><label>Model<select value={generationProvider} onChange={(event) => { const provider = event.target.value as 'custom_gpt' | 'pretrained' | 'fine_tuned'; setGenerationProvider(provider); setGenerationAdapter('') }}><option value="custom_gpt">Custom NEXUS GPT</option><option value="pretrained">SmolLM2-135M-Instruct</option><option value="fine_tuned">Local fine-tuned adapter</option></select></label>{generationProvider === 'fine_tuned' && <label>Adapter<select value={generationAdapter} onChange={(event) => setGenerationAdapter(event.target.value)}><option value="">Configured default</option>{catalog?.fine_tuned_adapters.map((adapter) => <option value={adapter.path} key={adapter.path}>{adapter.path.split('/').pop()}</option>)}</select></label>}<label className="grow-field">Prompt<input value={generationPrompt} onChange={(event) => setGenerationPrompt(event.target.value)} maxLength={8192} /></label><button className="button button-primary" type="submit" disabled={generationBusy || !apiOnline}>{generationBusy ? 'Generating…' : 'Generate'} <Icon name="arrow" size={16} /></button></form>
                {generationError && <div className="inline-error"><Icon name="alert" size={16} />{generationError}</div>}
                {generationResult && <div className="generation-result"><div className="message-label">GENERATED BY {generationModel}</div><pre>{generationResult}</pre><p>Output from the selected model is not verified.</p></div>}
              </div>
            </section>
          )}

          {page === 'finetuning' && (
            <section>
              <div className="page-heading"><div><span className="eyebrow">HUGGING FACE / PEFT</span><h1>Fine-tuning lab</h1><p>Instruction-tune a small causal language model with LoRA or optional QLoRA.</p></div><span className="model-type-chip amber-chip">BASE MODEL DOWNLOAD OFF BY DEFAULT</span></div>
              <div className="training-layout">
                <div className="panel training-config"><div className="panel-heading"><div><span className="eyebrow">CONFIGURED PIPELINE</span><h2>SmolLM2 · 135M</h2></div><span className="license-label">Apache 2.0</span></div>
                  <div className="config-summary"><div><span>Base model</span><strong>HuggingFaceTB/SmolLM2-135M-Instruct</strong></div><div><span>Method</span><strong>{use4bit ? '4-bit QLoRA' : 'LoRA adapter'}</strong></div><div><span>Dataset</span><strong>Local instruction sample</strong></div><div><span>Target output</span><strong>Unique API adapter directory</strong></div></div>
                  <form className="form-stack fine-form" onSubmit={submitFineTuneConsent}>
                    <label className="checkbox-line"><input type="checkbox" checked={use4bit} onChange={(event) => setUse4bit(event.target.checked)} /> Use 4-bit QLoRA (requires compatible CUDA/bitsandbytes)</label>
                    <label className="checkbox-line consent-line"><input type="checkbox" checked={allowModelDownload} onChange={(event) => setAllowModelDownload(event.target.checked)} /> I explicitly allow downloading uncached model files</label>
                    {!allowModelDownload && <p className="form-hint">If the base model is not already cached, the job will fail with a clear message. No download is started without the checkbox above.</p>}
                    <button className="button button-primary full-button" disabled={busy || !apiOnline} type="submit">{busy ? 'Submitting…' : 'Start fine-tuning'} <Icon name="arrow" size={16} /></button>
                  </form>
                </div>
                <div className="panel training-progress"><div className="panel-heading"><div><span className="eyebrow">ADAPTER TRAINING</span><h2>Run status</h2></div>{fineTuningJob && <StatusBadge status={fineTuningJob.status} />}</div>
                  {fineTuningJob ? <><div className="progress-metrics"><div><span>Step</span><strong>{String(fineTuningJob.progress.step ?? '—')}</strong></div><div><span>Train loss</span><strong>{Number(fineTuningJob.progress.train_loss ?? 0).toFixed(3)}</strong></div><div><span>Trainable params</span><strong>{Number(fineTuningJob.progress.trainable_parameters ?? 0).toLocaleString()}</strong></div></div>{fineTuningJob.result && <div className="training-result"><div><span>Adapter validation loss</span><strong>{String(fineTuningJob.result.adapter_validation_loss ?? '—')}</strong></div><div><span>Adapter output</span><code>{String((fineTuningJob.result.config as Record<string, unknown> | undefined)?.output_dir ?? 'See task details')}</code></div></div>}{fineTuningJob.error && <div className="inline-error"><Icon name="alert" size={16} />{fineTuningJob.error}</div>}</> : <EmptyState icon="sliders" title="No fine-tuning run" detail="Start a run to see adapter training progress and evaluation results." />}
                </div>
              </div>
              <div className="note-panel panel"><Icon name="alert" /><div><strong>Hardware-aware loading</strong><p>Model loading checks available RAM and VRAM first. If the configured model cannot fit or is unavailable locally, the job reports an error instead of silently switching models.</p></div></div>
            </section>
          )}

          {page === 'models' && (
            <section>
              <div className="page-heading"><div><span className="eyebrow">MODEL CATALOG</span><h1>Model management</h1><p>See which model backends are available to local inference and agent analysis.</p></div><button className="button button-secondary" type="button" onClick={() => void refresh()}><Icon name="refresh" /> Refresh catalog</button></div>
              <div className="model-grid">{(catalog?.models ?? []).map((model) => <div className="panel model-card" key={model.provider}><div className="model-card-head"><div className={`model-icon model-${model.provider}`}><Icon name={model.provider === 'custom_gpt' ? 'cpu' : model.provider === 'fine_tuned' ? 'sliders' : 'layers'} size={19} /></div><StatusBadge status={model.available ? 'completed' : 'failed'} /></div><span className="eyebrow">{model.model_type}</span><h2>{titleCase(model.provider.replace('_', ' '))}</h2><p className="model-id">{model.model_id ?? model.reason ?? 'No configured model identity'}</p><ModelDetails details={model.details} /><div className="model-card-footer"><span>{model.available ? 'READY LOCALLY' : 'NOT AVAILABLE'}</span>{model.provider !== 'external' && <button className="text-button" type="button" onClick={() => { setGenerationProvider(model.provider as 'custom_gpt' | 'pretrained' | 'fine_tuned'); setPage('training') }}>Try model <Icon name="arrow" size={14} /></button>}</div></div>)}</div>
              <div className="panel"><div className="panel-heading"><div><span className="eyebrow">SAVED ADAPTERS</span><h2>Fine-tuned models</h2></div></div>{catalog?.fine_tuned_adapters.length ? <div className="adapter-list">{catalog.fine_tuned_adapters.map((adapter) => <div className="adapter-row" key={adapter.path}><div className="adapter-icon"><Icon name="layers" size={17} /></div><div><strong>{adapter.path.split('/').pop()}</strong><span>{adapter.model_id}</span></div><StatusBadge status="completed" /><button className="text-button" type="button" onClick={() => { setGenerationProvider('fine_tuned'); setGenerationAdapter(adapter.path); setPage('training') }}>Use in lab</button></div>)}</div> : <EmptyState icon="layers" title="No fine-tuned adapters found" detail="Fine-tune a locally available base model to add an adapter to this catalog." />}</div>
              <div className="info-strip"><Icon name="alert" size={17} /><span>The scratch GPT and LoRA models are separate backends. Selecting a model never relabels it as the other model type.</span></div>
            </section>
          )}

          {page === 'knowledge' && (
            <section>
              <div className="page-heading"><div><span className="eyebrow">LOCAL DATA / TEXT SEARCH</span><h1>Knowledge base</h1><p>Store and search approved text documents in the application database.</p></div><span className="model-type-chip">SQL TEXT SEARCH · NO VECTOR INDEX</span></div>
              <div className="knowledge-layout">
                <div className="panel knowledge-list"><div className="panel-heading"><div><span className="eyebrow">DOCUMENTS</span><h2>Stored knowledge</h2></div><span className="count-pill">{knowledge.length}</span></div>
                  <form className="search-form" onSubmit={(event) => { event.preventDefault(); void loadKnowledge() }}><Icon name="search" size={17} /><input value={knowledgeQuery} onChange={(event) => setKnowledgeQuery(event.target.value)} placeholder="Search title or content" /><button type="submit" disabled={knowledgeBusy}><Icon name="arrow" size={15} /></button></form>
                  {knowledgeError && <div className="inline-error"><Icon name="alert" size={16} />{knowledgeError}</div>}
                  {knowledgeBusy && !knowledge.length ? <div className="loading-inline"><span className="spinner" /> Loading documents…</div> : knowledge.length ? <div className="document-list">{knowledge.map((document) => <article className="document-card" key={document.id}><div className="document-icon"><Icon name="book" size={17} /></div><div className="document-body"><div className="document-title-row"><strong>{document.title}</strong><button className="icon-button delete-button" type="button" aria-label={`Delete ${document.title}`} onClick={() => void deleteDocument(document)}><Icon name="trash" size={15} /></button></div><p>{document.content}</p><span>Added {formatTime(document.created_at)}</span></div></article>)}</div> : <EmptyState icon="book" title="No matching documents" detail="Add a document below or adjust your search." />}
                </div>
                <div className="panel add-document"><div className="panel-heading"><div><span className="eyebrow">INGEST TEXT</span><h2>Add a document</h2></div></div><form className="form-stack" onSubmit={(event) => void addDocument(event)}><label>Title<input required maxLength={160} value={knowledgeTitle} onChange={(event) => setKnowledgeTitle(event.target.value)} placeholder="e.g. Model experiment notes" /></label><label>Content<textarea required maxLength={50000} rows={10} value={knowledgeContent} onChange={(event) => setKnowledgeContent(event.target.value)} placeholder="Paste approved notes or documentation…" /></label><p className="form-hint">Documents are saved in the local database. No files are read or uploaded automatically.</p><button className="button button-primary full-button" type="submit" disabled={knowledgeBusy || !apiOnline}>{knowledgeBusy ? 'Saving…' : 'Save document'} <Icon name="plus" size={16} /></button></form></div>
              </div>
            </section>
          )}

          {page === 'history' && (
            <section>
              <div className="page-heading"><div><span className="eyebrow">AUDIT TRAIL</span><h1>Task history</h1><p>Review saved API jobs, results, errors, and agent execution traces.</p></div><button className="button button-secondary" type="button" onClick={() => void refresh()}><Icon name="refresh" /> Refresh</button></div>
              <div className="panel history-panel"><div className="panel-heading"><div><span className="eyebrow">LATEST JOBS</span><h2>Execution records</h2></div><span className="count-pill">{jobs.length}</span></div><JobTable jobs={jobs} onSelect={(job) => setNotice(job.error ?? (job.result?.final_response ? String(job.result.final_response).slice(0, 180) : `Job ${job.id} · ${job.status}`))} /></div>
              <div className="panel history-detail"><div className="panel-heading"><div><span className="eyebrow">LATEST EXECUTION</span><h2>Agent event log</h2></div></div><ExecutionSteps events={(jobs.find((job) => job.job_type === 'agent_task')?.result?.execution_log as { agent: string; message: string }[] | undefined) ?? []} /></div>
            </section>
          )}

          {page === 'settings' && (
            <section>
              <div className="page-heading"><div><span className="eyebrow">ENVIRONMENT</span><h1>Settings</h1><p>Review local service connectivity, runtime details, and safe-operation defaults.</p></div></div>
              <div className="settings-grid">
                <div className="panel settings-card"><div className="panel-heading"><div><span className="eyebrow">API SERVICE</span><h2>Backend connection</h2></div><StatusBadge status={apiOnline ? 'completed' : 'failed'} /></div><div className="settings-value"><span>API base URL</span><code>{getApiBase()}</code></div><div className="settings-value"><span>Database</span><strong>{apiOnline ? 'Connected' : 'Unavailable'}</strong></div><div className="settings-value"><span>API reference</span><a href={`${getApiBase()}/docs`} target="_blank" rel="noreferrer">Open OpenAPI docs <Icon name="arrow" size={14} /></a></div></div>
                <div className="panel settings-card"><div className="panel-heading"><div><span className="eyebrow">HARDWARE</span><h2>Detected runtime</h2></div></div><div className="settings-value"><span>Python</span><strong>{system?.python_version ?? '—'}</strong></div><div className="settings-value"><span>PyTorch</span><strong>{system?.pytorch_version ?? '—'}</strong></div><div className="settings-value"><span>CUDA</span><strong>{system?.cuda_available ? 'Available' : 'CPU fallback'}</strong></div><div className="settings-value"><span>Total RAM</span><strong>{system ? `${(system.system_memory_total_mb / 1024).toFixed(1)} GB` : '—'}</strong></div></div>
                <div className="panel safety-card"><span className="safety-icon"><Icon name="check" /></span><div><h2>Local-first safeguards</h2><p>Model downloads require explicit consent. Agent file writes require approval. The API binds to loopback by default and the dashboard does not send tasks to external providers.</p><ul><li>Workspace-confined file tools</li><li>Human approval for report writes</li><li>No built-in paid API provider</li></ul></div></div>
              </div>
            </section>
          )}
        </div>
        <footer className="app-footer"><span>NEXUS AI <b>0.1.0</b> · Educational engineering platform</span><span>{system ? `Python ${system.python_version} · ${system.cuda_available ? 'CUDA enabled' : 'CPU mode'}` : 'Waiting for backend'}</span></footer>
      </main>
    </div>
  )
}

function MetricCard({
  label,
  value,
  detail,
  icon,
  accent,
}: {
  label: string
  value: string
  detail: string
  icon: string
  accent: string
}) {
  return <div className="panel metric-card"><div className="metric-top"><span>{label}</span><span className={`metric-icon ${accent}`}><Icon name={icon} size={17} /></span></div><strong className="metric-value">{value}</strong><span className="metric-detail">{detail}</span></div>
}

function JobTable({ jobs, onSelect }: { jobs: Job[]; onSelect: (job: Job) => void }) {
  if (!jobs.length) return <EmptyState icon="history" title="No jobs yet" detail="Submitted training and agent tasks will appear here." />
  return (
    <div className="table-scroll"><table className="data-table"><thead><tr><th>Job</th><th>Type</th><th>Status</th><th>Created</th><th>Details</th></tr></thead><tbody>
      {jobs.map((job) => <tr key={job.id} onClick={() => onSelect(job)} tabIndex={0} onKeyDown={(event) => { if (event.key === 'Enter') onSelect(job) }}><td><strong>{job.request.task ? String(job.request.task).slice(0, 48) : job.id.slice(0, 12)}</strong><small>{job.id.slice(0, 18)}</small></td><td><span className="type-label">{job.job_type.replace('_', ' ')}</span></td><td><StatusBadge status={job.status} /></td><td>{formatTime(job.created_at)}</td><td>{job.error ? <span className="error-text">{job.error.slice(0, 45)}</span> : job.progress.step ? `Step ${String(job.progress.step)}` : job.result?.checkpoint ? String(job.result.checkpoint) : 'Open record'}</td></tr>)}
    </tbody></table></div>
  )
}

function ExecutionSteps({ events }: { events: { agent: string; message: string }[] }) {
  if (!events.length) return <p className="muted empty-log">Execution events appear when an agent task completes.</p>
  return <div className="execution-steps">{events.map((event, index) => <div className="execution-step" key={`${event.agent}-${index}`}><div className="step-marker">{index + 1}</div><div><strong>{titleCase(event.agent)}</strong><span>{event.message}</span></div><Icon name="check" size={15} /></div>)}</div>
}

function AgentSequence({ agents }: { agents: Agent[] }) {
  if (!agents.length) return <p className="muted">Agent definitions load from the backend.</p>
  return <div className="agent-sequence">{agents.map((agent, index) => <div className="sequence-item" key={agent.name}><span className="sequence-index">{String(index + 1).padStart(2, '0')}</span><div><strong>{titleCase(agent.name)}</strong><small>{agent.responsibility}</small></div>{index < agents.length - 1 && <i />}</div>)}</div>
}

function titleCase(value: string) {
  return value.replaceAll('_', ' ').replace(/\b\w/g, (letter) => letter.toUpperCase())
}

export default App
