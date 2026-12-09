import { useCallback, useEffect, useMemo, useState } from 'react'
import { Link, useNavigate, useParams, useSearchParams } from 'react-router-dom'
import {
  Archive,
  ArrowLeft,
  BookOpen,
  Check,
  ChevronRight,
  CircleStop,
  Clock3,
  Cpu,
  Download,
  ExternalLink,
  FileText,
  FlaskConical,
  Lightbulb,
  Loader2,
  Pencil,
  Play,
  Plus,
  RefreshCw,
  RotateCcw,
  Save,
  ShieldCheck,
  Target,
  X,
} from 'lucide-react'
import { useTranslation } from 'react-i18next'

import {
  archiveResearchCampaign,
  createResearchCampaign,
  decideResearchCampaign,
  exportResearchCampaign,
  getResearchCampaign,
  getResultBlob,
  listResearchCampaigns,
  startResearchCampaign,
  updateResearchCampaign,
} from '../lib/api'
import { cn } from '../lib/utils'

const CAMPAIGN_TYPES = [
  ['evidence_review', 'Evidence Review', '证据综述'],
  ['hypothesis_discovery', 'Hypothesis Discovery', '假设发现'],
  ['candidate_triage', 'Candidate Triage', '候选分流'],
]

const REVIEW_POLICIES = [
  ['standard', 'Standard', '标准'],
  ['strict', 'Strict', '严格'],
  ['automatic', 'Automatic', '自动'],
]

const STAGE_LABELS = {
  draft: 'Scope',
  scoping: 'Scoping',
  scope_review: 'Scope review',
  evidence: 'Evidence',
  synthesis: 'Synthesis',
  hypotheses: 'Hypotheses',
  ranking: 'Review',
  planning: 'Planning',
  plan_review: 'Plan review',
  executing: 'Compute',
  candidate_triage: 'Triage',
  verifying: 'Verify',
  complete: 'Complete',
}

const STAGE_TEMPLATES = {
  evidence_review: ['draft', 'scoping', 'scope_review', 'evidence', 'synthesis', 'verifying', 'complete'],
  hypothesis_discovery: ['draft', 'scoping', 'scope_review', 'evidence', 'hypotheses', 'ranking', 'plan_review', 'executing', 'verifying', 'complete'],
  candidate_triage: ['draft', 'scoping', 'scope_review', 'evidence', 'planning', 'plan_review', 'executing', 'candidate_triage', 'verifying', 'complete'],
}

const campaignTypeLabel = (value, isZh) => {
  const match = CAMPAIGN_TYPES.find(([id]) => id === value) || CAMPAIGN_TYPES[1]
  return isZh ? match[2] : match[1]
}

const STATUS_STYLE = {
  draft: 'bg-gray-100 text-gray-700',
  pending: 'bg-blue-50 text-blue-700',
  running: 'bg-blue-50 text-blue-700',
  waiting_for_review: 'bg-amber-50 text-amber-800',
  complete: 'bg-emerald-50 text-emerald-700',
  failed: 'bg-red-50 text-red-700',
  cancelled: 'bg-gray-100 text-gray-600',
  archived: 'bg-gray-100 text-gray-500',
}

const initialForm = {
  campaignType: 'hypothesis_discovery',
  reviewPolicy: 'standard',
  hypothesisLimit: 3,
  title: '',
  objective: '',
  disease: '',
  targets: '',
  candidateSmiles: '',
}

const exampleForm = {
  campaignType: 'hypothesis_discovery',
  reviewPolicy: 'standard',
  hypothesisLimit: 3,
  title: 'EGFR resistance landscape',
  objective: 'Prioritize testable hypotheses for inhibitors that retain activity against EGFR resistance variants while keeping measured assays, database evidence, and model predictions separate.',
  disease: 'Non-small cell lung cancer',
  targets: 'EGFR',
  candidateSmiles: 'COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1',
}

const errorText = (error) => error?.response?.data?.detail || error?.message || 'Request failed'

function StatusBadge({ status }) {
  return (
    <span className={cn('inline-flex rounded-md px-2 py-1 text-xs font-medium', STATUS_STYLE[status] || STATUS_STYLE.draft)}>
      {String(status || 'draft').replaceAll('_', ' ')}
    </span>
  )
}

function CampaignForm({ initial = initialForm, submitting, onSubmit, onCancel, isZh }) {
  const [form, setForm] = useState(initial)

  useEffect(() => setForm(initial), [initial])

  const submit = (event) => {
    event.preventDefault()
    onSubmit({
      title: form.title.trim(),
      objective: form.objective.trim(),
      disease: form.disease.trim() || null,
      targets: form.targets.split(',').map((item) => item.trim()).filter(Boolean),
      constraints: {
        candidate_smiles: form.candidateSmiles.split('\n').map((item) => item.trim()).filter(Boolean),
      },
      campaign_type: form.campaignType,
      review_policy: form.reviewPolicy,
      hypothesis_limit: Number(form.hypothesisLimit),
    })
  }

  return (
    <form onSubmit={submit} className="border-y border-gray-200 bg-white">
      <div className="mx-auto max-w-5xl space-y-5 px-4 py-6 sm:px-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 className="text-sm font-semibold uppercase text-gray-500">{isZh ? '研究范围' : 'Campaign scope'}</h2>
          <button type="button" onClick={() => setForm({ ...exampleForm })} className="btn-secondary inline-flex items-center gap-2">
            <BookOpen className="h-4 w-4" /> {isZh ? '载入 EGFR 示例' : 'Load EGFR example'}
          </button>
        </div>
        <fieldset>
          <legend className="mb-2 block text-sm font-medium text-gray-700">{isZh ? '任务类型' : 'Campaign type'}</legend>
          <div className="inline-flex max-w-full overflow-x-auto rounded-md border border-gray-300 bg-gray-50 p-1">
            {CAMPAIGN_TYPES.map(([id, label, zhLabel]) => (
              <button
                key={id}
                type="button"
                onClick={() => setForm({ ...form, campaignType: id })}
                className={cn('whitespace-nowrap rounded px-3 py-2 text-sm font-medium', form.campaignType === id ? 'bg-white text-primary-700 shadow-sm' : 'text-gray-600 hover:text-gray-900')}
              >
                {isZh ? zhLabel : label}
              </button>
            ))}
          </div>
        </fieldset>
        <div className="grid gap-5 md:grid-cols-2">
          <label className="block">
            <span className="mb-2 block text-sm font-medium text-gray-700">{isZh ? '审查策略' : 'Review policy'}</span>
            <select className="input-field" value={form.reviewPolicy} onChange={(event) => setForm({ ...form, reviewPolicy: event.target.value })}>
              {REVIEW_POLICIES.map(([id, label, zhLabel]) => <option key={id} value={id}>{isZh ? zhLabel : label}</option>)}
            </select>
          </label>
          {form.campaignType === 'hypothesis_discovery' && (
            <label className="block">
              <span className="mb-2 block text-sm font-medium text-gray-700">{isZh ? '候选假设数量' : 'Hypothesis count'}</span>
              <input className="input-field" type="number" min="1" max="5" step="1" value={form.hypothesisLimit} onChange={(event) => setForm({ ...form, hypothesisLimit: event.target.value })} />
            </label>
          )}
        </div>
        <div className="grid gap-5 md:grid-cols-2">
          <label className="block">
            <span className="mb-2 block text-sm font-medium text-gray-700">{isZh ? '任务名称' : 'Campaign title'}</span>
            <input className="input-field" value={form.title} onChange={(event) => setForm({ ...form, title: event.target.value })} required minLength={3} maxLength={120} />
          </label>
          <label className="block">
            <span className="mb-2 block text-sm font-medium text-gray-700">{isZh ? '疾病或研究场景' : 'Disease or research context'}</span>
            <input className="input-field" value={form.disease} onChange={(event) => setForm({ ...form, disease: event.target.value })} maxLength={200} />
          </label>
        </div>
        <label className="block">
          <span className="mb-2 block text-sm font-medium text-gray-700">{isZh ? '研究目标' : 'Research objective'}</span>
          <textarea className="input-field min-h-28 resize-y" value={form.objective} onChange={(event) => setForm({ ...form, objective: event.target.value })} required minLength={10} maxLength={4000} />
        </label>
        <div className="grid gap-5 md:grid-cols-2">
          <label className="block">
            <span className="mb-2 block text-sm font-medium text-gray-700">{isZh ? '靶点（逗号分隔）' : 'Targets (comma separated)'}</span>
            <input className="input-field" value={form.targets} onChange={(event) => setForm({ ...form, targets: event.target.value })} placeholder="EGFR, ERBB2" />
          </label>
          {form.campaignType !== 'evidence_review' && <label className="block">
            <span className="mb-2 block text-sm font-medium text-gray-700">{isZh ? '候选 SMILES（每行一个）' : 'Candidate SMILES (one per line)'}</span>
            <textarea className="input-field min-h-24 resize-y font-mono text-xs" value={form.candidateSmiles} onChange={(event) => setForm({ ...form, candidateSmiles: event.target.value })} />
          </label>}
        </div>
        <div className="flex justify-end gap-2">
          {onCancel && (
            <button type="button" onClick={onCancel} className="btn-secondary inline-flex items-center gap-2">
              <X className="h-4 w-4" /> {isZh ? '取消' : 'Cancel'}
            </button>
          )}
          <button type="submit" disabled={submitting} className="btn-primary inline-flex items-center gap-2">
            {submitting ? <Loader2 className="h-4 w-4 animate-spin" /> : <Save className="h-4 w-4" />}
            {isZh ? '保存任务' : 'Save campaign'}
          </button>
        </div>
      </div>
    </form>
  )
}

function CampaignList({ isZh }) {
  const navigate = useNavigate()
  const [searchParams, setSearchParams] = useSearchParams()
  const [campaigns, setCampaigns] = useState([])
  const [loading, setLoading] = useState(true)
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState('')
  const showCreate = searchParams.get('new') === '1' || campaigns.length === 0
  const initial = useMemo(() => ({
    ...initialForm,
    title: searchParams.get('title') || '',
    objective: searchParams.get('objective') || '',
  }), [searchParams])

  const load = useCallback(async () => {
    setLoading(true)
    try {
      const response = await listResearchCampaigns()
      setCampaigns(response.data?.campaigns || [])
      setError('')
    } catch (requestError) {
      setError(errorText(requestError))
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => { load() }, [load])

  const create = async (payload) => {
    setSubmitting(true)
    try {
      const conversationId = searchParams.get('conversation') || null
      const response = await createResearchCampaign({ ...payload, conversation_id: conversationId, attachment_ids: [] })
      navigate(`/research/${response.data.id}`)
    } catch (requestError) {
      setError(errorText(requestError))
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div className="min-h-screen bg-gray-50">
      <header className="border-b border-gray-200 bg-white">
        <div className="mx-auto flex max-w-7xl items-center justify-between gap-4 px-4 py-7 sm:px-6 lg:px-8">
          <div className="min-w-0">
            <div className="flex items-center gap-3">
              <FlaskConical className="h-7 w-7 text-primary-600" />
              <h1 className="text-2xl font-semibold text-gray-900">{isZh ? '研究任务' : 'Research Campaigns'}</h1>
            </div>
          </div>
          <button type="button" onClick={() => setSearchParams({ new: '1' })} className="btn-primary inline-flex items-center gap-2">
            <Plus className="h-4 w-4" /> {isZh ? '新建' : 'New'}
          </button>
        </div>
      </header>

      {error && <div className="mx-auto mt-5 max-w-7xl px-4 text-sm text-red-700 sm:px-6 lg:px-8">{error}</div>}
      {showCreate && <CampaignForm initial={initial} submitting={submitting} onSubmit={create} onCancel={campaigns.length ? () => setSearchParams({}) : null} isZh={isZh} />}

      <main className="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8">
        <div className="mb-4 flex items-center justify-between">
          <h2 className="text-sm font-semibold uppercase text-gray-500">{isZh ? '当前任务' : 'Current campaigns'}</h2>
          <button type="button" onClick={load} className="btn-icon" title={isZh ? '刷新' : 'Refresh'}><RefreshCw className="h-4 w-4" /></button>
        </div>
        {loading ? (
          <div className="flex h-40 items-center justify-center"><Loader2 className="h-6 w-6 animate-spin text-primary-600" /></div>
        ) : campaigns.length === 0 ? null : (
          <div className="divide-y divide-gray-200 border-y border-gray-200 bg-white">
            {campaigns.map((campaign) => (
              <Link key={campaign.id} to={`/research/${campaign.id}`} className="flex items-center gap-4 px-4 py-4 transition-colors hover:bg-gray-50 sm:px-5">
                <span className="flex h-10 w-10 shrink-0 items-center justify-center rounded-md bg-primary-50 text-primary-700"><Target className="h-5 w-5" /></span>
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <h3 className="truncate font-medium text-gray-900">{campaign.title}</h3>
                    <StatusBadge status={campaign.status} />
                  </div>
                  <p className="mt-1 truncate text-sm text-gray-600">{campaign.objective}</p>
                  <p className="mt-1 text-xs text-gray-400">{campaignTypeLabel(campaign.campaign_type, isZh)} · {new Date(campaign.updated_at).toLocaleString()}</p>
                </div>
                <ChevronRight className="h-5 w-5 shrink-0 text-gray-400" />
              </Link>
            ))}
          </div>
        )}
      </main>
    </div>
  )
}

function StageRail({ campaign }) {
  const configured = STAGE_TEMPLATES[campaign.campaign_type] || STAGE_TEMPLATES.hypothesis_discovery
  const stageIds = campaign.review_policy === 'strict' ? configured : configured.filter((id) => id !== 'scope_review')
  const stages = stageIds.map((id) => [id, STAGE_LABELS[id]])
  const currentIndex = Math.max(0, stages.findIndex(([id]) => id === campaign.current_stage))
  return (
    <div className="overflow-x-auto border-y border-gray-200 bg-white">
      <div className="mx-auto flex min-w-max max-w-7xl px-4 sm:px-6 lg:px-8">
        {stages.map(([id, label], index) => (
          <div key={id} className="flex w-32 items-center py-4">
            <span className={cn(
              'flex h-7 w-7 shrink-0 items-center justify-center rounded-full border text-xs font-semibold',
              index < currentIndex && 'border-emerald-600 bg-emerald-600 text-white',
              index === currentIndex && 'border-primary-600 bg-primary-600 text-white',
              index > currentIndex && 'border-gray-300 bg-white text-gray-500',
            )}>
              {index < currentIndex ? <Check className="h-3.5 w-3.5" /> : index + 1}
            </span>
            <span className={cn('ml-2 text-xs', index === currentIndex ? 'font-semibold text-gray-900' : 'text-gray-500')}>{label}</span>
          </div>
        ))}
      </div>
    </div>
  )
}

function ReviewGate({ stage, busy, onDecision, isZh }) {
  const [comment, setComment] = useState('')
  return (
    <section className="border-y border-amber-200 bg-amber-50">
      <div className="mx-auto max-w-7xl px-4 py-5 sm:px-6 lg:px-8">
        <div className="flex items-start gap-3">
          <ShieldCheck className="mt-0.5 h-5 w-5 shrink-0 text-amber-700" />
          <div className="min-w-0 flex-1">
            <h2 className="font-semibold text-amber-950">{stage === 'scope_review' ? (isZh ? '确认研究范围' : 'Review scope') : (isZh ? '确认计算计划' : 'Review compute plan')}</h2>
            <textarea value={comment} onChange={(event) => setComment(event.target.value)} className="mt-3 min-h-20 w-full rounded-md border border-amber-200 bg-white px-3 py-2 text-sm" placeholder={isZh ? '修订意见或批准备注' : 'Revision feedback or approval note'} />
            <div className="mt-3 flex flex-wrap gap-2">
              <button disabled={busy} onClick={() => onDecision('approve', comment)} className="btn-primary inline-flex items-center gap-2"><Check className="h-4 w-4" /> {isZh ? '批准' : 'Approve'}</button>
              <button disabled={busy} onClick={() => onDecision('revise', comment)} className="btn-secondary inline-flex items-center gap-2"><RotateCcw className="h-4 w-4" /> {isZh ? '修订' : 'Revise'}</button>
              <button disabled={busy} onClick={() => onDecision('stop', comment)} className="inline-flex items-center gap-2 rounded-md px-4 py-2 text-sm font-medium text-red-700 hover:bg-red-100"><CircleStop className="h-4 w-4" /> {isZh ? '停止' : 'Stop'}</button>
            </div>
          </div>
        </div>
      </div>
    </section>
  )
}

function CampaignDetail({ campaignId, isZh }) {
  const navigate = useNavigate()
  const [campaign, setCampaign] = useState(null)
  const [loading, setLoading] = useState(true)
  const [busy, setBusy] = useState(false)
  const [editing, setEditing] = useState(false)
  const [error, setError] = useState('')

  const load = useCallback(async (quiet = false) => {
    if (!quiet) setLoading(true)
    try {
      const response = await getResearchCampaign(campaignId)
      setCampaign(response.data)
      setError('')
    } catch (requestError) {
      setError(errorText(requestError))
    } finally {
      if (!quiet) setLoading(false)
    }
  }, [campaignId])

  useEffect(() => { load() }, [load])
  useEffect(() => {
    if (!campaign || !['running', 'pending'].includes(campaign.status)) return undefined
    const timer = window.setInterval(() => load(true), 3000)
    return () => window.clearInterval(timer)
  }, [campaign?.status, load])

  const action = async (fn) => {
    setBusy(true)
    try {
      await fn()
      await load(true)
      setError('')
    } catch (requestError) {
      setError(errorText(requestError))
    } finally {
      setBusy(false)
    }
  }

  const saveDraft = (payload) => action(async () => {
    await updateResearchCampaign(campaignId, payload)
    setEditing(false)
  })

  const exportDossier = () => action(async () => {
    const response = await exportResearchCampaign(campaignId)
    const artifact = response.data.artifact
    const blobResponse = await getResultBlob(artifact.download_url)
    const url = URL.createObjectURL(blobResponse.data)
    const anchor = document.createElement('a')
    anchor.href = url
    anchor.download = artifact.filename
    anchor.click()
    URL.revokeObjectURL(url)
  })

  if (loading) return <div className="flex min-h-[60vh] items-center justify-center"><Loader2 className="h-7 w-7 animate-spin text-primary-600" /></div>
  if (!campaign) return <div className="mx-auto max-w-4xl px-4 py-16 text-red-700">{error || 'Campaign not found'}</div>

  const evidence = campaign.stages?.find((item) => item.run_id === campaign.active_run?.id && item.stage === 'evidence')?.output || {}
  const synthesis = campaign.stages?.find((item) => item.run_id === campaign.active_run?.id && item.stage === 'synthesis')?.output || {}
  const plan = campaign.stages?.find((item) => item.run_id === campaign.active_run?.id && item.stage === 'plan_review')?.output || {}
  const execution = campaign.stages?.find((item) => item.run_id === campaign.active_run?.id && item.stage === 'executing')?.output || {}
  const triage = campaign.stages?.find((item) => item.run_id === campaign.active_run?.id && item.stage === 'candidate_triage')?.output || {}
  const verification = campaign.stages?.find((item) => item.run_id === campaign.active_run?.id && item.stage === 'verifying')?.output || {}
  const activeJobId = campaign.active_run?.job_id
  const formInitial = {
    campaignType: campaign.campaign_type || 'hypothesis_discovery',
    reviewPolicy: campaign.review_policy || 'standard',
    hypothesisLimit: campaign.hypothesis_limit || 3,
    title: campaign.title,
    objective: campaign.objective,
    disease: campaign.disease || '',
    targets: (campaign.targets || []).join(', '),
    candidateSmiles: (campaign.constraints?.candidate_smiles || []).join('\n'),
  }
  const canStartRun = ['draft', 'complete', 'failed', 'cancelled'].includes(campaign.status)

  return (
    <div className="min-h-screen bg-gray-50">
      <header className="border-b border-gray-200 bg-white">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-6 sm:px-6 lg:px-8">
          <div className="flex min-w-0 items-center gap-3">
            <Link to="/research" className="btn-icon"><ArrowLeft className="h-5 w-5" /></Link>
            <div className="min-w-0">
              <div className="flex flex-wrap items-center gap-2">
                <h1 className="truncate text-xl font-semibold text-gray-900">{campaign.title}</h1>
                <StatusBadge status={campaign.status} />
              </div>
              <p className="mt-1 text-xs text-gray-500">
                {campaignTypeLabel(campaign.campaign_type, isZh)} · {campaign.review_policy || 'standard'} · {campaign.active_run ? `Run v${campaign.active_run.version} · ${campaign.active_run.model_name}` : (isZh ? '尚未运行' : 'Not started')}
              </p>
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {campaign.status === 'draft' && <button onClick={() => setEditing((value) => !value)} className="btn-secondary inline-flex items-center gap-2"><Pencil className="h-4 w-4" /> {isZh ? '编辑' : 'Edit'}</button>}
            {canStartRun && <button disabled={busy} onClick={() => action(() => startResearchCampaign(campaignId))} className="btn-primary inline-flex items-center gap-2">{busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />} {campaign.status === 'draft' ? (isZh ? '开始' : 'Start') : (isZh ? '新运行' : 'New run')}</button>}
            {activeJobId && <Link to="/jobs" className="btn-secondary inline-flex items-center gap-2"><Cpu className="h-4 w-4" /> {activeJobId}</Link>}
            {campaign.active_run && <button disabled={busy} onClick={exportDossier} className="btn-secondary inline-flex items-center gap-2"><Download className="h-4 w-4" /> {isZh ? '导出' : 'Export'}</button>}
            {['draft', 'complete', 'failed', 'cancelled'].includes(campaign.status) && <button disabled={busy} onClick={() => action(async () => { await archiveResearchCampaign(campaignId); navigate('/research') })} className="btn-icon" title={isZh ? '归档' : 'Archive'}><Archive className="h-4 w-4" /></button>}
          </div>
        </div>
      </header>

      <StageRail campaign={campaign} />
      {error && <div className="mx-auto mt-5 max-w-7xl px-4 text-sm text-red-700 sm:px-6 lg:px-8">{error}</div>}
      {editing && <CampaignForm initial={formInitial} submitting={busy} onSubmit={saveDraft} onCancel={() => setEditing(false)} isZh={isZh} />}
      {campaign.status === 'waiting_for_review' && <ReviewGate stage={campaign.current_stage} busy={busy} onDecision={(decision, comment) => action(() => decideResearchCampaign(campaignId, decision, comment))} isZh={isZh} />}

      <main className="mx-auto max-w-7xl space-y-10 px-4 py-8 sm:px-6 lg:px-8">
        <section>
          <div className="mb-4 flex items-center gap-2"><Target className="h-5 w-5 text-primary-600" /><h2 className="font-semibold text-gray-900">{isZh ? '研究范围' : 'Scope'}</h2></div>
          <div className="grid gap-x-8 gap-y-5 border-y border-gray-200 bg-white px-5 py-5 md:grid-cols-[minmax(0,2fr)_minmax(220px,1fr)]">
            <div><p className="text-xs font-semibold uppercase text-gray-400">Objective</p><p className="mt-2 whitespace-pre-wrap text-sm leading-6 text-gray-800">{campaign.objective}</p></div>
            <dl className="space-y-3 text-sm"><div><dt className="text-gray-500">Disease</dt><dd className="mt-1 font-medium text-gray-900">{campaign.disease || '-'}</dd></div><div><dt className="text-gray-500">Targets</dt><dd className="mt-1 font-medium text-gray-900">{campaign.targets?.join(', ') || '-'}</dd></div></dl>
          </div>
        </section>

        <section>
          <div className="mb-4 flex items-center justify-between"><div className="flex items-center gap-2"><BookOpen className="h-5 w-5 text-primary-600" /><h2 className="font-semibold text-gray-900">{isZh ? '证据' : 'Evidence'}</h2></div><span className="text-sm text-gray-500">{evidence.records?.length || 0}</span></div>
          <div className="divide-y divide-gray-200 border-y border-gray-200 bg-white">
            {(evidence.records || []).slice(0, 30).map((record) => (
              <div key={record.citation_id} className="grid gap-2 px-4 py-3 text-sm md:grid-cols-[180px_minmax(0,1fr)_auto]">
                <span className="font-mono text-xs text-primary-700">{record.citation_id}</span>
                <div className="min-w-0"><p className="font-medium text-gray-900">{record.title}</p><p className="mt-1 text-xs text-gray-500">{record.source} · {record.evidence_type}</p></div>
                {record.url && <a href={record.url} target="_blank" rel="noreferrer" className="btn-icon"><ExternalLink className="h-4 w-4" /></a>}
              </div>
            ))}
            {!evidence.records?.length && <p className="px-4 py-8 text-center text-sm text-gray-500">{isZh ? '尚无证据记录' : 'No evidence records yet'}</p>}
          </div>
          {evidence.warnings?.length > 0 && <ul className="mt-3 space-y-1 text-xs text-amber-700">{evidence.warnings.map((warning) => <li key={warning}>{warning}</li>)}</ul>}
        </section>

        {campaign.campaign_type === 'evidence_review' && (
        <section>
          <div className="mb-4 flex items-center gap-2"><FileText className="h-5 w-5 text-primary-600" /><h2 className="font-semibold text-gray-900">{isZh ? '证据综合' : 'Evidence synthesis'}</h2></div>
          <div className="grid gap-6 border-y border-gray-200 bg-white px-5 py-5 md:grid-cols-3">
            <div><p className="text-xs font-semibold uppercase text-gray-400">Records</p><p className="mt-2 text-2xl font-semibold text-gray-900">{synthesis.record_count || 0}</p></div>
            <div className="md:col-span-2"><p className="text-xs font-semibold uppercase text-gray-400">Conclusion</p><p className="mt-2 text-sm leading-6 text-gray-700">{synthesis.conclusion || (isZh ? '将在证据收集后生成。' : 'Generated after evidence collection.')}</p></div>
            <div className="md:col-span-3"><pre className="max-h-64 overflow-auto whitespace-pre-wrap break-words text-xs leading-5 text-gray-600">{JSON.stringify({ sources: synthesis.source_counts || {}, evidence_types: synthesis.evidence_type_counts || {} }, null, 2)}</pre></div>
          </div>
        </section>
        )}

        {campaign.campaign_type === 'hypothesis_discovery' && (
        <section>
          <div className="mb-4 flex items-center gap-2"><Lightbulb className="h-5 w-5 text-primary-600" /><h2 className="font-semibold text-gray-900">{isZh ? '候选假设' : 'Ranked hypotheses'}</h2></div>
          <div className="grid gap-4 lg:grid-cols-3">
            {(campaign.hypotheses || []).map((hypothesis) => {
              const score = Object.values(hypothesis.scores || {}).reduce((sum, value) => sum + Number(value || 0), 0)
              return (
                <article key={hypothesis.id} className="rounded-md border border-gray-200 bg-white p-5">
                  <div className="flex items-center justify-between"><span className="font-mono text-sm font-semibold text-primary-700">#{hypothesis.rank}</span><span className="text-xs font-medium text-gray-500">{score}/24</span></div>
                  <h3 className="mt-3 text-sm font-semibold leading-6 text-gray-900">{hypothesis.statement}</h3>
                  <p className="mt-3 text-sm leading-6 text-gray-600">{hypothesis.rationale}</p>
                  <p className="mt-4 text-xs text-gray-500">{hypothesis.uncertainty}</p>
                </article>
              )
            })}
            {!campaign.hypotheses?.length && <p className="text-sm text-gray-500">{isZh ? '尚无候选假设' : 'No hypotheses yet'}</p>}
          </div>
        </section>
        )}

        {campaign.campaign_type !== 'evidence_review' && (
        <section>
          <div className="mb-4 flex items-center gap-2"><Cpu className="h-5 w-5 text-primary-600" /><h2 className="font-semibold text-gray-900">{isZh ? '计算计划与结果' : 'Compute plan and results'}</h2></div>
          <div className="grid gap-6 lg:grid-cols-2">
            <div className="border-y border-gray-200 bg-white px-5 py-4"><h3 className="text-sm font-semibold text-gray-900">Plan</h3><div className="mt-3 space-y-3">{(plan.actions || []).map((item, index) => <div key={`${item.tool}-${index}`} className="border-l-2 border-primary-200 pl-3"><p className="font-mono text-xs text-primary-700">{item.tool}</p><p className="mt-1 text-sm text-gray-700">{item.purpose}</p></div>)}{!plan.actions?.length && <p className="text-sm text-gray-500">{isZh ? '没有自动计算动作，保留实验建议供人工评审。' : 'No automatic computation actions; experimental follow-up remains for review.'}</p>}</div></div>
            <div className="border-y border-gray-200 bg-white px-5 py-4"><h3 className="text-sm font-semibold text-gray-900">Results</h3><pre className="mt-3 max-h-72 overflow-auto whitespace-pre-wrap break-words text-xs leading-5 text-gray-600">{JSON.stringify(execution, null, 2)}</pre></div>
          </div>
        </section>
        )}

        {campaign.campaign_type === 'candidate_triage' && (
        <section>
          <div className="mb-4 flex items-center justify-between"><div className="flex items-center gap-2"><Target className="h-5 w-5 text-primary-600" /><h2 className="font-semibold text-gray-900">{isZh ? '候选分流结果' : 'Candidate triage'}</h2></div><span className="text-sm text-gray-500">{triage.candidate_count || 0}</span></div>
          <div className="border-y border-gray-200 bg-white px-5 py-5">
            <p className="text-sm leading-6 text-gray-700">{triage.ranking_note || (isZh ? '将在计算结束后生成。' : 'Generated after computation.')}</p>
            <pre className="mt-4 max-h-80 overflow-auto whitespace-pre-wrap break-words text-xs leading-5 text-gray-600">{JSON.stringify({ predictions: triage.prediction_rows || [], invalid_smiles: triage.invalid_smiles || [], limitations: triage.limitations || [] }, null, 2)}</pre>
          </div>
        </section>
        )}

        <section>
          <div className="mb-4 flex items-center gap-2"><FileText className="h-5 w-5 text-primary-600" /><h2 className="font-semibold text-gray-900">{isZh ? '研究报告' : 'Campaign report'}</h2></div>
          <div className="border-y border-gray-200 bg-white px-5 py-5"><pre className="max-h-[36rem] overflow-auto whitespace-pre-wrap break-words font-sans text-sm leading-6 text-gray-700">{verification.report || (isZh ? '报告将在验证阶段生成。' : 'The report is generated during verification.')}</pre></div>
        </section>

        <section>
          <div className="mb-4 flex items-center gap-2"><Clock3 className="h-5 w-5 text-gray-500" /><h2 className="font-semibold text-gray-900">Runs</h2></div>
          <div className="divide-y divide-gray-200 border-y border-gray-200 bg-white">{(campaign.runs || []).map((run) => <div key={run.id} className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 text-sm"><span className="font-medium text-gray-900">v{run.version} · {run.model_name}</span><div className="flex items-center gap-3"><span className="text-gray-500">{run.current_stage}</span><StatusBadge status={run.status} /></div></div>)}</div>
        </section>
      </main>
    </div>
  )
}

export default function ResearchCampaigns() {
  const { campaignId } = useParams()
  const { i18n } = useTranslation()
  const isZh = i18n.language?.startsWith('zh')
  return campaignId ? <CampaignDetail campaignId={campaignId} isZh={isZh} /> : <CampaignList isZh={isZh} />
}
