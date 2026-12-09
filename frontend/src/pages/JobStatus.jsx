import { useState, useEffect, useCallback } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { useTranslation } from 'react-i18next'
import { 
  RefreshCw, 
  Clock, 
  CheckCircle, 
  XCircle, 
  Loader2,
  Trash2,
  Filter,
  ChevronDown,
  ChevronRight,
  AlertCircle,
  PlayCircle,
  PauseCircle,
  Download,
  Search,
  Shield,
  MessageCircle
} from 'lucide-react'
import { Link } from 'react-router-dom'
import { cn } from '../lib/utils'
import api from '../lib/api'
import { useAuth } from '../context/AuthContext'
import { getChatStorageKeys } from '../lib/storageKeys'

const STATUS_ICONS = {
  pending: Clock,
  running: Loader2,
  completed: CheckCircle,
  failed: XCircle,
  cancelled: PauseCircle
}

const STATUS_COLORS = {
  pending: 'text-yellow-500 bg-yellow-50',
  running: 'text-blue-500 bg-blue-50',
  completed: 'text-green-500 bg-green-50',
  failed: 'text-red-500 bg-red-50',
  cancelled: 'text-gray-500 bg-gray-50'
}

const TYPE_LABELS = {
  molecule_validation: 'Molecule Validation',
  similarity_search: 'Similarity Search',
  property_prediction: 'Property Prediction',
  molecule_generation: 'Molecule Generation',
  chemical_exploration: 'Chemical Exploration',
  chemical_migration: 'Chemical Migration',
  chemical_fusion: 'Chemical Fusion',
  virtual_screening: 'Virtual Screening',
  affinity_prediction: 'Affinity Prediction',
  model_training: 'Model Training',
  molecular_docking: 'Molecular Docking',
  pharm_profiler: 'PharmProfiler',
  agent_chat: 'Agent Chat',
  other: 'Other'
}

export default function JobStatus() {
  const { t } = useTranslation()
  const { user } = useAuth()
  const [jobs, setJobs] = useState([])
  const [stats, setStats] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)
  const [expandedJob, setExpandedJob] = useState(null)
  const [filterType, setFilterType] = useState('')
  const [filterStatus, setFilterStatus] = useState('')
  const [searchQuery, setSearchQuery] = useState('')
  const [autoRefresh, setAutoRefresh] = useState(true)
  const adminMode = user?.role === 'admin'

  const fetchJobs = useCallback(async () => {
    try {
      const params = { limit: 100 }
      if (filterType) params.type = filterType
      if (filterStatus) params.status = filterStatus
      const response = await api.get('/jobs', { params })
      setJobs(response.data.jobs || [])
      setError(null)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }, [filterType, filterStatus])

  const fetchStats = useCallback(async () => {
    try {
      const response = await api.get('/jobs/stats')
      setStats(response.data)
    } catch (err) {
      console.error('Failed to fetch stats:', err)
    }
  }, [])

  useEffect(() => {
    fetchJobs()
    fetchStats()
  }, [fetchJobs, fetchStats])

  useEffect(() => {
    if (!autoRefresh) return
    const interval = setInterval(() => {
      fetchJobs()
      fetchStats()
    }, 5000)
    return () => clearInterval(interval)
  }, [autoRefresh, fetchJobs, fetchStats])

  const handleCancel = async (jobId) => {
    try {
      await api.post(`/jobs/${jobId}/cancel`)
      fetchJobs()
      fetchStats()
    } catch (err) {
      setError(err.response?.data?.detail || err.message || 'Failed to cancel job')
    }
  }

  const handleRetry = async (jobId) => {
    try {
      await api.post(`/jobs/${jobId}/retry`)
      fetchJobs()
      fetchStats()
    } catch (err) {
      setError(err.response?.data?.detail || err.message || 'Failed to retry job')
    }
  }

  const handleDelete = async (jobId) => {
    if (!adminMode) {
      alert(t('jobs.adminRequired') || 'Admin access required to delete jobs')
      return
    }
    if (!confirm(t('jobs.confirmDelete'))) return
    try {
      await api.delete(`/jobs/${jobId}`)
      setJobs(jobs.filter(j => j.id !== jobId))
      fetchStats()
    } catch (err) {
      console.error('Failed to delete job:', err)
    }
  }

  const handleClearCompleted = async () => {
    if (!adminMode) {
      alert(t('jobs.adminRequired') || 'Admin access required to clear jobs')
      return
    }
    if (!confirm(t('jobs.confirmClearCompleted'))) return
    try {
      await api.delete('/jobs/clear/completed')
      fetchJobs()
      fetchStats()
    } catch (err) {
      console.error('Failed to clear completed jobs:', err)
    }
  }

  const formatDate = (dateStr) => {
    const date = new Date(dateStr)
    return date.toLocaleString()
  }

  const filteredJobs = jobs.filter(job => {
    if (searchQuery) {
      const query = searchQuery.toLowerCase()
      return (
        job.id.toLowerCase().includes(query) ||
        job.type.toLowerCase().includes(query) ||
        JSON.stringify(job.details).toLowerCase().includes(query)
      )
    }
    return true
  })

  return (
    <div className="bg-mesh min-h-screen">
      {/* Header */}
      <section className="py-12 bg-gradient-to-b from-primary-50/50 to-transparent">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 lg:px-8">
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            className="text-center"
          >
            <h1 className="text-3xl md:text-4xl font-heading font-bold text-gray-900 mb-4">
              {t('jobs.title')}
            </h1>
            <p className="text-lg text-gray-600 max-w-2xl mx-auto">
              {t('jobs.subtitle')}
            </p>
          </motion.div>
        </div>
      </section>

      <div className="max-w-6xl mx-auto px-4 sm:px-6 lg:px-8 py-8">
        {/* Stats Cards */}
        {stats && (
          <div className="grid grid-cols-2 md:grid-cols-5 gap-4 mb-8">
            <div className="card p-4 text-center">
              <div className="text-2xl font-bold text-gray-900">{stats.total}</div>
              <div className="text-sm text-gray-500">{t('jobs.stats.total')}</div>
            </div>
            <div className="card p-4 text-center">
              <div className="text-2xl font-bold text-yellow-500">{stats.by_status?.pending || 0}</div>
              <div className="text-sm text-gray-500">{t('jobs.stats.pending')}</div>
            </div>
            <div className="card p-4 text-center">
              <div className="text-2xl font-bold text-blue-500">{stats.by_status?.running || 0}</div>
              <div className="text-sm text-gray-500">{t('jobs.stats.running')}</div>
            </div>
            <div className="card p-4 text-center">
              <div className="text-2xl font-bold text-green-500">{stats.by_status?.completed || 0}</div>
              <div className="text-sm text-gray-500">{t('jobs.stats.completed')}</div>
            </div>
            <div className="card p-4 text-center">
              <div className="text-2xl font-bold text-red-500">{stats.by_status?.failed || 0}</div>
              <div className="text-sm text-gray-500">{t('jobs.stats.failed')}</div>
            </div>
          </div>
        )}

        {/* Controls */}
        <div className="card p-4 mb-6">
          <div className="flex flex-wrap items-center gap-4">
            {/* Search */}
            <div className="relative flex-1 min-w-[200px]">
              <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-gray-400" />
              <input
                type="text"
                placeholder={t('jobs.searchPlaceholder')}
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                className="w-full pl-10 pr-4 py-2 border border-gray-200 rounded-lg focus:ring-2 focus:ring-primary-500 focus:border-transparent"
              />
            </div>

            {/* Type Filter */}
            <select
              value={filterType}
              onChange={(e) => setFilterType(e.target.value)}
              className="px-3 py-2 border border-gray-200 rounded-lg focus:ring-2 focus:ring-primary-500"
            >
              <option value="">{t('jobs.allTypes')}</option>
              {Object.entries(TYPE_LABELS).map(([value, label]) => (
                <option key={value} value={value}>{label}</option>
              ))}
            </select>

            {/* Status Filter */}
            <select
              value={filterStatus}
              onChange={(e) => setFilterStatus(e.target.value)}
              className="px-3 py-2 border border-gray-200 rounded-lg focus:ring-2 focus:ring-primary-500"
            >
              <option value="">{t('jobs.allStatuses')}</option>
              <option value="pending">{t('jobs.status.pending')}</option>
              <option value="running">{t('jobs.status.running')}</option>
              <option value="completed">{t('jobs.status.completed')}</option>
              <option value="failed">{t('jobs.status.failed')}</option>
              <option value="cancelled">{t('jobs.status.cancelled') || 'Cancelled'}</option>
            </select>

            {/* Auto Refresh Toggle */}
            <button
              onClick={() => setAutoRefresh(!autoRefresh)}
              className={cn(
                "flex items-center space-x-2 px-3 py-2 rounded-lg transition-colors",
                autoRefresh ? "bg-primary-100 text-primary-700" : "bg-gray-100 text-gray-600"
              )}
            >
              <RefreshCw className={cn("w-4 h-4", autoRefresh && "animate-spin")} />
              <span className="text-sm">{t('jobs.autoRefresh')}</span>
            </button>

            {/* Manual Refresh */}
            <button
              onClick={() => { fetchJobs(); fetchStats(); }}
              className="p-2 text-gray-600 hover:bg-gray-100 rounded-lg"
              title={t('jobs.refresh')}
            >
              <RefreshCw className="w-5 h-5" />
            </button>

            {/* Clear Completed - Admin only */}
            {adminMode && (
              <button
                onClick={handleClearCompleted}
                className="flex items-center space-x-2 px-3 py-2 text-red-600 hover:bg-red-50 rounded-lg"
              >
                <Trash2 className="w-4 h-4" />
                <span className="text-sm">{t('jobs.clearCompleted')}</span>
              </button>
            )}
            
            <div
              className={cn(
                "flex items-center space-x-2 px-3 py-2 rounded-lg",
                adminMode ? "bg-yellow-100 text-yellow-700" : "bg-gray-100 text-gray-600"
              )}
              title="Current role"
            >
              <Shield className="w-4 h-4" />
              <span className="text-sm">{adminMode ? 'Admin' : 'User'}</span>
            </div>
          </div>
        </div>

        {/* Error Message */}
        {error && (
          <div className="card p-4 mb-6 bg-red-50 border-red-200">
            <div className="flex items-center space-x-2 text-red-700">
              <AlertCircle className="w-5 h-5" />
              <span>{error}</span>
            </div>
          </div>
        )}

        {/* Jobs Table */}
        <div className="card overflow-hidden">
          {loading ? (
            <div className="p-12 text-center">
              <Loader2 className="w-8 h-8 animate-spin text-primary-500 mx-auto mb-4" />
              <p className="text-gray-500">{t('common.loading')}</p>
            </div>
          ) : filteredJobs.length === 0 ? (
            <div className="p-12 text-center text-gray-500">
              <Clock className="w-12 h-12 mx-auto mb-4 opacity-50" />
              <p>{t('jobs.noJobs')}</p>
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full">
                <thead className="bg-gray-50 border-b border-gray-200">
                  <tr>
                    <th className="text-left px-4 py-3 text-sm font-semibold text-gray-900 w-12"></th>
                    <th className="text-left px-4 py-3 text-sm font-semibold text-gray-900">{t('jobs.columns.id')}</th>
                    <th className="text-left px-4 py-3 text-sm font-semibold text-gray-900">{t('jobs.columns.type')}</th>
                    <th className="text-left px-4 py-3 text-sm font-semibold text-gray-900">{t('jobs.columns.status')}</th>
                    <th className="text-left px-4 py-3 text-sm font-semibold text-gray-900">{t('jobs.columns.submitted')}</th>
                    <th className="text-left px-4 py-3 text-sm font-semibold text-gray-900">{t('jobs.columns.progress')}</th>
                    <th className="text-right px-4 py-3 text-sm font-semibold text-gray-900">{t('jobs.columns.actions')}</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-gray-100">
                  {filteredJobs.map((job) => {
                    const StatusIcon = STATUS_ICONS[job.status] || Clock
                    const isExpanded = expandedJob === job.id
                    
                    return (
                      <>
                        <tr 
                          key={job.id} 
                          className="hover:bg-gray-50 cursor-pointer"
                          onClick={() => setExpandedJob(isExpanded ? null : job.id)}
                        >
                          <td className="px-4 py-3">
                            {isExpanded ? (
                              <ChevronDown className="w-4 h-4 text-gray-400" />
                            ) : (
                              <ChevronRight className="w-4 h-4 text-gray-400" />
                            )}
                          </td>
                          <td className="px-4 py-3">
                            <code className="text-sm font-mono text-primary-600 bg-gray-100 px-2 py-1 rounded">
                              {job.id}
                            </code>
                          </td>
                          <td className="px-4 py-3">
                            <span className="text-sm text-gray-700">
                              {TYPE_LABELS[job.type] || job.type}
                            </span>
                          </td>
                          <td className="px-4 py-3">
                            <span className={cn(
                              "inline-flex items-center space-x-1.5 px-2.5 py-1 rounded-full text-xs font-medium",
                              STATUS_COLORS[job.status]
                            )}>
                              <StatusIcon className={cn(
                                "w-3.5 h-3.5",
                                job.status === 'running' && "animate-spin"
                              )} />
                              <span>{t(`jobs.status.${job.status}`)}</span>
                            </span>
                          </td>
                          <td className="px-4 py-3 text-sm text-gray-500">
                            {formatDate(job.created_at)}
                          </td>
                          <td className="px-4 py-3">
                            <div className="w-full bg-gray-200 rounded-full h-2">
                              <div 
                                className={cn(
                                  "h-2 rounded-full transition-all",
                                  job.status === 'completed' ? 'bg-green-500' :
                                  job.status === 'failed' ? 'bg-red-500' : 'bg-primary-500'
                                )}
                                style={{ width: `${job.progress}%` }}
                              />
                            </div>
                          </td>
                          <td className="px-4 py-3 text-right">
                            <div className="inline-flex items-center justify-end gap-1">
                              {['pending', 'running'].includes(job.status) && (
                                <button
                                  onClick={(e) => { e.stopPropagation(); handleCancel(job.id); }}
                                  className="p-1.5 text-gray-400 hover:text-amber-600 hover:bg-amber-50 rounded"
                                  title={t('jobs.cancel') || 'Cancel'}
                                >
                                  <PauseCircle className="w-4 h-4" />
                                </button>
                              )}
                              {['failed', 'cancelled'].includes(job.status) && (
                                <button
                                  onClick={(e) => { e.stopPropagation(); handleRetry(job.id); }}
                                  className="p-1.5 text-gray-400 hover:text-primary-600 hover:bg-primary-50 rounded"
                                  title={t('jobs.retry') || 'Retry'}
                                >
                                  <PlayCircle className="w-4 h-4" />
                                </button>
                              )}
                              {adminMode && (
                                <button
                                  onClick={(e) => { e.stopPropagation(); handleDelete(job.id); }}
                                  className="p-1.5 text-gray-400 hover:text-red-500 hover:bg-red-50 rounded"
                                  title={t('common.delete')}
                                >
                                  <Trash2 className="w-4 h-4" />
                                </button>
                              )}
                            </div>
                          </td>
                        </tr>
                        
                        {/* Expanded Details */}
                        <AnimatePresence>
                          {isExpanded && (
                            <motion.tr
                              initial={{ opacity: 0, height: 0 }}
                              animate={{ opacity: 1, height: 'auto' }}
                              exit={{ opacity: 0, height: 0 }}
                            >
                              <td colSpan={7} className="px-4 py-4 bg-gray-50">
                                <div className="space-y-4">
                                  {/* Details */}
                                  <div>
                                    <h4 className="font-medium text-gray-900 mb-2">{t('jobs.details')}</h4>
                                    <pre className="text-xs bg-white border rounded-lg p-3 overflow-x-auto">
                                      {JSON.stringify(job.details, null, 2)}
                                    </pre>
                                  </div>
                                  
                                  {(job.queue_name || job.retry_count || job.started_at || job.finished_at) && (
                                    <div>
                                      <h4 className="font-medium text-gray-900 mb-2">Queue</h4>
                                      <div className="grid grid-cols-2 md:grid-cols-4 gap-2 text-xs">
                                        <div className="bg-white border rounded-lg p-2"><span className="text-gray-500">Queue</span><div className="font-medium">{job.queue_name || 'default'}</div></div>
                                        <div className="bg-white border rounded-lg p-2"><span className="text-gray-500">Position</span><div className="font-medium">{job.queue_position || '-'}</div></div>
                                        <div className="bg-white border rounded-lg p-2"><span className="text-gray-500">Attempt</span><div className="font-medium">{job.attempt || 0}</div></div>
                                        <div className="bg-white border rounded-lg p-2"><span className="text-gray-500">Retry</span><div className="font-medium">{job.retry_count || 0}/{job.max_retries || 0}</div></div>
                                        <div className="bg-white border rounded-lg p-2"><span className="text-gray-500">Timeout</span><div className="font-medium">{job.timeout_seconds ? `${job.timeout_seconds}s` : '-'}</div></div>
                                        <div className="bg-white border rounded-lg p-2"><span className="text-gray-500">Heartbeat</span><div className="font-medium">{job.heartbeat_at ? formatDate(job.heartbeat_at) : '-'}</div></div>
                                        <div className="bg-white border rounded-lg p-2"><span className="text-gray-500">Started</span><div className="font-medium">{job.started_at ? formatDate(job.started_at) : '-'}</div></div>
                                        <div className="bg-white border rounded-lg p-2"><span className="text-gray-500">Finished</span><div className="font-medium">{job.finished_at ? formatDate(job.finished_at) : '-'}</div></div>
                                      </div>
                                    </div>
                                  )}

                                  {/* Result - Show simplified with download link */}
                                  {job.result && (
                                    <div>
                                      <h4 className="font-medium text-gray-900 mb-2">{t('jobs.result')}</h4>
                                      <div className="bg-white border rounded-lg p-3">
                                        {/* Summary */}
                                        {job.result.summary && (
                                          <p className="text-sm text-gray-700 mb-2">{job.result.summary}</p>
                                        )}
                                        
                                        {/* Download Link - Only for non-Agent jobs */}
                                        {job.result.download_url && job.type !== 'agent_chat' && (
                                          <div className="flex items-center space-x-3">
                                            <a
                                              href={`/api${job.result.download_url}`}
                                              download
                                              className="inline-flex items-center space-x-2 px-3 py-2 bg-primary-500 text-white rounded-lg hover:bg-primary-600 transition-colors text-sm font-medium"
                                              onClick={(e) => e.stopPropagation()}
                                            >
                                              <Download className="w-4 h-4" />
                                              <span>{t('jobs.downloadResult') || 'Download Result'}</span>
                                            </a>
                                            {job.result.expires_at && (
                                              <span className="text-xs text-amber-600 bg-amber-50 px-2 py-1 rounded">
                                                ⏰ {t('jobs.expiresAt') || 'Expires'}: {formatDate(job.result.expires_at)}
                                              </span>
                                            )}
                                          </div>
                                        )}
                                        
                                        {/* Agent jobs - show link to view in chat */}
                                        {job.type === 'agent_chat' && job.details?.conversation_id && (
                                          <Link
                                            to={`/chat?conversation=${job.details.conversation_id}`}
                                            onClick={(e) => {
                                              // Store the conversation_id in localStorage so Chat page can load it
                                              localStorage.setItem(getChatStorageKeys(user).PENDING_CONV, job.details.conversation_id)
                                              e.stopPropagation()
                                            }}
                                            className="inline-flex items-center space-x-2 px-3 py-2 bg-blue-50 text-blue-600 hover:bg-blue-100 rounded transition-colors text-sm"
                                          >
                                            <MessageCircle className="w-4 h-4" />
                                            <span>{t('jobs.viewInChat')}</span>
                                          </Link>
                                        )}
                                        {/* Agent jobs without conversation_id - just show text */}
                                        {job.type === 'agent_chat' && !job.details?.conversation_id && (
                                          <p className="text-sm text-gray-500 bg-gray-50 px-3 py-2 rounded">
                                            💬 {t('jobs.viewInChatHint')}
                                          </p>
                                        )}
                                        
                                        {/* Fallback: Show raw result if no summary/download */}
                                        {!job.result.summary && !job.result.download_url && (
                                          <pre className="text-xs overflow-x-auto max-h-32">
                                            {JSON.stringify(job.result, null, 2)}
                                          </pre>
                                        )}
                                      </div>
                                    </div>
                                  )}
                                  
                                  {/* Error */}
                                  {job.error && (
                                    <div>
                                      <h4 className="font-medium text-red-700 mb-2">{t('jobs.error')}</h4>
                                      <div className="text-sm bg-red-50 border border-red-200 rounded-lg p-3 text-red-700">
                                        {job.error}
                                      </div>
                                    </div>
                                  )}
                                  
                                  {/* Timestamps */}
                                  <div className="flex space-x-8 text-sm text-gray-500">
                                    <div>
                                      <span className="font-medium">{t('jobs.createdAt')}:</span>{' '}
                                      {formatDate(job.created_at)}
                                    </div>
                                    <div>
                                      <span className="font-medium">{t('jobs.updatedAt')}:</span>{' '}
                                      {formatDate(job.updated_at)}
                                    </div>
                                    {job.email && (
                                      <div>
                                        <span className="font-medium">{t('jobs.email')}:</span>{' '}
                                        {job.email}
                                      </div>
                                    )}
                                  </div>
                                </div>
                              </td>
                            </motion.tr>
                          )}
                        </AnimatePresence>
                      </>
                    )
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
