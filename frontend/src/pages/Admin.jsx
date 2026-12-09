import { useEffect, useState } from 'react'
import { Shield, Users, Briefcase, FlaskConical, MessageCircle, ScrollText, X } from 'lucide-react'
import {
  getAdminAuditEvents,
  getAdminCampaign,
  getAdminCampaigns,
  getAdminConversation,
  getAdminConversations,
  getAdminJobs,
  getAdminUsers,
} from '../lib/api'
import { useAuth } from '../context/AuthContext'

function formatBytes(value) {
  const bytes = Number(value || 0)
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 ** 2) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 ** 2)).toFixed(1)} MB`
}

export default function Admin() {
  const { user } = useAuth()
  const [users, setUsers] = useState([])
  const [jobs, setJobs] = useState([])
  const [campaigns, setCampaigns] = useState([])
  const [conversations, setConversations] = useState([])
  const [auditEvents, setAuditEvents] = useState([])
  const [activeUserId, setActiveUserId] = useState('')
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(true)
  const [selectedConversation, setSelectedConversation] = useState(null)
  const [selectedCampaign, setSelectedCampaign] = useState(null)
  const [conversationLoading, setConversationLoading] = useState(false)

  const load = async (userId = '') => {
    setLoading(true)
    setError('')
    try {
      const [u, j, c, a, r] = await Promise.all([
        getAdminUsers(),
        getAdminJobs(userId ? { user_id: userId } : {}),
        getAdminConversations(userId ? { user_id: userId } : {}),
        getAdminAuditEvents(),
        getAdminCampaigns(userId ? { user_id: userId } : {}),
      ])
      setUsers(u.data.users || [])
      setJobs(j.data.jobs || [])
      setConversations(c.data.conversations || [])
      setAuditEvents(a.data.events || [])
      setCampaigns(r.data.campaigns || [])
    } catch (err) {
      setError(err.response?.data?.detail || 'Failed to load admin data')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => { load(activeUserId) }, [activeUserId])

  const openConversation = async (conversationId) => {
    setConversationLoading(true)
    setError('')
    try {
      const res = await getAdminConversation(conversationId)
      setSelectedConversation(res.data)
    } catch (err) {
      setError(err.response?.data?.detail || 'Failed to load conversation')
    } finally {
      setConversationLoading(false)
    }
  }

  const openCampaign = async (campaignId) => {
    setConversationLoading(true)
    setError('')
    try {
      const res = await getAdminCampaign(campaignId)
      setSelectedCampaign(res.data)
    } catch (err) {
      setError(err.response?.data?.detail || 'Failed to load research campaign')
    } finally {
      setConversationLoading(false)
    }
  }

  if (user?.role !== 'admin') {
    return <div className="max-w-4xl mx-auto px-4 py-12 text-red-600">Admin access required.</div>
  }

  return (
    <div className="max-w-7xl mx-auto px-4 py-8 space-y-6">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 rounded-lg bg-yellow-100 text-yellow-700 flex items-center justify-center"><Shield className="w-5 h-5" /></div>
          <div>
            <h1 className="text-2xl font-bold text-gray-900">Admin Console</h1>
            <p className="text-sm text-gray-500">Review users, jobs, and current Agent conversations.</p>
          </div>
        </div>
        <select className="input-field max-w-xs" value={activeUserId} onChange={(e) => setActiveUserId(e.target.value)}>
          <option value="">All users</option>
          {users.map((u) => <option key={u.id} value={u.id}>{u.email}</option>)}
        </select>
      </div>

      {error && <div className="rounded-lg bg-red-50 text-red-700 px-4 py-3">{error}</div>}
      {loading && <div className="text-gray-500">Loading...</div>}

      <div className="grid sm:grid-cols-2 xl:grid-cols-5 gap-4">
        <Stat icon={Users} label="Users" value={users.length} />
        <Stat icon={Briefcase} label="Jobs" value={jobs.length} />
        <Stat icon={MessageCircle} label="Conversations" value={conversations.length} />
        <Stat icon={FlaskConical} label="Campaigns" value={campaigns.length} />
        <Stat icon={ScrollText} label="Audit events" value={auditEvents.length} />
      </div>

      <section className="bg-white border border-gray-100 rounded-lg overflow-hidden">
        <div className="px-5 py-4 border-b border-gray-100 font-semibold">Registered users</div>
        <div className="overflow-x-auto">
          <table className="min-w-full text-sm">
            <thead className="bg-gray-50 text-gray-500"><tr><th className="text-left px-4 py-3">Email</th><th className="text-left px-4 py-3">Name</th><th className="text-left px-4 py-3">Role</th><th className="text-left px-4 py-3">Verified</th><th className="text-left px-4 py-3">Jobs</th><th className="text-left px-4 py-3">Models</th><th className="text-left px-4 py-3">Last login</th></tr></thead>
            <tbody>
              {users.map((u) => <tr key={u.id} className="border-t border-gray-100"><td className="px-4 py-3 font-medium">{u.email}</td><td className="px-4 py-3">{u.name || '-'}</td><td className="px-4 py-3">{u.role}</td><td className="px-4 py-3">{u.is_verified ? 'Yes' : 'No'}</td><td className="px-4 py-3">{u.job_count}</td><td className="px-4 py-3">{formatBytes(u.model_bytes)}</td><td className="px-4 py-3">{u.last_login_at || '-'}</td></tr>)}
            </tbody>
          </table>
        </div>
      </section>

      <section className="bg-white border border-gray-100 rounded-lg overflow-hidden">
        <div className="px-5 py-4 border-b border-gray-100 font-semibold">Research campaigns</div>
        <div className="divide-y divide-gray-100">
          {campaigns.map((campaign) => (
            <button
              key={campaign.id}
              onClick={() => openCampaign(campaign.id)}
              className="w-full px-5 py-3 text-left text-sm hover:bg-gray-50"
            >
              <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
                <span className="font-medium text-gray-900">{campaign.title}</span>
                <span>{campaign.user_email || campaign.user_id}</span>
                <span className="font-medium">{campaign.status}</span>
                <span className="text-gray-500">{campaign.current_stage}</span>
                <span className="text-gray-500">{campaign.run_count} runs</span>
                <span className="font-medium text-primary-600">View</span>
              </div>
              <div className="mt-1 truncate text-gray-600">{campaign.objective}</div>
            </button>
          ))}
          {!campaigns.length && !loading && <div className="px-5 py-4 text-sm text-gray-500">No research campaigns.</div>}
        </div>
      </section>

      <section className="bg-white border border-gray-100 rounded-lg overflow-hidden">
        <div className="px-5 py-4 border-b border-gray-100 font-semibold">Recent jobs</div>
        <div className="divide-y divide-gray-100">
          {jobs.slice(0, 50).map((job) => <div key={job.id} className="px-5 py-3 text-sm"><div className="flex flex-wrap gap-3"><span className="font-mono">{job.id}</span><span>{job.user_email || job.user_id || 'unknown'}</span><span>{job.type}</span><span className="font-medium">{job.status}</span><span className="text-gray-500">{job.created_at}</span></div>{job.error && <div className="mt-1 text-red-600">{job.error}</div>}</div>)}
        </div>
      </section>

      <section className="bg-white border border-gray-100 rounded-lg overflow-hidden">
        <div className="px-5 py-4 border-b border-gray-100 font-semibold">Current Agent conversations</div>
        <div className="divide-y divide-gray-100">
          {conversations.map((conv) => <button key={conv.conversation_id} onClick={() => openConversation(conv.conversation_id)} className="w-full text-left px-5 py-3 text-sm hover:bg-gray-50"><div className="flex flex-wrap gap-3"><span className="font-mono">{conv.conversation_id.slice(0, 8)}</span><span>{conv.user_email || conv.user_id}</span><span>{conv.message_count} messages</span><span className="text-gray-500">{conv.created_at}</span><span className="text-primary-600 font-medium">View</span></div><div className="mt-1 text-gray-700 truncate">{conv.last_message}</div></button>)}
        </div>
      </section>

      <section className="bg-white border border-gray-100 rounded-lg overflow-hidden">
        <div className="px-5 py-4 border-b border-gray-100 font-semibold">Audit events</div>
        <div className="overflow-x-auto">
          <table className="min-w-full text-sm">
            <thead className="bg-gray-50 text-gray-500"><tr><th className="text-left px-4 py-3">Time</th><th className="text-left px-4 py-3">Action</th><th className="text-left px-4 py-3">Resource</th><th className="text-left px-4 py-3">Actor</th></tr></thead>
            <tbody>{auditEvents.slice(0, 100).map((event) => <tr key={event.id} className="border-t border-gray-100"><td className="px-4 py-3 whitespace-nowrap">{event.created_at}</td><td className="px-4 py-3 font-medium">{event.action}</td><td className="px-4 py-3 font-mono text-xs">{event.resource_type}:{event.resource_id || '-'}</td><td className="px-4 py-3 font-mono text-xs">{event.actor_user_id || 'system'}</td></tr>)}</tbody>
          </table>
        </div>
      </section>

      {selectedConversation && (

        <div className="fixed inset-0 z-50 bg-black/40 flex items-center justify-center px-4 py-6">
          <div className="bg-white w-full max-w-4xl max-h-[85vh] rounded-lg shadow-xl border border-gray-100 flex flex-col">
            <div className="px-5 py-4 border-b border-gray-100 flex items-start justify-between gap-4">
              <div>
                <h2 className="text-lg font-semibold text-gray-900">Agent Conversation</h2>
                <p className="text-sm text-gray-500 font-mono">{selectedConversation.id}</p>
                <p className="text-sm text-gray-500">User: {users.find((u) => u.id === selectedConversation.user_id)?.email || selectedConversation.user_id}</p>
              </div>
              <button onClick={() => setSelectedConversation(null)} className="p-2 rounded-lg text-gray-500 hover:bg-gray-100 hover:text-gray-900">
                <X className="w-5 h-5" />
              </button>
            </div>
            <div className="overflow-y-auto p-5 space-y-4">
              {(selectedConversation.messages || []).map((msg, idx) => (
                <div key={idx} className={`border rounded-lg p-4 ${msg.role === 'user' ? 'bg-primary-50 border-primary-100' : 'bg-gray-50 border-gray-100'}`}>
                  <div className="flex items-center justify-between gap-3 mb-2">
                    <span className="text-sm font-semibold text-gray-900">{msg.role}</span>
                    <span className="text-xs text-gray-500">{msg.timestamp}</span>
                  </div>
                  <pre className="whitespace-pre-wrap break-words text-sm text-gray-800 font-sans">{msg.content}</pre>
                </div>
              ))}
              {conversationLoading && <div className="text-gray-500">Loading conversation...</div>}
            </div>
          </div>
        </div>
      )}

      {selectedCampaign && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 px-4 py-6">
          <div className="flex max-h-[88vh] w-full max-w-5xl flex-col rounded-lg border border-gray-100 bg-white shadow-xl">
            <div className="flex items-start justify-between gap-4 border-b border-gray-100 px-5 py-4">
              <div className="min-w-0">
                <h2 className="truncate text-lg font-semibold text-gray-900">{selectedCampaign.title}</h2>
                <p className="font-mono text-xs text-gray-500">{selectedCampaign.id}</p>
                <p className="mt-1 text-sm text-gray-500">
                  {users.find((u) => u.id === selectedCampaign.user_id)?.email || selectedCampaign.user_id}
                  {' | '}{selectedCampaign.status} / {selectedCampaign.current_stage}
                </p>
              </div>
              <button onClick={() => setSelectedCampaign(null)} className="p-2 rounded-lg text-gray-500 hover:bg-gray-100 hover:text-gray-900" aria-label="Close campaign">
                <X className="h-5 w-5" />
              </button>
            </div>
            <div className="space-y-6 overflow-y-auto p-5 text-sm">
              <AdminDetailSection title="Objective"><p className="whitespace-pre-wrap text-gray-700">{selectedCampaign.objective}</p></AdminDetailSection>
              <AdminDetailSection title={`Hypotheses (${selectedCampaign.hypotheses?.length || 0})`}>
                <div className="divide-y divide-gray-100">
                  {(selectedCampaign.hypotheses || []).map((item) => (
                    <div key={item.id} className="py-3">
                      <div className="flex flex-wrap gap-2 font-medium text-gray-900">
                        <span>#{item.rank || '-'}</span><span>{item.statement}</span><span className="text-primary-700">{Object.values(item.scores || {}).reduce((sum, value) => sum + Number(value || 0), 0)} / 24</span>
                      </div>
                      <p className="mt-1 whitespace-pre-wrap text-gray-600">{item.rationale}</p>
                    </div>
                  ))}
                </div>
              </AdminDetailSection>
              <AdminDetailSection title={`Stage outputs (${selectedCampaign.stages?.length || 0})`}>
                <JsonRows rows={selectedCampaign.stages || []} labelKey="stage" />
              </AdminDetailSection>
              <AdminDetailSection title={`Reviews and decisions (${(selectedCampaign.reviews?.length || 0) + (selectedCampaign.decisions?.length || 0)})`}>
                <JsonRows rows={[...(selectedCampaign.reviews || []), ...(selectedCampaign.decisions || [])]} labelKey="action" />
              </AdminDetailSection>
              <AdminDetailSection title={`Runs (${selectedCampaign.runs?.length || 0})`}>
                <JsonRows rows={selectedCampaign.runs || []} labelKey="status" />
              </AdminDetailSection>
            </div>
          </div>
        </div>
      )}

    </div>
  )
}

function Stat({ icon: Icon, label, value }) {
  return <div className="bg-white border border-gray-100 rounded-lg p-5 flex items-center gap-4"><div className="w-10 h-10 rounded-lg bg-primary-50 text-primary-600 flex items-center justify-center"><Icon className="w-5 h-5" /></div><div><div className="text-2xl font-bold text-gray-900">{value}</div><div className="text-sm text-gray-500">{label}</div></div></div>
}

function AdminDetailSection({ title, children }) {
  return <section><h3 className="mb-2 font-semibold text-gray-900">{title}</h3><div className="border-t border-gray-100">{children}</div></section>
}

function JsonRows({ rows, labelKey }) {
  if (!rows.length) return <div className="py-3 text-gray-500">None</div>
  return <div className="divide-y divide-gray-100">{rows.map((row, index) => (
    <details key={row.id || index} className="py-3">
      <summary className="cursor-pointer font-medium text-gray-700">{row[labelKey] || row.stage || `Record ${index + 1}`}</summary>
      <pre className="mt-2 overflow-x-auto whitespace-pre-wrap break-words rounded-md bg-gray-50 p-3 text-xs text-gray-700">{JSON.stringify(row, null, 2)}</pre>
    </details>
  ))}</div>
}
