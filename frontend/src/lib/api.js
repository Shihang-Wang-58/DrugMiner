import axios from 'axios'

let authToken = localStorage.getItem('drugminer_access_token') || null

export const setAuthToken = (token) => {
  authToken = token
}

const api = axios.create({
  baseURL: '/api',
  headers: {
    'Content-Type': 'application/json',
  },
  timeout: 600000, // 10 minutes for long-running generation tasks
})

// Add bearer token to authenticated API requests
api.interceptors.request.use((config) => {
  if (authToken) {
    config.headers.Authorization = `Bearer ${authToken}`
  }
  return config
})

// Authentication
export const register = (payload) => api.post('/auth/register', payload)
export const login = (email, password) => api.post('/auth/login', { email, password })
export const getCurrentUser = () => api.get('/auth/me')
export const verifyEmail = (token) => api.get(`/auth/verify-email?token=${encodeURIComponent(token)}`)
export const forgotPassword = (email) => api.post('/auth/forgot-password', { email })
export const resetPassword = (token, newPassword) => api.post('/auth/reset-password', { token, new_password: newPassword })
export const getAdminUsers = () => api.get('/admin/users')
export const getAdminJobs = (params = {}) => api.get('/admin/jobs', { params })
export const getAdminConversations = (params = {}) => api.get('/admin/conversations', { params })
export const getAdminConversation = (conversationId) => api.get(`/admin/conversations/${conversationId}`)
export const getAdminAuditEvents = (params = {}) => api.get('/admin/audit-events', { params })
export const getAdminCampaigns = (params = {}) => api.get('/admin/campaigns', { params })
export const getAdminCampaign = (campaignId) => api.get(`/admin/campaigns/${campaignId}`)

// Health check
export const checkHealth = () => api.get('/health')

// Molecule operations
export const validateSmiles = (smiles) => 
  api.post('/utils/validate-smiles', { smiles })

// Similarity search with multiple methods
export const similaritySearch = (smiles, method = 'fingerprint', library = 'MolGlueDB', topK = 10, fingerprintType = 'morgan') => {
  if (method === 'ouroboros') {
    return api.post('/screening/ouroboros-search', { smiles, library, top_k: topK })
  } else if (method === 'pharmprofile') {
    return api.post('/screening/pharm-profiler-simple', { profile_smiles: smiles, library, top_k: topK })
  } else {
    return api.post('/screening/fingerprint-search', { smiles, library, top_k: topK, fingerprint_type: fingerprintType })
  }
}

// PharmProfiler virtual screening (Ouroboros core feature)
export const pharmProfilerSearch = (profileSmiles, library, topK = 100) =>
  api.post('/screening/pharm-profiler-simple', { profile_smiles: profileSmiles, library, top_k: topK })

export const encodeSmiles = (smiles) => 
  api.post('/utils/encode', { smiles })

// Molecule analysis - returns properties and visualization
export const analyzeMolecule = (smiles) =>
  api.post('/utils/analyze', { smiles })

// Property prediction
export const predictProperties = (params) => 
  api.post('/modeling/predict-smiles', params)

export const getAvailableProperties = () => 
  api.get('/modeling/available-properties')

export const getAvailablePredictors = () => 
  api.get('/modeling/available-predictors')

export const trainQSARModel = (params) => 
  api.post('/modeling/qsar-train', params)

export const getUserQSARModels = () =>
  api.get('/modeling/user-models')

export const predictWithUserQSARModel = (modelId, smilesList) =>
  api.post(`/modeling/user-models/${modelId}/predict`, { smiles_list: smilesList })

export const deleteUserQSARModel = (modelId) =>
  api.delete(`/modeling/user-models/${modelId}`)

export const compareOuroborosSimilarity = (params) => 
  api.post('/screening/ouroboros-similarity', params)

export const runMolecularDocking = (params) =>
  api.post('/docking/xdock', params)

// Compound libraries
export const getCompoundLibraries = () =>
  api.get('/screening/compound-libraries')

// Molecule generation
export const generateMolecules = (params) => 
  api.post('/generation/simple', params)

export const optimizeMolecules = (smiles, target, steps = 10) => 
  api.post('/generation/migrate', { smiles, target, steps })

// Virtual screening
export const screenMolecules = (smiles_list, target, topK = 100) => 
  api.post('/screening/pharm-profiler', { smiles_list, target, top_k: topK })

// Clustering
export const clusterMolecules = (smiles_list, numClusters = 5) => 
  api.post('/screening/cluster', { smiles_list, num_clusters: numClusters })

// Agent chat
export const chatWithAgent = (message, conversationId = null, mode = 'fast', options = {}) =>
  api.post('/agent/chat', {
    message,
    conversation_id: conversationId,
    mode,
    skill: options.skill || 'auto',
    attachment_ids: options.attachmentIds || [],
    client_message_id: options.clientMessageId || null,
  })

export const getAgentSkills = () => api.get('/agent/skills')

export const uploadAgentAttachment = (file) => {
  const form = new FormData()
  form.append('file', file)
  return api.post('/agent/attachments', form, {
    headers: { 'Content-Type': 'multipart/form-data' },
    timeout: 120000,
  })
}

export const deleteAgentAttachment = (attachmentId) =>
  api.delete(`/agent/attachments/${attachmentId}`)

// Agent chat with streaming (SSE)
export const chatWithAgentStream = (message, conversationId = null, mode = 'fast', onEvent, options = {}) => {
  return new Promise((resolve, reject) => {
    const url = '/api/agent/chat/stream'
    
    fetch(url, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...(authToken ? { Authorization: `Bearer ${authToken}` } : {})
      },
      body: JSON.stringify({
        message,
        conversation_id: conversationId,
        mode,
        stream: true,
        skill: options.skill || 'auto',
        attachment_ids: options.attachmentIds || [],
        client_message_id: options.clientMessageId || null,
      })
    })
    .then(response => {
      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`)
      }
      
      const reader = response.body.getReader()
      const decoder = new TextDecoder()
      let buffer = ''
      
      const processStream = async () => {
        while (true) {
          const { done, value } = await reader.read()
          if (done) break
          
          buffer += decoder.decode(value, { stream: true })
          
          // Process complete SSE messages
          const lines = buffer.split('\n')
          buffer = lines.pop() || ''
          
          for (const line of lines) {
            if (line.startsWith('data: ')) {
              try {
                const data = JSON.parse(line.slice(6))
                if (onEvent) onEvent(data)
                
                // Resolve on complete event
                if (data.event === 'complete') {
                  resolve(data.data)
                }
              } catch (e) {
                console.warn('Failed to parse SSE data:', e)
              }
            }
          }
        }
      }
      
      processStream().catch(reject)
    })
    .catch(reject)
  })
}

export const generateReport = (conversationId) => 
  api.post('/agent/report', { conversation_id: conversationId })

export const getTaskStatus = (conversationId) =>
  api.get(`/agent/task/${conversationId}`)

export const listConversations = () => 
  api.get('/agent/conversations')

export const getConversation = (conversationId) => 
  api.get(`/agent/conversation/${conversationId}`)

// Boltz2 Affinity Prediction
export const getBoltz2Status = () => 
  api.get('/affinity/status')

// Literature research
export const searchLiterature = (params) =>
  api.post('/research/literature/search', params)

export const getLiteratureArticle = (identifier) =>
  api.post('/research/literature/article', { identifier })

export const getRelatedLiterature = (identifier, relation, limit = 10) =>
  api.post('/research/literature/related', { identifier, relation, limit })

export const exportLiterature = (records, format = 'csv') =>
  api.post('/research/literature/export', { records, format })

// Auditable research campaigns
export const createResearchCampaign = (payload) =>
  api.post('/research/campaigns', payload)

export const listResearchCampaigns = (includeArchived = false) =>
  api.get('/research/campaigns', { params: { include_archived: includeArchived } })

export const getResearchCampaign = (campaignId) =>
  api.get(`/research/campaigns/${campaignId}`)

export const updateResearchCampaign = (campaignId, payload) =>
  api.patch(`/research/campaigns/${campaignId}`, payload)

export const startResearchCampaign = (campaignId, modelName = null) =>
  api.post(`/research/campaigns/${campaignId}/runs`, { model_name: modelName })

export const decideResearchCampaign = (campaignId, action, comment = '') =>
  api.post(`/research/campaigns/${campaignId}/decisions`, { action, comment })

export const archiveResearchCampaign = (campaignId) =>
  api.post(`/research/campaigns/${campaignId}/archive`)

export const exportResearchCampaign = (campaignId) =>
  api.get(`/research/campaigns/${campaignId}/export`)

// Structure preparation and protected result access
export const generateConformer = (smiles, optimize = true) =>
  api.post('/structures/conformer', { smiles, optimize })

export const getResultText = async (downloadUrl) => {
  const path = downloadUrl.startsWith('/api') ? downloadUrl.slice(4) : downloadUrl
  const response = await api.get(path, { responseType: 'text' })
  return response.data
}

export const getResultBlob = (downloadUrl) => {
  const path = downloadUrl.startsWith('/api') ? downloadUrl.slice(4) : downloadUrl
  return api.get(path, { responseType: 'blob' })
}

// Get available docking methods
export const getDockingMethods = () =>
  api.get('/docking/methods')

// Run docking with specified method
export const runDocking = (protein, ligand, method = 'boltz2', options = {}) =>
  api.post('/docking/dock', {
    protein,
    ligand,
    method,
    ...options
  })

// Run batch docking
export const runBatchDocking = (protein, ligands, method = 'boltz2', options = {}) =>
  api.post('/docking/batch', {
    protein,
    ligands,
    method,
    ...options
  })

export const predictAffinity = (proteinSequence, ligandSmiles, options = {}) => 
  api.post('/affinity/predict', {
    protein_sequence: proteinSequence,
    ligand_smiles: ligandSmiles,
    use_msa_server: options.useMsaServer ?? true,
    recycling_steps: options.recyclingSteps ?? 3,
    diffusion_samples: options.diffusionSamples ?? 1,
    diffusion_samples_affinity: options.diffusionSamplesAffinity ?? 5,
    device: options.device ?? 'gpu'
  })

export const batchPredictAffinity = (proteinSequence, ligandSmilesList, options = {}) => 
  api.post('/affinity/batch', {
    protein_sequence: proteinSequence,
    ligand_smiles_list: ligandSmilesList,
    use_msa_server: options.useMsaServer ?? true,
    recycling_steps: options.recyclingSteps ?? 3,
    diffusion_samples_affinity: options.diffusionSamplesAffinity ?? 5,
    device: options.device ?? 'gpu',
    top_k: options.topK ?? 10,
    notification_email: options.notificationEmail ?? null
  })

// Email Notification
export const sendEmailNotification = (email, subject, content) =>
  api.post('/email/send', {
    email: email,
    subject: subject,
    content: content
  })

// Job Notification Email with professional template and CSV attachment
export const sendJobNotification = (email, taskType, taskDetails, results, includeCSV = true) =>
  api.post('/email/job-notification', {
    email: email,
    task_type: taskType,
    task_status: 'completed',
    task_details: taskDetails,
    results: results,
    include_csv: includeCSV
  })

// Jobs Management
export const listJobs = (params = {}) => {
  const query = new URLSearchParams()
  if (params.type) query.append('type', params.type)
  if (params.status) query.append('status', params.status)
  query.append('limit', params.limit || 100)
  query.append('offset', params.offset || 0)
  return api.get(`/jobs?${query}`)
}

export const getJobStats = () => api.get('/jobs/stats')

export const getJobTypes = () => api.get('/jobs/types')

export const getJob = (jobId) => api.get(`/jobs/${jobId}`)

export const cancelJob = (jobId) => api.post(`/jobs/${jobId}/cancel`)

export const retryJob = (jobId) => api.post(`/jobs/${jobId}/retry`)

export const deleteJob = (jobId) => api.delete(`/jobs/${jobId}`)

export default api
