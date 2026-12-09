import React, { useState, useRef, useEffect, useCallback, useMemo } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { useTranslation } from 'react-i18next'
import { Link, useSearchParams } from 'react-router-dom'
import { 
  Send, 
  Loader2, 
  Bot, 
  User, 
  FileText,
  RefreshCw,
  Copy,
  Check,
  Sparkles,
  Trash2,
  Upload,
  FileUp,
  X,
  History,
  Plus,
  MessageSquare,
  ChevronLeft,
  ChevronRight,
  Zap,
  Brain,
  Wand2,
  Activity,
  CheckCircle2,
  AlertCircle,
  Download,
  ChevronDown,
  Settings2,
  Lightbulb,
  Search,
  FlaskConical
} from 'lucide-react'
import {
  chatWithAgent,
  chatWithAgentStream,
  deleteAgentAttachment,
  generateReport,
  getAgentSkills,
  getConversation,
  getResultBlob,
  getTaskStatus,
  uploadAgentAttachment,
} from '../lib/api'
import { useAuth } from '../context/AuthContext'
import { getChatStorageKeys } from '../lib/storageKeys'
import { cn } from '../lib/utils'

// Load conversations from per-user localStorage
const loadConversations = (storageKeys) => {
  try {
    const saved = localStorage.getItem(storageKeys.CONVERSATIONS)
    return saved ? JSON.parse(saved) : []
  } catch {
    return []
  }
}

const normalizeMessage = (message) => {
  const metadata = message?.metadata || {}
  return {
    ...message,
    citations: message?.citations || metadata.citations || [],
    artifacts: message?.artifacts || metadata.artifacts || [],
    attachments: message?.attachments || metadata.attachments || [],
    tool_trace: message?.tool_trace || metadata.tool_trace || [],
  }
}

const renderableMessage = (message) => {
  let content = message?.content || ''
  for (const citation of message?.citations || []) {
    const citationId = citation.citation_id || citation.id
    const url = citation.url
    if (!citationId || !url) continue
    const marker = `[[${citationId}]]`
    content = content.split(marker).join(`[${citationId}](${url})`)
  }
  return content
}

const newClientMessageId = () => (
  globalThis.crypto?.randomUUID?.()
  || `chat-${Date.now()}-${Math.random().toString(36).slice(2)}`
)

// Save conversations to per-user localStorage
const saveConversations = (storageKeys, conversations) => {
  try {
    localStorage.setItem(storageKeys.CONVERSATIONS, JSON.stringify(conversations))
  } catch (e) {
    console.error('Failed to save conversations:', e)
  }
}

export default function Chat() {
  const { t, i18n } = useTranslation()
  const { user } = useAuth()
  const storageKeys = useMemo(() => getChatStorageKeys(user), [user?.id, user?.email])
  const [searchParams, setSearchParams] = useSearchParams()
  const [messages, setMessages] = useState([])
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [conversationId, setConversationId] = useState(null)
  const [copiedIndex, setCopiedIndex] = useState(null)
  const [generatingReport, setGeneratingReport] = useState(false)
  
  // New state for enhanced features
  const [conversations, setConversations] = useState([])
  const [currentConvIndex, setCurrentConvIndex] = useState(-1)
  const [showHistory, setShowHistory] = useState(false)
  const [uploadedFile, setUploadedFile] = useState(null)
  const [uploadingFile, setUploadingFile] = useState(false)
  const [fileError, setFileError] = useState(null)
  const [isDragging, setIsDragging] = useState(false)
  
  // Agent progress state
  const [agentProgress, setAgentProgress] = useState(null)  // { tool, step, message, status }
  const [toolHistory, setToolHistory] = useState([])  // List of executed tools
  const [thinkingHistory, setThinkingHistory] = useState([])  // List of thinking messages
  const toolHistoryRef = useRef([])  // Ref to track latest tool history
  
  // Mode selection state (inspired by Origene)
  const [agentMode, setAgentMode] = useState('fast')  // 'fast', 'deep', 'hypothesis'
  const [agentSkill, setAgentSkill] = useState(() => localStorage.getItem('drugminer_agent_skill') || 'auto')
  const [agentSkills, setAgentSkills] = useState([])
  const [showModeSelector, setShowModeSelector] = useState(false)
  const [showTemplates, setShowTemplates] = useState(true)
  
  const messagesEndRef = useRef(null)
  const inputRef = useRef(null)
  const fileInputRef = useRef(null)
  const isInitialMount = useRef(true)
  const isLoadingFromStorage = useRef(false)  // Flag to prevent save during load
  
  // Agent modes configuration
  const agentModes = {
    fast: {
      label: i18n.language === 'zh' ? '快速模式' : 'Fast Mode',
      description: i18n.language === 'zh' ? '快速回答，适合简单问题 (30s-2分钟)' : 'Quick answers for simple questions (30s-2 min)',
      icon: Zap,
      color: 'text-green-500',
      params: { replica_num: 2, steps: 100 }
    },
    deep: {
      label: i18n.language === 'zh' ? '深度研究模式' : 'Deep Research Mode',
      description: i18n.language === 'zh' ? '全面分析，适合复杂研究任务 (5-15分钟)' : 'Comprehensive analysis for complex tasks (5-15 min)',
      icon: Brain,
      color: 'text-purple-500',
      params: { replica_num: 8, steps: 500 }
    },
  }

  useEffect(() => {
    let active = true
    getAgentSkills()
      .then((response) => {
        const skills = response.data?.skills || []
        if (active) setAgentSkills(skills)
        if (skills.length && !skills.some((skill) => skill.id === agentSkill)) setAgentSkill('auto')
      })
      .catch(() => setAgentSkills([]))
    return () => { active = false }
  }, [])

  useEffect(() => {
    localStorage.setItem('drugminer_agent_skill', agentSkill)
  }, [agentSkill])
  
  // Preset templates (inspired by Origene)
  const presetTemplates = [
    {
      category: i18n.language === 'zh' ? '靶点发现' : 'Target Discovery',
      templates: [
        {
          title: i18n.language === 'zh' ? '靶点化合物检索' : 'Target Compound Search',
          prompt: i18n.language === 'zh' 
            ? '请帮我搜索针对{靶点名称}的已知活性化合物，并分析它们的结构特征'
            : 'Please search for known active compounds against {target_name} and analyze their structural features',
          icon: '🔍'
        },
        {
          title: i18n.language === 'zh' ? '蛋白序列获取' : 'Get Protein Sequence',
          prompt: i18n.language === 'zh'
            ? '请获取{基因名称}的蛋白序列，并提供基本信息'
            : 'Please get the protein sequence for {gene_name} and provide basic information',
          icon: '🧬'
        }
      ]
    },
    {
      category: i18n.language === 'zh' ? '分子生成' : 'Molecule Generation',
      templates: [
        {
          title: i18n.language === 'zh' ? '骨架跃迁探索' : 'Scaffold Hopping',
          prompt: i18n.language === 'zh'
            ? '请基于分子 {SMILES} 进行骨架跃迁探索，生成结构多样的类似物'
            : 'Please perform scaffold hopping based on molecule {SMILES} to generate structurally diverse analogs',
          icon: '⚗️'
        },
        {
          title: i18n.language === 'zh' ? '先导化合物优化' : 'Lead Optimization',
          prompt: i18n.language === 'zh'
            ? '请优化分子 {SMILES} 的ADMET性质，特别关注溶解度和代谢稳定性'
            : 'Please optimize the ADMET properties of molecule {SMILES}, focusing on solubility and metabolic stability',
          icon: '🎯'
        },
        {
          title: i18n.language === 'zh' ? '新分子设计' : 'De Novo Design',
          prompt: i18n.language === 'zh'
            ? '请针对{靶点}设计全新的小分子抑制剂，考虑类药性和合成可行性'
            : 'Please design novel small molecule inhibitors for {target}, considering drug-likeness and synthetic feasibility',
          icon: '✨'
        }
      ]
    },
    {
      category: i18n.language === 'zh' ? '性质预测' : 'Property Prediction',
      templates: [
        {
          title: i18n.language === 'zh' ? 'ADMET预测' : 'ADMET Prediction',
          prompt: i18n.language === 'zh'
            ? '请预测分子 {SMILES} 的ADMET性质，包括溶解度、渗透性和代谢'
            : 'Please predict the ADMET properties of molecule {SMILES}, including solubility, permeability, and metabolism',
          icon: '📊'
        },
        {
          title: i18n.language === 'zh' ? '亲和力预测' : 'Affinity Prediction',
          prompt: i18n.language === 'zh'
            ? '请使用Boltz2预测分子 {SMILES} 与蛋白{靶点}的结合亲和力'
            : 'Please use Boltz2 to predict the binding affinity between molecule {SMILES} and protein {target}',
          icon: '🔗'
        }
      ]
    },
    {
      category: i18n.language === 'zh' ? '虚拟筛选' : 'Virtual Screening',
      templates: [
        {
          title: i18n.language === 'zh' ? '相似性筛选' : 'Similarity Screening',
          prompt: i18n.language === 'zh'
            ? '请在化合物库中筛选与 {SMILES} 相似的分子，并按相似度排序'
            : 'Please screen compounds similar to {SMILES} from the library and rank by similarity',
          icon: '🔬'
        },
        {
          title: i18n.language === 'zh' ? '药效团筛选' : 'Pharmacophore Screening',
          prompt: i18n.language === 'zh'
            ? '请基于参考分子 {SMILES} 的药效团特征进行虚拟筛选'
            : 'Please perform virtual screening based on the pharmacophore features of reference molecule {SMILES}',
          icon: '💊'
        }
      ]
    }
  ]

  // Load saved conversations on mount and handle URL parameters
  useEffect(() => {
    isLoadingFromStorage.current = true  // Prevent save during load
    
    const saved = loadConversations(storageKeys)
    setConversations(saved)
    
    // Check for conversation ID from URL parameters (from JobStatus "View in Chat")
    const urlConversationId = searchParams.get('conversation')
    // Also check localStorage for pending conversation (backup method)
    const pendingConversationId = localStorage.getItem(storageKeys.PENDING_CONV)
    const targetConvId = urlConversationId || pendingConversationId
    
    // Clear the pending conversation from localStorage if it exists
    if (pendingConversationId) {
      localStorage.removeItem(storageKeys.PENDING_CONV)
    }
    
    // Clear URL parameter after reading
    if (urlConversationId) {
      setSearchParams({}, { replace: true })
    }
    
    let loadedConvId = null
    let loadedMessages = []
    
    // If we have a target conversation ID from URL/pending, try to load it
    if (targetConvId) {
      console.log('🔗 Loading conversation from URL/pending:', targetConvId)
      
      // First try to find it in saved conversations
      const savedConvIdx = saved.findIndex(c => c.conversationId === targetConvId)
      if (savedConvIdx >= 0) {
        setCurrentConvIndex(savedConvIdx)
        loadedMessages = saved[savedConvIdx].messages
        loadedConvId = saved[savedConvIdx].conversationId
        setMessages(loadedMessages)
        setConversationId(loadedConvId)
        console.log('📦 Found conversation in localStorage:', savedConvIdx)
      } else {
        // Not in localStorage, set the conversation ID and try to load from backend
        setConversationId(targetConvId)
        loadedConvId = targetConvId
        setMessages([{
          role: 'assistant',
          content: t('chat.loadingConversation') || 'Loading conversation...'
        }])
        console.log('🌐 Conversation not in localStorage, will load from backend')
      }
    } else {
      // No target conversation, load last active conversation
      const lastIndex = localStorage.getItem(storageKeys.CURRENT_CONV)
      
      if (lastIndex !== null && saved[parseInt(lastIndex)]) {
        const idx = parseInt(lastIndex)
        setCurrentConvIndex(idx)
        loadedMessages = saved[idx].messages
        loadedConvId = saved[idx].conversationId
        setMessages(loadedMessages)
        setConversationId(loadedConvId)
        console.log('📦 Restored conversation:', idx, 'with', loadedMessages.length, 'messages')
      } else {
        // Initialize with welcome message
        setMessages([{
          role: 'assistant',
          content: t('chat.welcome')
        }])
      }
    }
    
    // Allow saving after a short delay to ensure state is settled
    setTimeout(() => {
      isLoadingFromStorage.current = false
      
      // After loading from storage, check for pending tasks immediately
      // This handles the case where user navigated away while agent was running
      if (loadedConvId) {
        checkPendingTaskForConversation(loadedConvId, loadedMessages)
      }
    }, 200)
  }, [storageKeys])
  
  // Function to check pending task for a specific conversation
  const checkPendingTaskForConversation = async (convId, currentMessages) => {
    if (!convId) return
    
    console.log('🔍 Checking pending task for conversation:', convId)
    
    try {
      // First check if there's a pending result or running task
      const response = await getTaskStatus(convId)
      const result = response.data
      
      if (result.status === 'complete' && result.response) {
        // Found a pending result - add it to messages
        console.log('📥 Retrieved pending task result')
        const newMessage = normalizeMessage(
          result.message || { role: 'assistant', content: result.response }
        )
        newMessage.toolHistory = result.events?.filter(e => e.event === 'tool_result').map((e, i) => ({
            tool: e.data?.tool || `Tool ${i+1}`,
            step: e.data?.step || i+1,
            status: e.data?.success ? 'success' : 'error'
          })) || newMessage.toolHistory || []
        setMessages(prev => {
          const last = prev[prev.length - 1]
          if (last?.role === 'assistant' && last.content === newMessage.content) return prev
          return [...prev, newMessage]
        })
        return
      } else if (result.status === 'running') {
        // Task is still running - show loading state and poll
        console.log('⏳ Task still running, polling...')
        setLoading(true)
        setAgentProgress({ status: 'running', message: t('chat.taskResumed') || 'Resuming task...' })
        
        const pollInterval = setInterval(async () => {
          try {
            const pollRes = await getTaskStatus(convId)
            if (pollRes.data.status === 'complete') {
              clearInterval(pollInterval)
              setLoading(false)
              setAgentProgress(null)
              const newMessage = normalizeMessage(
                pollRes.data.message || { role: 'assistant', content: pollRes.data.response }
              )
              setMessages(prev => {
                const last = prev[prev.length - 1]
                if (last?.role === 'assistant' && last.content === newMessage.content) return prev
                return [...prev, newMessage]
              })
            } else if (pollRes.data.status === 'error') {
              clearInterval(pollInterval)
              setLoading(false)
              setAgentProgress(null)
              setMessages(prev => [...prev, { 
                role: 'assistant', 
                content: `❌ Error: ${pollRes.data.error}` 
              }])
            } else if (pollRes.data.status === 'none') {
              clearInterval(pollInterval)
              setLoading(false)
              setAgentProgress(null)
            }
          } catch (e) {
            clearInterval(pollInterval)
            setLoading(false)
            setAgentProgress(null)
          }
        }, 2000)
        return
      }
      
      // No pending result, try to sync from backend conversation
      try {
        const convResponse = await getConversation(convId)
        if (convResponse.data && convResponse.data.messages) {
          const backendMessages = convResponse.data.messages
          if (backendMessages.length) {
            console.log('📥 Syncing messages from backend:', backendMessages.length)
            const mergedMessages = backendMessages.map((m, idx) => {
              const localMsg = currentMessages[idx]
              const normalized = normalizeMessage(m)
              return { ...normalized, toolHistory: localMsg?.toolHistory || normalized.toolHistory || [] }
            })
            setMessages(mergedMessages)
          }
        }
      } catch (e) {
        console.log('Backend conversation not found, using localStorage')
      }
    } catch (e) {
      console.warn('Failed to check pending task:', e)
    }
  }

  // Check for pending task results when conversation changes (not on initial mount)
  useEffect(() => {
    // Skip initial mount - handled by the mount useEffect
    if (isLoadingFromStorage.current) return
    
    // Skip if no conversation or already loading
    if (!conversationId || loading) return
    
    // Check for pending tasks when conversation changes
    checkPendingTaskForConversation(conversationId, messages)
  }, [conversationId])

  // Update welcome message on language change
  useEffect(() => {
    if (messages.length === 1 && messages[0].role === 'assistant' && currentConvIndex === -1) {
      setMessages([{
        role: 'assistant',
        content: t('chat.welcome')
      }])
    }
  }, [i18n.language, t])

  // Auto-save current conversation immediately when messages change
  useEffect(() => {
    // Skip saving during initial load from storage
    if (isLoadingFromStorage.current) {
      return
    }
    
    // Save whenever we have more than the welcome message
    if (messages.length > 1) {
      // Save to current conversation slot
      if (currentConvIndex >= 0) {
        const updated = [...conversations]
        updated[currentConvIndex] = {
          ...updated[currentConvIndex],
          messages,
          conversationId,
          updatedAt: new Date().toISOString()
        }
        setConversations(updated)
        saveConversations(storageKeys, updated)
        console.log('💾 Saved conversation:', currentConvIndex, 'with', messages.length, 'messages')
      } else {
        // Create new conversation entry if needed
        const existingConv = conversations.find(c => c.conversationId === conversationId)
        if (!existingConv && conversationId) {
          const newConv = {
            id: Date.now().toString(),
            title: messages.find(m => m.role === 'user')?.content?.slice(0, 40) || 'New Chat',
            messages,
            conversationId,
            createdAt: new Date().toISOString(),
            updatedAt: new Date().toISOString()
          }
          const updated = [newConv, ...conversations]
          setConversations(updated)
          saveConversations(storageKeys, updated)
          setCurrentConvIndex(0)
          localStorage.setItem(storageKeys.CURRENT_CONV, '0')
          console.log('💾 Created new conversation with', messages.length, 'messages')
        }
      }
    }
  }, [messages, conversationId])

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }

  useEffect(() => {
    if (isInitialMount.current) {
      isInitialMount.current = false
      return
    }
    if (messages.length > 1) {
      scrollToBottom()
    }
  }, [messages])

  // File handling
  const handleFileSelect = async (file) => {
    if (!file) return
    
    const validTypes = ['text/csv', 'text/tab-separated-values', 'text/plain', 'application/json', '.csv', '.tsv', '.txt', '.json', '.jsonl', '.smi', '.sdf']
    const ext = '.' + file.name.split('.').pop().toLowerCase()
    
    if (!validTypes.some(t => file.type === t || ext === t)) {
      setFileError('Supported formats: CSV, TSV, TXT, SMI, JSON, JSONL, and SDF')
      return
    }
    
    try {
      setUploadingFile(true)
      setFileError(null)
      if (uploadedFile?.id) {
        await deleteAgentAttachment(uploadedFile.id).catch(() => null)
      }
      const response = await uploadAgentAttachment(file)
      setUploadedFile(response.data.attachment)
    } catch (e) {
      console.error('Failed to upload file:', e)
      setUploadedFile(null)
      setFileError(e.response?.data?.detail || 'Failed to upload file')
    } finally {
      setUploadingFile(false)
      if (fileInputRef.current) fileInputRef.current.value = ''
    }
  }

  const handleDragOver = (e) => {
    e.preventDefault()
    setIsDragging(true)
  }

  const handleDragLeave = (e) => {
    e.preventDefault()
    setIsDragging(false)
  }

  const handleDrop = (e) => {
    e.preventDefault()
    setIsDragging(false)
    const file = e.dataTransfer.files[0]
    if (file) handleFileSelect(file)
  }

  const clearFile = (deleteRemote = true) => {
    const attachmentId = uploadedFile?.id
    setUploadedFile(null)
    setFileError(null)
    if (fileInputRef.current) fileInputRef.current.value = ''
    if (deleteRemote && attachmentId) deleteAgentAttachment(attachmentId).catch(() => null)
  }

  // Create new conversation
  const createNewConversation = () => {
    // Save current if has messages
    if (messages.length > 1 && currentConvIndex === -1) {
      const newConv = {
        id: Date.now().toString(),
        title: getConversationTitle(messages),
        messages,
        conversationId,
        createdAt: new Date().toISOString(),
        updatedAt: new Date().toISOString()
      }
      const updated = [newConv, ...conversations]
      setConversations(updated)
      saveConversations(storageKeys, updated)
    }
    
    // Reset to new conversation
    setCurrentConvIndex(-1)
    setConversationId(null)
    setMessages([{
      role: 'assistant',
      content: t('chat.welcome')
    }])
    clearFile()
    localStorage.removeItem(storageKeys.CURRENT_CONV)
  }

  const getConversationTitle = (msgs) => {
    const userMsg = msgs.find(m => m.role === 'user')
    if (userMsg) {
      return userMsg.content.slice(0, 40) + (userMsg.content.length > 40 ? '...' : '')
    }
    return 'New Conversation'
  }

  const loadConversation = (index) => {
    const conv = conversations[index]
    if (conv) {
      isLoadingFromStorage.current = true  // Prevent save during load
      setCurrentConvIndex(index)
      setMessages(conv.messages)
      setConversationId(conv.conversationId)
      localStorage.setItem(storageKeys.CURRENT_CONV, index.toString())
      setShowHistory(false)
      console.log('📥 Loaded conversation:', index, 'with', conv.messages.length, 'messages')
      // Allow saving after state is settled
      setTimeout(() => {
        isLoadingFromStorage.current = false
      }, 100)
    }
  }

  const deleteConversation = (index, e) => {
    e.stopPropagation()
    const updated = conversations.filter((_, i) => i !== index)
    setConversations(updated)
    saveConversations(storageKeys, updated)
    
    if (currentConvIndex === index) {
      createNewConversation()
    } else if (currentConvIndex > index) {
      setCurrentConvIndex(currentConvIndex - 1)
    }
  }

  const handleSubmit = async (e) => {
    e.preventDefault()
    if (!input.trim() || loading) return

    const attachment = uploadedFile
    let userMessage = input.trim()
    if (attachment) {
      userMessage += `\n\n**Attached dataset:** ${attachment.filename} (${(attachment.size / 1024).toFixed(1)} KB)`
    }
    const clientMessageId = newClientMessageId()
    const requestOptions = {
      skill: agentSkill,
      attachmentIds: attachment ? [attachment.id] : [],
      clientMessageId,
    }
    
    const originalInput = input.trim()
    setInput('')
    
    // If this is a new conversation, save it first
    if (currentConvIndex === -1 && messages.length <= 1) {
      const newConv = {
        id: Date.now().toString(),
        title: originalInput.slice(0, 40) + (originalInput.length > 40 ? '...' : ''),
        messages: [...messages, { role: 'user', content: userMessage }],
        conversationId: null,
        createdAt: new Date().toISOString(),
        updatedAt: new Date().toISOString()
      }
      const updated = [newConv, ...conversations]
      setConversations(updated)
      saveConversations(storageKeys, updated)
      setCurrentConvIndex(0)
      localStorage.setItem(storageKeys.CURRENT_CONV, '0')
    }
    
    setMessages(prev => [...prev, { role: 'user', content: userMessage }])
    setLoading(true)
    setAgentProgress(null)
    setToolHistory([])
    setThinkingHistory([])  // Reset thinking history
    clearFile(false)

    // Track tool start times
    const toolStartTimes = {}
    
    // Reset tool history ref
    toolHistoryRef.current = []

    try {
      const messageToSend = originalInput
      
      let activeConversationId = conversationId
      // Try streaming first, fallback to regular
      try {
        const result = await chatWithAgentStream(messageToSend, conversationId, agentMode, (event) => {
          // Handle progress events
          if (event.event === 'started' && event.data?.conversation_id) {
            activeConversationId = event.data.conversation_id
            setConversationId(activeConversationId)
          } else if (event.event === 'thinking') {
            setAgentProgress({ status: 'thinking', message: event.data.message })
            // Add to thinking history (avoid duplicates)
            setThinkingHistory(prev => {
              const msg = event.data.message
              if (msg && !prev.includes(msg)) {
                return [...prev, msg]
              }
              return prev
            })
          } else if (event.event === 'tool_call') {
            // Record start time for this tool
            toolStartTimes[event.data.step] = Date.now()
            setAgentProgress({ 
              status: 'tool', 
              tool: event.data.tool, 
              step: event.data.step,
              message: event.data.message 
            })
            // Add to history with pending status
            const newTool = {
              tool: event.data.tool,
              step: event.data.step,
              status: 'running',
              startTime: Date.now()
            }
            toolHistoryRef.current = [...toolHistoryRef.current, newTool]
            setToolHistory(prev => [...prev, newTool])
          } else if (event.event === 'tool_result') {
            // Calculate duration
            const startTime = toolStartTimes[event.data.step] || Date.now()
            const duration = ((Date.now() - startTime) / 1000).toFixed(1)
            // Update the tool in history with result
            toolHistoryRef.current = toolHistoryRef.current.map(t => 
              t.step === event.data.step 
                ? { ...t, status: event.data.success ? 'success' : 'error', duration }
                : t
            )
            setToolHistory(prev => prev.map(t => 
              t.step === event.data.step 
                ? { ...t, status: event.data.success ? 'success' : 'error', duration }
                : t
            ))
          } else if (event.event === 'tool_progress') {
            setAgentProgress(prev => ({
              ...prev,
              message: event.data.message,
              status: event.data.status
            }))
          }
        }, requestOptions)
        
        if (result.conversation_id) {
          setConversationId(result.conversation_id)
        }
        
        // Use ref to get the latest tool history (state might be stale)
        const finalToolHistory = [...toolHistoryRef.current]
        
        const assistantContent = result.response || 'I apologize, but I encountered an issue processing your request.'
        const structuredMessage = normalizeMessage(
          result.message || { role: 'assistant', content: assistantContent }
        )
        const assistantMessage = {
          ...structuredMessage,
          toolHistory: finalToolHistory.length
            ? finalToolHistory
            : (structuredMessage.tool_trace || []).map((tool, index) => ({
                tool: tool.tool || tool.name,
                step: tool.step || index + 1,
                status: tool.success === false ? 'error' : 'success',
                duration: tool.duration,
              })),
        }
        setMessages(prev => {
          const last = prev[prev.length - 1]
          if (assistantMessage.id && prev.some((message) => message.id === assistantMessage.id)) return prev
          if (last?.role === 'assistant' && last.content === assistantMessage.content) return prev
          return [...prev, assistantMessage]
        })
      } catch (streamError) {
        console.warn('Streaming failed, falling back to regular request:', streamError)
        
        // Fallback to regular request
        const response = await chatWithAgent(messageToSend, activeConversationId, agentMode, requestOptions)
        const data = response.data
        
        if (data.conversation_id) {
          setConversationId(data.conversation_id)
        }
        
        const assistantMessage = normalizeMessage(
          typeof data.message === 'object'
            ? data.message
            : { role: 'assistant', content: data.response || data.message || 'I apologize, but I encountered an issue processing your request.' }
        )
        setMessages(prev => {
          if (assistantMessage.id && prev.some((message) => message.id === assistantMessage.id)) return prev
          return [...prev, assistantMessage]
        })
      }
    } catch (error) {
      console.error('Chat error:', error)
      setMessages(prev => [...prev, { 
        role: 'assistant', 
        content: '❌ Sorry, I encountered an error. Please try again or check if the backend server is running.'
      }])
    } finally {
      setLoading(false)
      setAgentProgress(null)
      inputRef.current?.focus()
    }
  }

  const handleGenerateReport = async () => {
    if (!conversationId || generatingReport) return
    
    setGeneratingReport(true)
    try {
      const response = await generateReport(conversationId)
      setMessages(prev => [...prev, { 
        role: 'assistant', 
        content: `📄 **Research Report Generated**\n\n${response.data.report || 'Report generated successfully.'}`
      }])
    } catch (error) {
      console.error('Report error:', error)
      setMessages(prev => [...prev, { 
        role: 'assistant', 
        content: '❌ Failed to generate report. Please try again.'
      }])
    } finally {
      setGeneratingReport(false)
    }
  }
  
  // Use a preset template
  const useTemplate = (template) => {
    setInput(template.prompt)
    setShowTemplates(false)
    inputRef.current?.focus()
  }
  
  // Download results as CSV (for any markdown table)
  const downloadResultsAsCSV = (content) => {
    try {
      // Split content into lines
      const lines = content.split('\n')
      
      // Find all table rows (lines starting and ending with |)
      const tableLines = lines.filter(line => {
        const trimmed = line.trim()
        return trimmed.startsWith('|') && trimmed.endsWith('|')
      })
      
      if (tableLines.length < 2) {
        console.warn('No valid table found in content')
        alert('No table data found to download')
        return
      }
      
      // Parse table
      const parseRow = (row) => {
        return row
          .split('|')
          .slice(1, -1)  // Remove first and last empty elements
          .map(cell => cell.trim().replace(/`/g, '').replace(/\*\*/g, ''))
      }
      
      // Get headers from first row
      const headers = parseRow(tableLines[0])
      
      // Check if second row is separator (contains ---)
      const startIdx = tableLines[1].includes('---') ? 2 : 1
      
      // Parse data rows
      const rows = []
      for (let i = startIdx; i < tableLines.length; i++) {
        const cells = parseRow(tableLines[i])
        // Skip separator rows
        if (cells.some(c => c.includes('---'))) continue
        // Skip if all cells are empty
        if (cells.every(c => !c)) continue
        rows.push(cells)
      }
      
      if (rows.length === 0) {
        console.warn('No data rows found in table')
        alert('No data found to download')
        return
      }
      
      // Build CSV content
      const escapeCsvCell = (cell) => {
        if (cell.includes(',') || cell.includes('"') || cell.includes('\n')) {
          return `"${cell.replace(/"/g, '""')}"`
        }
        return cell
      }
      
      let csvContent = headers.map(escapeCsvCell).join(',') + '\n'
      rows.forEach(row => {
        csvContent += row.map(escapeCsvCell).join(',') + '\n'
      })
      
      // Download
      const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' })
      const url = URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      a.download = `agent_results_${Date.now()}.csv`
      document.body.appendChild(a)
      a.click()
      document.body.removeChild(a)
      URL.revokeObjectURL(url)
      
      console.log(`Downloaded ${rows.length} rows`)
    } catch (err) {
      console.error('Error downloading CSV:', err)
      alert('Failed to download CSV. Please try copying the content instead.')
    }
  }

  const [copyFailed, setCopyFailed] = useState(null)

  const handleCopy = async (content, index) => {
    try {
      // First try the modern clipboard API
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(content)
        setCopiedIndex(index)
        setCopyFailed(null)
        setTimeout(() => setCopiedIndex(null), 2000)
        return
      }
    } catch (err) {
      console.warn('Clipboard API failed, trying fallback:', err)
    }
    
    // Fallback for browsers that don't support clipboard API or when it fails
    try {
      const textArea = document.createElement('textarea')
      textArea.value = content
      textArea.style.cssText = 'position:fixed;left:-999999px;top:-999999px;'
      document.body.appendChild(textArea)
      textArea.focus()
      textArea.select()
      
      const success = document.execCommand('copy')
      document.body.removeChild(textArea)
      
      if (success) {
        setCopiedIndex(index)
        setCopyFailed(null)
        setTimeout(() => setCopiedIndex(null), 2000)
      } else {
        throw new Error('execCommand returned false')
      }
    } catch (e) {
      console.error('Copy failed:', e)
      setCopyFailed(index)
      setTimeout(() => setCopyFailed(null), 3000)
    }
  }


  const downloadArtifact = async (artifact) => {
    try {
      const response = await getResultBlob(artifact.download_url)
      const blobUrl = URL.createObjectURL(response.data)
      const anchor = document.createElement('a')
      anchor.href = blobUrl
      anchor.download = artifact.name || 'drugminer-result'
      document.body.appendChild(anchor)
      anchor.click()
      document.body.removeChild(anchor)
      URL.revokeObjectURL(blobUrl)
    } catch (error) {
      console.error('Artifact download failed:', error)
      alert('The result could not be downloaded. It may have expired.')
    }
  }
  const handleClearChat = () => {
    createNewConversation()
  }

  const getExamplePrompts = () => [
    t('chat.examples.validate'),
    t('chat.examples.predict'),
    t('chat.examples.search'),
    t('chat.examples.generate')
  ]

  // Quick action buttons for Agent capabilities
  const quickActions = [
    { icon: Zap, label: 'Validate SMILES', action: () => setInput('Validate the molecule: ') },
    { icon: Brain, label: 'Predict Properties', action: () => setInput('Predict the properties of: ') },
    { icon: Wand2, label: 'Generate Molecules', action: () => setInput('Generate 5 molecules similar to: ') },
  ]

  const campaignQuery = new URLSearchParams({
    new: '1',
    objective: messages.filter((message) => message.role === 'user').at(-1)?.content || input || '',
    ...(conversationId ? { conversation: conversationId } : {}),
  }).toString()

  return (
    <div className="min-h-screen bg-gray-50 flex">
      {/* History Sidebar */}
      <AnimatePresence>
        {showHistory && (
          <motion.div
            initial={{ width: 0, opacity: 0 }}
            animate={{ width: 280, opacity: 1 }}
            exit={{ width: 0, opacity: 0 }}
            className="bg-white border-r border-gray-200 flex flex-col overflow-hidden"
          >
            <div className="p-4 border-b border-gray-200 flex items-center justify-between">
              <h3 className="font-semibold text-gray-900 flex items-center">
                <History className="w-4 h-4 mr-2" />
                History
              </h3>
              <button
                onClick={createNewConversation}
                className="p-1.5 rounded-lg bg-primary-50 text-primary-600 hover:bg-primary-100"
                title="New conversation"
              >
                <Plus className="w-4 h-4" />
              </button>
            </div>
            <div className="flex-1 overflow-y-auto p-2">
              {conversations.length === 0 ? (
                <p className="text-sm text-gray-400 text-center py-4">No conversations yet</p>
              ) : (
                conversations.map((conv, idx) => (
                  <div
                    key={conv.id}
                    onClick={() => loadConversation(idx)}
                    className={cn(
                      "p-3 rounded-lg cursor-pointer mb-1 group flex items-start justify-between",
                      currentConvIndex === idx
                        ? "bg-primary-50 border border-primary-200"
                        : "hover:bg-gray-50"
                    )}
                  >
                    <div className="flex-1 min-w-0">
                      <div className="flex items-center">
                        <MessageSquare className="w-3.5 h-3.5 text-gray-400 mr-2 flex-shrink-0" />
                        <p className="text-sm font-medium text-gray-700 truncate">{conv.title}</p>
                      </div>
                      <p className="text-xs text-gray-400 mt-1">
                        {new Date(conv.updatedAt).toLocaleDateString()}
                      </p>
                    </div>
                    <button
                      onClick={(e) => deleteConversation(idx, e)}
                      className="p-1 rounded opacity-0 group-hover:opacity-100 hover:bg-red-100 text-gray-400 hover:text-red-500"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                ))
              )}
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Main Chat Area */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Header */}
        <div className="bg-white border-b border-gray-200 px-4 py-3">
          <div className="max-w-4xl mx-auto flex items-center justify-between">
            <div className="flex items-center space-x-3">
              <button
                onClick={() => setShowHistory(!showHistory)}
                className="p-2 rounded-lg text-gray-500 hover:text-gray-700 hover:bg-gray-100"
              >
                {showHistory ? <ChevronLeft className="w-5 h-5" /> : <History className="w-5 h-5" />}
              </button>
              <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-primary-500 via-purple-500 to-pink-500 flex items-center justify-center shadow-lg shadow-primary-500/25">
                <Bot className="w-5 h-5 text-white" />
              </div>
              <div>
                <h1 className="font-semibold text-gray-900">{t('chat.title')}</h1>
                <p className="text-sm text-gray-500">{t('chat.subtitle')}</p>
              </div>
            </div>
            <div className="flex items-center space-x-2">
              <label className="hidden md:block" title={i18n.language === 'zh' ? 'Agent 工作流' : 'Agent workflow'}>
                <span className="sr-only">Agent workflow</span>
                <select
                  value={agentSkill}
                  onChange={(event) => setAgentSkill(event.target.value)}
                  className="h-10 max-w-40 rounded-lg border border-gray-200 bg-white px-2 text-sm text-gray-700"
                  title={agentSkills.find((skill) => skill.id === agentSkill)?.description}
                >
                  {agentSkills.map((skill) => <option key={skill.id} value={skill.id}>{i18n.language === 'zh' ? skill.label_zh : skill.label}</option>)}
                </select>
              </label>
              {/* Mode Selector */}
              <div className="relative">
                <button
                  onClick={() => setShowModeSelector(!showModeSelector)}
                  className={cn(
                    "flex items-center space-x-2 px-3 py-2 rounded-lg text-sm font-medium transition-colors border",
                    agentMode === 'fast' && "border-green-200 bg-green-50 text-green-700",
                    agentMode === 'deep' && "border-purple-200 bg-purple-50 text-purple-700",
                    agentMode === 'hypothesis' && "border-orange-200 bg-orange-50 text-orange-700"
                  )}
                >
                  {React.createElement(agentModes[agentMode].icon, { className: "w-4 h-4" })}
                  <span className="hidden sm:inline">{agentModes[agentMode].label}</span>
                  <ChevronDown className="w-4 h-4" />
                </button>
                
                {/* Mode dropdown */}
                <AnimatePresence>
                  {showModeSelector && (
                    <motion.div
                      initial={{ opacity: 0, y: -10 }}
                      animate={{ opacity: 1, y: 0 }}
                      exit={{ opacity: 0, y: -10 }}
                      className="absolute right-0 top-full mt-2 w-72 bg-white rounded-xl shadow-lg border border-gray-200 z-50 overflow-hidden"
                    >
                      {Object.entries(agentModes).map(([key, mode]) => (
                        <button
                          key={key}
                          onClick={() => { setAgentMode(key); setShowModeSelector(false) }}
                          className={cn(
                            "w-full px-4 py-3 flex items-start space-x-3 hover:bg-gray-50 transition-colors text-left",
                            agentMode === key && "bg-gray-50"
                          )}
                        >
                          <mode.icon className={cn("w-5 h-5 mt-0.5", mode.color)} />
                          <div>
                            <p className="font-medium text-gray-900">{mode.label}</p>
                            <p className="text-xs text-gray-500">{mode.description}</p>
                          </div>
                          {agentMode === key && <Check className="w-4 h-4 text-primary-500 ml-auto" />}
                        </button>
                      ))}
                    </motion.div>
                  )}
                </AnimatePresence>
              </div>
              <Link
                to={`/research?${campaignQuery}`}
                className="btn-secondary inline-flex h-10 items-center gap-2 px-3 text-sm"
                title={i18n.language === 'zh' ? '转为研究任务' : 'Create research campaign'}
              >
                <FlaskConical className="h-4 w-4" />
                <span className="hidden xl:inline">{i18n.language === 'zh' ? '研究任务' : 'Campaign'}</span>
              </Link>
              
              <button
                onClick={createNewConversation}
                className="p-2 rounded-lg text-gray-500 hover:text-gray-700 hover:bg-gray-100"
                title="New conversation"
              >
                <Plus className="w-5 h-5" />
              </button>
              <button
                onClick={handleGenerateReport}
                disabled={!conversationId || generatingReport}
                className={cn(
                  "flex items-center space-x-2 px-4 py-2 rounded-lg text-sm font-medium transition-colors",
                  conversationId 
                    ? "bg-primary-50 text-primary-600 hover:bg-primary-100"
                    : "bg-gray-100 text-gray-400 cursor-not-allowed"
                )}
              >
                {generatingReport ? (
                  <Loader2 className="w-4 h-4 animate-spin" />
                ) : (
                  <FileText className="w-4 h-4" />
                )}
                <span className="hidden sm:inline">{t('chat.generateReport')}</span>
              </button>
            </div>
          </div>
        </div>

        {/* Messages */}
        <div 
          className="flex-1 overflow-y-auto"
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
        >
          {/* Drag overlay */}
          {isDragging && (
            <div className="absolute inset-0 bg-primary-500/10 border-2 border-dashed border-primary-500 z-10 flex items-center justify-center">
              <div className="bg-white rounded-xl p-6 shadow-lg flex flex-col items-center">
                <Upload className="w-12 h-12 text-primary-500 mb-3" />
                <p className="text-lg font-medium text-gray-900">Drop file here</p>
                <p className="text-sm text-gray-500">CSV, TXT, JSON, or SMI files</p>
              </div>
            </div>
          )}
          
          <div className="max-w-4xl mx-auto px-4 py-6">
            <AnimatePresence initial={false}>
              {messages.map((message, index) => (
                <motion.div
                  key={index}
                  initial={{ opacity: 0, y: 10 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0 }}
                  className={cn(
                    "mb-6 flex",
                    message.role === 'user' ? 'justify-end' : 'justify-start'
                  )}
                >
                  <div className={cn(
                    "flex space-x-3 max-w-[85%]",
                    message.role === 'user' ? 'flex-row-reverse space-x-reverse' : ''
                  )}>
                    {/* Avatar */}
                    <div className={cn(
                      "w-8 h-8 rounded-lg flex items-center justify-center flex-shrink-0",
                      message.role === 'user' 
                        ? 'bg-primary-500' 
                        : 'bg-gradient-to-br from-primary-500 via-purple-500 to-pink-500'
                    )}>
                      {message.role === 'user' 
                        ? <User className="w-4 h-4 text-white" />
                        : <Sparkles className="w-4 h-4 text-white" />
                      }
                    </div>
                    
                    {/* Message bubble */}
                    <div className={cn(
                      "rounded-2xl px-4 py-3 relative group",
                      message.role === 'user'
                        ? 'bg-primary-500 text-white rounded-tr-sm'
                        : 'bg-white border border-gray-200 shadow-sm rounded-tl-sm'
                    )}>
                      {/* Tool call history for assistant messages - EnzyMind style */}
                      {message.role === 'assistant' && message.toolHistory && message.toolHistory.length > 0 && (
                        <div className="mb-3 pb-3 border-b border-gray-100">
                          <div className="flex flex-wrap gap-2">
                            {message.toolHistory.map((tool, idx) => (
                              <div 
                                key={idx}
                                className={cn(
                                  "inline-flex items-center space-x-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition-all",
                                  tool.status === 'success' 
                                    ? "bg-gradient-to-r from-emerald-50 to-green-50 text-emerald-700 border border-emerald-200/60"
                                    : tool.status === 'error'
                                    ? "bg-gradient-to-r from-red-50 to-rose-50 text-red-700 border border-red-200/60"
                                    : "bg-gray-50 text-gray-600 border border-gray-200"
                                )}
                                title={tool.tool}
                              >
                                <span className="text-gray-400">⚙</span>
                                <span className="font-semibold">Tool #{tool.step}</span>
                                {tool.status === 'success' && <span className="text-emerald-500">✓</span>}
                                {tool.status === 'error' && <span className="text-red-500">✗</span>}
                                {tool.duration && <span className="text-gray-400">{tool.duration}s</span>}
                              </div>
                            ))}
                          </div>
                        </div>
                      )}
                      
                      <div className={cn(
                        "markdown-content prose prose-sm max-w-none break-words overflow-hidden",
                        message.role === 'user' ? 'prose-invert' : '',
                        "[&_pre]:overflow-x-auto [&_pre]:max-w-full",
                        "[&_code]:break-all [&_code]:whitespace-pre-wrap",
                        "[&_p]:break-words [&_p]:overflow-wrap-anywhere",
                        "[&_table]:border-collapse [&_table]:w-full",
                        "[&_th]:border [&_th]:border-gray-300 [&_th]:px-2 [&_th]:py-1 [&_th]:bg-gray-100",
                        "[&_td]:border [&_td]:border-gray-300 [&_td]:px-2 [&_td]:py-1",
                        "[&_td_code]:text-xs [&_td_code]:break-all"
                      )}>
                        <ReactMarkdown remarkPlugins={[remarkGfm]}>{renderableMessage(message)}</ReactMarkdown>
                      </div>
                      
                      {message.role === 'assistant' && message.citations?.length > 0 && (
                        <div className="mt-3 border-t border-gray-100 pt-3 space-y-2">
                          <p className="text-xs font-semibold uppercase text-gray-500">Sources</p>
                          {message.citations.slice(0, 8).map((citation, citationIndex) => (
                            <a
                              key={citation.citation_id || citationIndex}
                              href={citation.url}
                              target="_blank"
                              rel="noreferrer"
                              className="block border-l-2 border-primary-300 pl-3 text-xs text-gray-600 hover:text-primary-700"
                            >
                              <span className="font-medium text-gray-800">{citation.citation_id || 'Literature'}</span>
                              <span className="block line-clamp-2">{citation.title || citation.url}</span>
                            </a>
                          ))}
                        </div>
                      )}

                      {message.role === 'assistant' && message.artifacts?.length > 0 && (
                        <div className="mt-3 border-t border-gray-100 pt-3">
                          <p className="mb-2 text-xs font-semibold uppercase text-gray-500">Results</p>
                          <div className="flex flex-wrap gap-2">
                            {message.artifacts.map((artifact, artifactIndex) => (
                              <button
                                key={artifact.id || artifact.download_url || artifactIndex}
                                type="button"
                                onClick={() => downloadArtifact(artifact)}
                                className="inline-flex max-w-full items-center gap-1.5 rounded border border-gray-200 bg-gray-50 px-2.5 py-1.5 text-xs text-gray-700 hover:border-primary-300 hover:text-primary-700"
                                title={artifact.name || artifact.kind}
                              >
                                <Download className="h-3.5 w-3.5 shrink-0" />
                                <span className="truncate">{artifact.name || artifact.kind || 'Download result'}</span>
                              </button>
                            ))}
                          </div>
                        </div>
                      )}

                      {/* Action buttons */}
                      {message.role === 'assistant' && (
                        <div className="absolute top-2 right-2 flex items-center space-x-1 opacity-0 group-hover:opacity-100 transition-opacity">
                          {/* Download CSV button - show if message contains SMILES-like data */}
                          {message.content && (message.content.includes('SMILES') || /[A-Z][a-z]?\(/.test(message.content)) && (
                            <button
                              onClick={() => downloadResultsAsCSV(message.content, `results_${index}`)}
                              className="p-1 rounded bg-gray-100 hover:bg-gray-200"
                              title="Download as CSV"
                            >
                              <Download className="w-3 h-3 text-gray-500" />
                            </button>
                          )}
                          {/* Copy button */}
                          <button
                            onClick={() => handleCopy(message.content, index)}
                            className={cn(
                              "p-1 rounded transition-colors",
                              copyFailed === index 
                                ? "bg-red-100 hover:bg-red-200" 
                                : "bg-gray-100 hover:bg-gray-200"
                            )}
                            title={copyFailed === index ? "Copy failed - try selecting text manually" : "Copy to clipboard"}
                          >
                            {copiedIndex === index ? (
                              <Check className="w-3 h-3 text-green-500" />
                            ) : copyFailed === index ? (
                              <AlertCircle className="w-3 h-3 text-red-500" />
                            ) : (
                              <Copy className="w-3 h-3 text-gray-500" />
                            )}
                          </button>
                        </div>
                      )}
                    </div>
                  </div>
                </motion.div>
              ))}
            </AnimatePresence>

            {/* Loading indicator with progress - EnzyMind style */}
            {loading && (
              <motion.div
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                className="mb-6 flex justify-start"
              >
                <div className="flex space-x-3 max-w-[85%]">
                  <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-primary-500 via-purple-500 to-pink-500 flex items-center justify-center">
                    <Sparkles className="w-4 h-4 text-white animate-pulse" />
                  </div>
                  <div className="bg-white border border-gray-200 shadow-sm rounded-2xl rounded-tl-sm px-4 py-3 min-w-[320px] max-w-[500px]">
                    {/* Main status with typing animation */}
                    <div className="flex items-center space-x-2 mb-3">
                      <Loader2 className="w-4 h-4 animate-spin text-primary-500" />
                      <span className="text-gray-700 font-medium">
                        {agentProgress?.status === 'tool' 
                          ? `${i18n.language === 'zh' ? '正在执行' : 'Executing'}: ${agentProgress.tool}` 
                          : agentProgress?.message || (i18n.language === 'zh' ? '🤔 Agent 正在思考...' : '🤔 Agent is thinking...')}
                      </span>
                    </div>
                    
                    {/* Thinking history - show agent's reasoning process */}
                    {thinkingHistory.length > 1 && (
                      <div className="mb-3 space-y-1.5 border-l-2 border-purple-200 pl-3">
                        {thinkingHistory.slice(0, -1).map((thought, idx) => (
                          <div key={idx} className="text-xs text-gray-500 flex items-start space-x-1">
                            <span className="text-purple-400 flex-shrink-0">•</span>
                            <span className="line-clamp-2">{thought}</span>
                          </div>
                        ))}
                      </div>
                    )}
                    
                    {/* Tool execution history - compact pills */}
                    {toolHistory.length > 0 && (
                      <div className="flex flex-wrap gap-2">
                        {toolHistory.map((tool, idx) => (
                          <div 
                            key={idx} 
                            className={cn(
                              "inline-flex items-center space-x-1.5 px-2.5 py-1 rounded-lg text-xs font-medium",
                              tool.status === 'success' 
                                ? "bg-emerald-50 text-emerald-700"
                                : tool.status === 'running' 
                                ? "bg-blue-50 text-blue-700 animate-pulse"
                                : "bg-red-50 text-red-700"
                            )}
                          >
                            <span className="opacity-60">⚙</span>
                            <span className="font-semibold">Tool #{tool.step}</span>
                            {tool.status === 'success' && <span className="text-emerald-500">✓</span>}
                            {tool.status === 'running' && <Loader2 className="w-3 h-3 animate-spin" />}
                            {tool.status === 'error' && <span className="text-red-500">✗</span>}
                            {tool.duration && <span className="opacity-60">{tool.duration}s</span>}
                          </div>
                        ))}
                      </div>
                    )}
                    
                    {/* Progress hint for long-running tasks */}
                    {agentProgress?.status === 'tool' && (
                      <div className="mt-3 pt-2 border-t border-gray-100">
                        <div className="flex items-center space-x-2 text-xs text-gray-400">
                          <Activity className="w-3 h-3 text-primary-400" />
                          <span>{agentProgress.message || (i18n.language === 'zh' ? '处理中...' : 'Processing...')}</span>
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              </motion.div>
            )}

            {/* Example prompts and quick actions (shown only when few messages) */}
            {messages.length <= 1 && !loading && (
              <motion.div
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                className="mt-8"
              >
                {/* Mode indicator */}
                <div className="text-center mb-6">
                  <div className="inline-flex items-center space-x-2 px-4 py-2 bg-gray-50 rounded-full border border-gray-200">
                    {React.createElement(agentModes[agentMode].icon, { 
                      className: cn("w-4 h-4", agentModes[agentMode].color) 
                    })}
                    <span className="text-sm text-gray-600">
                      {agentModes[agentMode].label} · {agentModes[agentMode].description}
                    </span>
                  </div>
                </div>

                {/* Quick action buttons */}
                <div className="flex flex-wrap gap-2 mb-6 justify-center">
                  {quickActions.map(({ icon: Icon, label, action }) => (
                    <button
                      key={label}
                      onClick={action}
                      className="flex items-center space-x-2 px-4 py-2 bg-white border border-gray-200 rounded-full hover:border-primary-300 hover:bg-primary-50 transition-colors text-sm text-gray-700"
                    >
                      <Icon className="w-4 h-4 text-primary-500" />
                      <span>{label}</span>
                    </button>
                  ))}
                </div>
                
                {/* Preset Templates Section */}
                <div className="mb-6">
                  <p className="text-sm text-gray-600 mb-4 text-center font-medium">Research Templates</p>
                  <div className="space-y-4">
                    {presetTemplates.map((category) => (
                      <div key={category.category}>
                        <p className="text-xs text-gray-400 mb-2 uppercase tracking-wide">{category.category}</p>
                        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2">
                          {category.templates.map((template) => (
                            <button
                              key={category.category + '-' + template.title}
                              onClick={() => useTemplate(template)}
                              className="text-left px-4 py-3 bg-white border border-gray-200 rounded-xl hover:border-primary-300 hover:shadow-md transition-all text-sm group"
                            >
                              <div className="flex items-start space-x-3">
                                <div className="w-8 h-8 rounded-lg bg-primary-50 flex items-center justify-center flex-shrink-0 group-hover:bg-primary-100 transition-colors">
                                  <Lightbulb className="w-4 h-4 text-primary-500" />
                                </div>
                                <div className="min-w-0">
                                  <p className="font-medium text-gray-900 truncate">{template.title}</p>
                                  <p className="text-xs text-gray-500 line-clamp-2">{template.description}</p>
                                </div>
                              </div>
                            </button>
                          ))}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="border-t border-gray-100 pt-4">
                  <p className="text-sm text-gray-500 mb-3 text-center">{t('chat.examples.title')}:</p>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                    {getExamplePrompts().map((prompt) => (
                      <button
                        key={prompt}
                        onClick={() => setInput(prompt)}
                        className="text-left px-4 py-3 bg-white border border-gray-200 rounded-xl hover:border-primary-300 hover:bg-primary-50 transition-colors text-sm text-gray-700"
                      >
                        {prompt}
                      </button>
                    ))}
                  </div>
                </div>
              </motion.div>
            )}

            <div ref={messagesEndRef} />
          </div>
        </div>

        {/* Uploaded file indicator */}
        {uploadingFile && (
          <div className="border-t border-blue-200 bg-blue-50 px-4 py-2 text-center text-sm text-blue-700"><Loader2 className="mr-2 inline h-4 w-4 animate-spin" />Uploading dataset...</div>
        )}
        {fileError && (
          <div className="border-t border-red-200 bg-red-50 px-4 py-2 text-center text-sm text-red-700">{fileError}</div>
        )}
        {uploadedFile && (
          <div className="bg-primary-50 border-t border-primary-200 px-4 py-2">
            <div className="max-w-4xl mx-auto flex items-center justify-between">
              <div className="flex items-center space-x-2">
                <FileUp className="w-4 h-4 text-primary-600" />
                <span className="text-sm text-primary-700 font-medium">{uploadedFile.filename}</span>
                <span className="text-xs text-primary-500">({(uploadedFile.size / 1024).toFixed(1)} KB)</span>
              </div>
              <button onClick={clearFile} className="p-1 rounded hover:bg-primary-100">
                <X className="w-4 h-4 text-primary-600" />
              </button>
            </div>
          </div>
        )}

        {/* Input area */}
        <div className="bg-white border-t border-gray-200 px-4 py-4">
          <form onSubmit={handleSubmit} className="max-w-4xl mx-auto">
            <div className="flex space-x-3">
              {/* File upload button */}
              <input
                ref={fileInputRef}
                type="file"
                accept=".csv,.tsv,.txt,.json,.jsonl,.smi,.sdf"
                onChange={(e) => handleFileSelect(e.target.files[0])}
                className="hidden"
              />
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="p-3 rounded-lg text-gray-500 hover:text-primary-600 hover:bg-primary-50 transition-colors"
                title="Upload dataset"
              >
                <Upload className="w-5 h-5" />
              </button>
              
              <input
                ref={inputRef}
                type="text"
                value={input}
                onChange={(e) => setInput(e.target.value)}
                placeholder={uploadedFile ? `Ask about ${uploadedFile.filename}...` : "Ask me anything about drug discovery..."}
                className="input-field flex-1"
                disabled={loading}
              />
              <button
                type="submit"
                disabled={!input.trim() || loading}
                className={cn(
                  "px-6 py-3 rounded-lg font-medium transition-all flex items-center space-x-2",
                  input.trim() && !loading
                    ? "bg-primary-500 text-white hover:bg-primary-600 shadow-lg shadow-primary-500/25"
                    : "bg-gray-200 text-gray-400 cursor-not-allowed"
                )}
              >
                {loading ? (
                  <Loader2 className="w-5 h-5 animate-spin" />
                ) : (
                  <Send className="w-5 h-5" />
                )}
              </button>
            </div>
            <p className="text-xs text-gray-400 mt-2 text-center">
              🧬 DrugMiner Agent: Molecule validation, property prediction, similarity search, and generation. Drag & drop files to analyze.
            </p>
          </form>
        </div>
      </div>
    </div>
  )
}
