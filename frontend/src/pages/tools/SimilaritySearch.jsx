import { useState, useEffect } from 'react'
import { motion } from 'framer-motion'
import { Search, Loader2, ArrowLeft, Copy, Download, Database, Fingerprint, Brain, Mail, Pencil, RotateCcw, Clock, ExternalLink, Play, History } from 'lucide-react'
import { Link } from 'react-router-dom'
import { useTranslation } from 'react-i18next'
import { similaritySearch, sendJobNotification, getJob } from '../../lib/api'
import { cn } from '../../lib/utils'
import api from '../../lib/api'
import { DrawMoleculeButton } from '../../components/MoleculeDrawer'

// Storage key for persisting results
const STORAGE_KEY = 'drugminer_similarity_search'
const EXPIRY_HOURS = 48

const searchMethods = [
  { 
    id: 'fingerprint', 
    nameKey: 'similarity.methods.fingerprint.name',
    descKey: 'similarity.methods.fingerprint.description',
    icon: Fingerprint,
    multiInput: false,
  },
  { 
    id: 'ouroboros', 
    nameKey: 'similarity.methods.ouroboros.name',
    descKey: 'similarity.methods.ouroboros.description',
    icon: Brain,
    multiInput: false,
  },
  { 
    id: 'pharmprofile', 
    nameKey: 'similarity.methods.pharmprofile.name',
    descKey: 'similarity.methods.pharmprofile.description',
    icon: Brain,
    multiInput: true,
  },
]

const fingerprintTypes = [
  { id: 'morgan', nameKey: 'similarity.fingerprints.morgan.name', descKey: 'similarity.fingerprints.morgan.description' },
  { id: 'rdkit', nameKey: 'similarity.fingerprints.rdkit.name', descKey: 'similarity.fingerprints.rdkit.description' },
  { id: 'maccs', nameKey: 'similarity.fingerprints.maccs.name', descKey: 'similarity.fingerprints.maccs.description' },
]

export default function SimilaritySearch() {
  const { t } = useTranslation()
  const [smiles, setSmiles] = useState('')
  const [method, setMethod] = useState('fingerprint')
  const [library, setLibrary] = useState('MolGlueDB')
  const [libraries, setLibraries] = useState(['MolGlueDB', 'diversity_smiles', 'macrocycles_smiles'])
  const [fingerprintType, setFingerprintType] = useState('morgan')
  const [topK, setTopK] = useState(20)
  const [loading, setLoading] = useState(false)
  const [results, setResults] = useState(null)
  const [error, setError] = useState(null)
  
  // Email notification states
  const [emailNotify, setEmailNotify] = useState(false)
  const [notificationEmail, setNotificationEmail] = useState('')
  
  // Task tracking states - support multiple job ids
  const [currentJobId, setCurrentJobId] = useState(null)
  const [jobHistory, setJobHistory] = useState([]) // Array of { jobId, createdAt, expiresAt, description }
  const [resultExpiry, setResultExpiry] = useState(null)
  const [loadingHistory, setLoadingHistory] = useState(false)

  // Function to load results from a historical job
  const loadHistoricalJob = async (jobId) => {
    setLoadingHistory(true)
    setError(null)
    try {
      const response = await getJob(jobId)
      // Check if response and data exist
      if (!response?.data) {
        setError(t('taskInfo.loadError') || 'No response from server')
        return
      }
      const job = response.data
      // Check job status
      if (job.status === 'error' || job.error) {
        setError(job.error || t('taskInfo.loadError') || 'Job failed')
        return
      }
      if (job.result && (job.result.results || job.result.hits)) {
        setResults(job.result)
        setCurrentJobId(jobId)
        // Safely parse expiry date
        if (job.result.expires_at) {
          const expiryDate = new Date(job.result.expires_at)
          if (!isNaN(expiryDate.getTime())) {
            setResultExpiry(expiryDate.getTime())
          }
        }
        console.log('📦 Loaded historical job results:', jobId)
      } else {
        setError(t('taskInfo.noResults') || 'No results found for this task')
      }
    } catch (err) {
      console.error('Failed to load historical job:', err)
      setError(err.response?.data?.detail || err.message || t('taskInfo.loadError') || 'Failed to load task results')
    } finally {
      setLoadingHistory(false)
    }
  }

  // Load saved results on mount
  useEffect(() => {
    try {
      const saved = localStorage.getItem(STORAGE_KEY)
      if (saved) {
        const parsed = JSON.parse(saved)
        // Check if not expired
        if (parsed._timestamp && Date.now() - parsed._timestamp < EXPIRY_HOURS * 3600 * 1000) {
          console.log('📦 Restored similarity search results')
          if (parsed.results) setResults(parsed.results)
          if (parsed.smiles) setSmiles(parsed.smiles)
          if (parsed.method) setMethod(parsed.method)
          if (parsed.jobId) setCurrentJobId(parsed.jobId)
          if (parsed.jobHistory) {
            // Filter out expired jobs
            const now = Date.now()
            const validJobs = parsed.jobHistory.filter(job => job.expiresAt > now)
            setJobHistory(validJobs)
          }
          if (parsed.library) setLibrary(parsed.library)
          if (parsed._expiry) setResultExpiry(parsed._expiry)
        } else {
          // Clean up expired data
          localStorage.removeItem(STORAGE_KEY)
        }
      }
    } catch (e) {
      console.warn('Failed to load saved state:', e)
    }
  }, [])

  // Save results whenever they change
  useEffect(() => {
    if (results) {
      try {
        // Use backend-provided expires_at if available, otherwise calculate from now
        const backendExpiry = results.expires_at ? new Date(results.expires_at).getTime() : null
        const expiry = backendExpiry || (Date.now() + EXPIRY_HOURS * 3600 * 1000)
        setResultExpiry(expiry)
        localStorage.setItem(STORAGE_KEY, JSON.stringify({
          results,
          smiles,
          method,
          library,
          jobId: currentJobId,
          jobHistory,
          _timestamp: Date.now(),
          _expiry: expiry
        }))
      } catch (e) {
        console.warn('Failed to save state:', e)
      }
    }
  }, [results, currentJobId, jobHistory])

  // Clear saved state
  const handleClearResults = () => {
    setResults(null)
    setError(null)
    setResultExpiry(null)
    setCurrentJobId(null)
    // Keep job history, just clear current results
    localStorage.removeItem(STORAGE_KEY)
  }

  // Fetch available libraries on mount
  useEffect(() => {
    api.get('/screening/libraries')
      .then(res => {
        if (res.data.libraries && res.data.libraries.length > 0) {
          setLibraries(res.data.libraries)
        }
      })
      .catch(() => {})
  }, [])

  const currentMethod = searchMethods.find(m => m.id === method)

  const handleSearch = async (e) => {
    e.preventDefault()
    if (!smiles.trim()) return

    setLoading(true)
    setError(null)
    setResults(null)

    try {
      // For PharmProfiler, parse multiple SMILES
      let querySmiles = smiles.trim()
      if (method === 'pharmprofile') {
        // Split by newlines or commas, filter empty
        const smilesList = smiles.split(/[\n,]/).map(s => s.trim()).filter(s => s.length > 0)
        querySmiles = smilesList  // Pass as array
      }
      const response = await similaritySearch(querySmiles, method, library, topK, fingerprintType)
      setResults(response.data)
      
      // Extract and save job_id for result lookup
      const jobId = response.data?.job_id
      if (jobId) {
        setCurrentJobId(jobId)
        
        // Add to job history
        const expiresAt = response.data?.expires_at 
          ? new Date(response.data.expires_at).getTime() 
          : Date.now() + EXPIRY_HOURS * 3600 * 1000
        const newJob = {
          jobId,
          createdAt: Date.now(),
          expiresAt,
          description: `${method} search in ${library}`
        }
        setJobHistory(prev => {
          // Filter out expired jobs and limit to 10
          const now = Date.now()
          const validJobs = prev.filter(j => j.expiresAt > now && j.jobId !== jobId)
          return [newJob, ...validJobs].slice(0, 10)
        })
        
        console.log('📋 Task submitted with Job ID:', jobId)
      }
      
      // Send email notification if enabled - only if we have actual results
      if (emailNotify && notificationEmail && response.data) {
        try {
          const resultsData = response.data.results || response.data.hits || []
          
          // Only send email if search was successful and has results
          const hasResults = resultsData.length > 0
          const isSuccess = response.data.status !== 'error' && hasResults
          
          // Prepare task details for the email template
          const taskDetails = {
            query_smiles: smiles,
            method: method,
            library: library,
            top_k: topK,
            num_results: resultsData.length
          }
          
          // Only add fingerprint_type for fingerprint method
          if (method === 'fingerprint') {
            taskDetails.fingerprint_type = fingerprintType
          } else if (method === 'ouroboros') {
            taskDetails.embedding_type = 'Ouroboros Neural Embedding'
          } else if (method === 'pharmprofile') {
            taskDetails.method_type = 'PharmProfiler'
          }
          
          // Format results for CSV
          const formattedResults = resultsData.map((r, i) => ({
            rank: i + 1,
            smiles: r.smiles,
            name: r.name || '',
            similarity: (r.similarity || r.score || 0).toFixed(4)
          }))
          
          // Set task status based on results
          taskDetails.task_status = isSuccess ? 'completed' : 'failed'
          if (!hasResults) {
            taskDetails.error = response.data.error || 'No results found'
          }
          
          await sendJobNotification(
            notificationEmail,
            'Similarity Search',
            taskDetails,
            formattedResults,
            hasResults  // only include CSV if we have results
          )
        } catch (emailErr) {
          console.error('Failed to send email:', emailErr)
        }
      }
    } catch (err) {
      setError(err.response?.data?.detail || err.response?.data?.error || 'Search failed. Please check your input.')
    } finally {
      setLoading(false)
    }
  }

  // Download results as CSV
  const handleDownloadResults = () => {
    const hits = results?.results || results?.hits
    if (hits && hits.length > 0) {
      const header = 'Rank,SMILES,Name,Similarity'
      const content = hits
        .map((r, i) => `${r.rank || i + 1},"${r.smiles}","${r.name || ''}",${(r.similarity * 100).toFixed(2)}%`)
        .join('\n')
      const blob = new Blob([`${header}\n${content}`], { type: 'text/csv' })
      const url = URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      a.download = `similarity_search_${method}_${library}.csv`
      document.body.appendChild(a)
      a.click()
      document.body.removeChild(a)
      URL.revokeObjectURL(url)
    }
  }

  const exampleSmiles = [
    { name: 'Caffeine', smiles: 'Cn1cnc2c1c(=O)n(c(=O)n2C)C' },
    { name: 'Aspirin', smiles: 'CC(=O)Oc1ccccc1C(=O)O' },
    { name: 'Ibuprofen', smiles: 'CC(C)Cc1ccc(C(C)C(=O)O)cc1' },
    { name: 'Thalidomide', smiles: 'O=C1CCC(N2C(=O)c3ccccc3C2=O)C(=O)N1' },
  ]

  return (
    <div className="bg-mesh min-h-screen py-12">
      <div className="max-w-6xl mx-auto px-4 sm:px-6 lg:px-8">
        {/* Header */}
        <div className="mb-8">
          <Link to="/tools" className="inline-flex items-center text-gray-600 hover:text-gray-900 mb-4 transition-colors">
            <ArrowLeft className="w-4 h-4 mr-2" />
            {t('common.backToTools')}
          </Link>
          <div className="flex items-center justify-between">
            <div className="flex items-center space-x-4">
              <div className="w-14 h-14 rounded-2xl bg-gradient-to-br from-purple-500 to-pink-500 flex items-center justify-center shadow-lg">
                <Search className="w-7 h-7 text-white" />
              </div>
              <div>
                <h1 className="text-3xl font-heading font-bold text-gray-900">{t('similarity.title')}</h1>
                <p className="text-gray-600">{t('similarity.subtitle')}</p>
              </div>
            </div>
            <Link
              to="/about#userguide"
              className="inline-flex items-center space-x-2 px-4 py-2 bg-blue-50 text-blue-600 hover:bg-blue-100 rounded-lg transition-colors text-sm font-medium"
            >
              <Play className="w-4 h-4" />
              <span>{t('common.watchTutorial', 'Watch Tutorial')}</span>
            </Link>
          </div>
        </div>

        {/* Input Form */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          className="card p-6 mb-6"
        >
          <form onSubmit={handleSearch}>
            {/* Query SMILES */}
            <div className="mb-6">
              <div className="flex items-center justify-between mb-2">
                <label className="block text-sm font-medium text-gray-700">
                  {currentMethod?.multiInput ? t('similarity.profileSmiles') : t('similarity.querySmiles')}
                </label>
                <DrawMoleculeButton 
                  onSmilesSelected={(s) => setSmiles(prev => currentMethod?.multiInput ? (prev ? prev + '\n' + s : s) : s)}
                >
                  {t('similarity.drawMolecule', 'Draw Molecule')}
                </DrawMoleculeButton>
              </div>
              <textarea
                value={smiles}
                onChange={(e) => setSmiles(e.target.value)}
                placeholder={currentMethod?.multiInput 
                  ? t('similarity.placeholder.multi')
                  : t('similarity.placeholder.single')
                }
                className="input-field font-mono min-h-[100px]"
                rows={currentMethod?.multiInput ? 5 : 3}
              />
              <div className="mt-2">
                <span className="text-sm text-gray-500">{t('similarity.examples')}:</span>
                <div className="flex flex-wrap gap-2 mt-1">
                  {exampleSmiles.map((ex) => (
                    <button
                      key={ex.name}
                      type="button"
                      onClick={() => setSmiles(ex.smiles)}
                      className="px-3 py-1 text-sm bg-gray-100 hover:bg-gray-200 rounded-lg transition-colors"
                    >
                      {ex.name}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              {/* Left Column: Method & Fingerprint */}
              <div className="space-y-4">
                {/* Search Method */}
                <div>
                  <label className="block text-sm font-medium text-gray-700 mb-2">
                    {t('similarity.selectMethod')}
                  </label>
                  <div className="space-y-2">
                    {searchMethods.map((m) => {
                      const Icon = m.icon
                      return (
                        <label
                          key={m.id}
                          className={cn(
                            "flex items-center p-3 rounded-lg border cursor-pointer transition-colors",
                            method === m.id 
                              ? "border-purple-500 bg-purple-50" 
                              : "border-gray-200 hover:border-gray-300"
                          )}
                        >
                          <input
                            type="radio"
                            name="method"
                            value={m.id}
                            checked={method === m.id}
                            onChange={(e) => setMethod(e.target.value)}
                            className="sr-only"
                          />
                          <Icon className={cn("w-5 h-5 mr-3", method === m.id ? "text-purple-600" : "text-gray-400")} />
                          <div>
                            <div className="font-medium text-gray-900">{t(m.nameKey)}</div>
                            <div className="text-xs text-gray-500">{t(m.descKey)}</div>
                          </div>
                        </label>
                      )
                    })}
                  </div>
                </div>

                {/* Fingerprint Type (only for fingerprint method) */}
                {method === 'fingerprint' && (
                  <div>
                    <label className="block text-sm font-medium text-gray-700 mb-2">
                      {t('similarity.fingerprintType')}
                    </label>
                    <select
                      value={fingerprintType}
                      onChange={(e) => setFingerprintType(e.target.value)}
                      className="input-field"
                    >
                      {fingerprintTypes.map((fp) => (
                        <option key={fp.id} value={fp.id}>
                          {t(fp.nameKey)} - {t(fp.descKey)}
                        </option>
                      ))}
                    </select>
                  </div>
                )}
              </div>

              {/* Right Column: Library & TopK */}
              <div className="space-y-4">
                {/* Compound Library */}
                <div>
                  <label className="block text-sm font-medium text-gray-700 mb-2 flex items-center">
                    <Database className="w-4 h-4 mr-2" />
                    {t('similarity.selectLibrary')}
                  </label>
                  <select
                    value={library}
                    onChange={(e) => setLibrary(e.target.value)}
                    className="input-field"
                  >
                    {libraries.map((lib) => (
                      <option key={lib} value={lib}>
                        {lib}
                      </option>
                    ))}
                  </select>
                  <p className="text-xs text-gray-500 mt-1">
                    {t('similarity.libraryPath')}
                  </p>
                </div>

                {/* Number of Results */}
                <div>
                  <label className="block text-sm font-medium text-gray-700 mb-2">
                    {t('similarity.numResults')}: {topK}
                  </label>
                  <input
                    type="range"
                    min="5"
                    max="100"
                    step="5"
                    value={topK}
                    onChange={(e) => setTopK(parseInt(e.target.value))}
                    className="w-full"
                  />
                  <div className="flex justify-between text-xs text-gray-500 mt-1">
                    <span>5</span>
                    <span>50</span>
                    <span>100</span>
                  </div>
                </div>
              </div>
            </div>

            {/* Email Notification */}
            <div className="mt-6 mb-4 bg-purple-50 border border-purple-200 rounded-lg p-4">
              <div className="flex items-center justify-between mb-3">
                <label className="flex items-center space-x-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={emailNotify}
                    onChange={(e) => setEmailNotify(e.target.checked)}
                    className="w-4 h-4 text-purple-600 rounded focus:ring-purple-500"
                  />
                  <span className="flex items-center text-sm font-medium text-purple-900">
                    <Mail className="w-4 h-4 mr-2" />
                    {t('email.enableNotification')}
                  </span>
                </label>
              </div>
              {emailNotify && (
                <div>
                  <input
                    type="email"
                    value={notificationEmail}
                    onChange={(e) => setNotificationEmail(e.target.value)}
                    placeholder={t('email.enterEmail')}
                    className="input-field text-sm"
                  />
                </div>
              )}
            </div>

            <button
              type="submit"
              disabled={!smiles.trim() || loading}
              className={cn(
                "btn-primary w-full mt-4 flex items-center justify-center space-x-2",
                (!smiles.trim() || loading) && "opacity-50 cursor-not-allowed"
              )}
            >
              {loading ? (
                <>
                  <Loader2 className="w-5 h-5 animate-spin" />
                  <span>{t('similarity.searching')}</span>
                </>
              ) : (
                <>
                  <Search className="w-5 h-5" />
                  <span>{t('similarity.searchSimilar')}</span>
                </>
              )}
            </button>
            
            {/* Loading Progress Indicator */}
            {loading && (
              <motion.div
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                className="mt-4 p-4 bg-purple-50 border border-purple-200 rounded-xl"
              >
                <div className="flex items-center space-x-3">
                  <Loader2 className="w-5 h-5 text-purple-500 animate-spin" />
                  <div className="flex-1">
                    <p className="text-sm font-medium text-purple-800">
                      {t('progress.running')}
                    </p>
                    <p className="text-xs text-purple-600 mt-1">
                      {method === 'pharmprofile' ? t('progress.modelLoadingNote') : t('similarity.searchingLibrary')}
                    </p>
                  </div>
                </div>
                <div className="mt-3 h-2 bg-purple-200 rounded-full overflow-hidden">
                  <motion.div
                    className="h-full bg-gradient-to-r from-purple-400 via-purple-500 to-purple-400"
                    initial={{ x: '-100%' }}
                    animate={{ x: '100%' }}
                    transition={{ duration: 2, ease: 'linear', repeat: Infinity }}
                    style={{ width: '100%' }}
                  />
                </div>
              </motion.div>
            )}
          </form>
        </motion.div>

        {/* Error */}
        {error && (
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            className="bg-red-50 border border-red-200 rounded-xl p-4 mb-6"
          >
            <p className="text-red-600">{error}</p>
          </motion.div>
        )}

        {/* Job ID Info Banner - Shows current and history */}
        {(currentJobId || jobHistory.length > 0) && (
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            className="bg-blue-50 border border-blue-200 rounded-xl p-4 mb-6"
          >
            {/* Current Job */}
            {currentJobId && (
              <div className="flex items-center justify-between">
                <div className="flex items-center space-x-3">
                  <Clock className="w-5 h-5 text-blue-500" />
                  <div>
                    <p className="text-sm font-medium text-blue-800">
                      {t('taskInfo.jobId')}: <code className="bg-blue-100 px-2 py-0.5 rounded text-blue-900">{currentJobId}</code>
                    </p>
                    <p className="text-xs text-blue-600 mt-1">
                      {t('taskInfo.jobIdHint')}
                    </p>
                  </div>
                </div>
                <Link
                  to="/jobs"
                  className="flex items-center space-x-1 text-blue-600 hover:text-blue-800 hover:underline text-sm font-medium"
                >
                  <ExternalLink className="w-4 h-4" />
                  <span>{t('taskInfo.viewJobStatus')}</span>
                </Link>
              </div>
            )}
            
            {/* Job History - Show if there are previous jobs */}
            {jobHistory.length > 1 && (
              <div className="mt-3 pt-3 border-t border-blue-200">
                <p className="text-xs font-medium text-blue-700 mb-2 flex items-center">
                  <History className="w-3 h-3 mr-1" />
                  {t('taskInfo.previousJobs') || 'Previous Tasks'}:
                </p>
                <div className="flex flex-wrap gap-2">
                  {jobHistory.slice(1, 5).map((job) => (
                    <button
                      key={job.jobId}
                      onClick={() => loadHistoricalJob(job.jobId)}
                      disabled={loadingHistory}
                      className="inline-flex items-center px-2 py-1 bg-blue-100 hover:bg-blue-200 text-blue-700 rounded text-xs transition-colors disabled:opacity-50"
                      title={`${job.description} - ${t('taskInfo.clickToLoad') || 'Click to load results'}`}
                    >
                      <code className="font-mono">{job.jobId.slice(0, 8)}...</code>
                    </button>
                  ))}
                </div>
                {loadingHistory && (
                  <p className="text-xs text-blue-500 mt-2 flex items-center">
                    <Loader2 className="w-3 h-3 mr-1 animate-spin" />
                    {t('taskInfo.loadingResults') || 'Loading results...'}
                  </p>
                )}
              </div>
            )}
          </motion.div>
        )}

        {/* Results */}
        {results && (results.results || results.hits) && (
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            className="card overflow-hidden"
          >
            {/* Download Banner - Prominent at top */}
            <div className="px-6 py-3 bg-gradient-to-r from-green-50 to-emerald-50 border-b border-green-200">
              <div className="flex items-center justify-between">
                <div className="flex items-center space-x-3">
                  <Download className="w-5 h-5 text-green-600" />
                  <div>
                    <p className="text-sm font-medium text-green-800">{t('similarity.resultsReady') || 'Results ready for download'}</p>
                    {resultExpiry && (
                      <p className="text-xs text-green-600 flex items-center">
                        <Clock className="w-3 h-3 mr-1" />
                        {t('similarity.expiresIn') || 'Available until'}: {new Date(resultExpiry).toLocaleString()}
                      </p>
                    )}
                  </div>
                </div>
                <div className="flex items-center space-x-2">
                  <button
                    onClick={handleDownloadResults}
                    className="inline-flex items-center space-x-2 px-4 py-2 bg-green-600 text-white hover:bg-green-700 rounded-lg transition-colors text-sm font-medium shadow-sm"
                  >
                    <Download className="w-4 h-4" />
                    <span>{t('common.download')} CSV</span>
                  </button>
                  <button
                    onClick={handleClearResults}
                    className="p-2 text-gray-500 hover:text-red-500 hover:bg-red-50 rounded-lg transition-colors"
                    title={t('common.clear') || 'Clear results'}
                  >
                    <RotateCcw className="w-4 h-4" />
                  </button>
                </div>
              </div>
            </div>
            
            <div className="px-6 py-4 bg-gray-50 border-b border-gray-200">
              <div className="flex items-center justify-between">
                <div>
                  <h3 className="font-semibold text-gray-900">
                    Found {results.num_results || results.num_hits || (results.results || results.hits).length} Similar Molecules
                  </h3>
                  <p className="text-sm text-gray-500">
                    Library: {results.library} | Method: {results.method || method}
                    {results.num_profile_molecules && ` | Profile: ${results.num_profile_molecules} molecules`}
                  </p>
                </div>
                <span className={cn(
                  "px-3 py-1 rounded-full text-sm font-medium",
                  method === 'ouroboros' || method === 'pharmprofile' ? "bg-purple-100 text-purple-700" : "bg-blue-100 text-blue-700"
                )}>
                  {method === 'pharmprofile' ? 'PharmProfiler' : method === 'ouroboros' ? 'Ouroboros' : fingerprintType.toUpperCase()}
                </span>
              </div>
            </div>
            <div className="max-h-[600px] overflow-y-auto divide-y divide-gray-100">
              {(results.results || results.hits).map((item, index) => (
                <div key={index} className="p-4 hover:bg-gray-50 transition-colors">
                  <div className="flex items-start justify-between">
                    <div className="flex-1 min-w-0">
                      <div className="flex items-center space-x-3 mb-2">
                        <span className="inline-flex items-center justify-center w-8 h-8 rounded-full bg-primary-100 text-primary-600 font-semibold text-sm">
                          {item.rank || index + 1}
                        </span>
                        {item.name && (
                          <span className="font-semibold text-gray-900">{item.name}</span>
                        )}
                        <div className="flex items-center space-x-2">
                          <span className="text-sm font-medium text-gray-500">Similarity:</span>
                          <span className={cn(
                            "px-2 py-0.5 rounded-full text-sm font-semibold",
                            item.similarity > 0.8 ? "bg-green-100 text-green-700" :
                            item.similarity > 0.6 ? "bg-yellow-100 text-yellow-700" :
                            item.similarity > 0.4 ? "bg-orange-100 text-orange-700" :
                            "bg-gray-100 text-gray-700"
                          )}>
                            {(item.similarity * 100).toFixed(1)}%
                          </span>
                        </div>
                      </div>
                      <code className="text-sm font-mono text-gray-600 break-all block">
                        {item.smiles}
                      </code>
                    </div>
                    <button
                      onClick={() => navigator.clipboard.writeText(item.smiles)}
                      className="p-2 hover:bg-gray-200 rounded-lg transition-colors ml-2"
                      title="Copy SMILES"
                    >
                      <Copy className="w-4 h-4 text-gray-500" />
                    </button>
                  </div>
                </div>
              ))}
            </div>
          </motion.div>
        )}
      </div>
    </div>
  )
}
