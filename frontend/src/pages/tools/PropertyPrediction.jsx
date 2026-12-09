import { useState, useEffect } from 'react'
import { motion } from 'framer-motion'
import { Activity, Loader2, ArrowLeft, AlertCircle, CheckCircle, Info, Upload, Download, Mail, Pencil, RotateCcw, Clock, ExternalLink, Play, History } from 'lucide-react'
import { Link } from 'react-router-dom'
import { useTranslation } from 'react-i18next'
import { predictProperties, getAvailablePredictors, getJob } from '../../lib/api'
import { cn } from '../../lib/utils'
import { DrawMoleculeButton } from '../../components/MoleculeDrawer'

// Storage key for persisting results
const STORAGE_KEY = 'drugminer_property_prediction'
const EXPIRY_HOURS = 48

export default function PropertyPrediction() {
  const { t } = useTranslation()
  const [smilesList, setSmilesList] = useState('')
  const [selectedPredictor, setSelectedPredictor] = useState('')
  const [availablePredictors, setAvailablePredictors] = useState([])
  const [loading, setLoading] = useState(false)
  const [loadingPredictors, setLoadingPredictors] = useState(true)
  const [results, setResults] = useState(null)
  const [error, setError] = useState(null)
  
  // Email notification states
  const [emailNotify, setEmailNotify] = useState(false)
  const [notificationEmail, setNotificationEmail] = useState('')
  
  // Result expiry tracking
  const [resultExpiry, setResultExpiry] = useState(null)
  
  // Task tracking states - support multiple job ids
  const [currentJobId, setCurrentJobId] = useState(null)
  const [jobHistory, setJobHistory] = useState([]) // Array of { jobId, createdAt, expiresAt, description }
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
      if (job.result && job.result.predictions) {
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
        if (parsed._timestamp && Date.now() - parsed._timestamp < EXPIRY_HOURS * 3600 * 1000) {
          console.log('📦 Restored property prediction results')
          if (parsed.results) setResults(parsed.results)
          if (parsed.smilesList) setSmilesList(parsed.smilesList)
          if (parsed.selectedPredictor) setSelectedPredictor(parsed.selectedPredictor)
          if (parsed.jobId) setCurrentJobId(parsed.jobId)
          if (parsed.jobHistory) {
            // Filter out expired jobs
            const now = Date.now()
            const validJobs = parsed.jobHistory.filter(job => job.expiresAt > now)
            setJobHistory(validJobs)
          }
          if (parsed._expiry) setResultExpiry(parsed._expiry)
        } else {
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
          smilesList,
          selectedPredictor,
          jobId: currentJobId,
          jobHistory,
          _timestamp: Date.now(),
          _expiry: expiry
        }))
      } catch (e) {
        console.warn('Failed to save state:', e)
      }
    }
  }, [results, smilesList, selectedPredictor, currentJobId, jobHistory])

  // Clear saved state
  const handleClearResults = () => {
    setResults(null)
    setError(null)
    setResultExpiry(null)
    setCurrentJobId(null)
    localStorage.removeItem(STORAGE_KEY)
  }

  // Load available predictors on mount
  useEffect(() => {
    const loadPredictors = async () => {
      try {
        const response = await getAvailablePredictors()
        const predictors = response.data.predictors || []
        setAvailablePredictors(predictors)
        if (predictors.length > 0) {
          setSelectedPredictor(predictors[0].name)
        }
      } catch (err) {
        console.error('Failed to load predictors:', err)
        setAvailablePredictors([])
        setSelectedPredictor('')
      } finally {
        setLoadingPredictors(false)
      }
    }
    loadPredictors()
  }, [])

  const handlePredict = async (e) => {
    e.preventDefault()
    if (!smilesList.trim() || !selectedPredictor) return

    setLoading(true)
    setError(null)
    setResults(null)

    try {
      // Parse SMILES list (one per line or comma-separated)
      const smiles = smilesList
        .split(/[\n,]/)
        .map(s => s.trim())
        .filter(s => s.length > 0)

      if (smiles.length === 0) {
        setError(t('prediction.errorNoSmiles'))
        setLoading(false)
        return
      }

      const response = await predictProperties({
        smiles_list: smiles,
        predictor_name: selectedPredictor,
        notification_email: emailNotify && notificationEmail ? notificationEmail : null
      })
      
      if (response.data.status === 'error') {
        setError(response.data.error || t('prediction.errorFailed'))
      } else {
        setResults(response.data)
        // Extract and save job_id for result lookup
        const jobId = response.data.job_id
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
            description: `${selectedPredictor} prediction`
          }
          setJobHistory(prev => {
            // Filter out expired jobs and limit to 10
            const now = Date.now()
            const validJobs = prev.filter(j => j.expiresAt > now && j.jobId !== jobId)
            return [newJob, ...validJobs].slice(0, 10)
          })
          
          console.log('📋 Task submitted with Job ID:', jobId)
        }
      }
    } catch (err) {
      setError(err.response?.data?.detail || t('prediction.errorFailed'))
    } finally {
      setLoading(false)
    }
  }

  const handleFileUpload = (e) => {
    const file = e.target.files?.[0]
    if (!file) return

    const reader = new FileReader()
    reader.onload = (event) => {
      const content = event.target?.result
      if (typeof content === 'string') {
        // Try to parse CSV: extract SMILES column
        const lines = content.split('\n').filter(l => l.trim())
        if (lines.length === 0) return
        
        // Check if first line is header
        const firstLine = lines[0].toLowerCase()
        const hasHeader = firstLine.includes('smiles') || firstLine.includes('molecule')
        
        const dataLines = hasHeader ? lines.slice(1) : lines
        
        // Determine the SMILES column index
        let smilesColIndex = 0
        if (hasHeader) {
          const headers = lines[0].split(',').map(h => h.trim().toLowerCase())
          const smilesIdx = headers.findIndex(h => h === 'smiles' || h === 'molecule' || h === 'canonical_smiles')
          if (smilesIdx !== -1) smilesColIndex = smilesIdx
        }
        
        // Extract SMILES from each row
        const smilesList = dataLines
          .map(line => {
            const cols = line.split(',')
            return cols[smilesColIndex]?.trim().replace(/^["']|["']$/g, '') || ''
          })
          .filter(s => s.length > 0)
        
        setSmilesList(smilesList.join('\n'))
      }
    }
    reader.readAsText(file)
  }

  const handleDownloadResults = () => {
    if (results?.predictions) {
      const header = 'SMILES,Prediction,Status'
      const content = results.predictions
        .map(p => `"${p.smiles}",${p.valid ? p.prediction : 'N/A'},${p.valid ? 'Valid' : 'Invalid'}`)
        .join('\n')
      const blob = new Blob([`${header}\n${content}`], { type: 'text/csv' })
      const url = URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      a.download = `property_prediction_${selectedPredictor}.csv`
      document.body.appendChild(a)
      a.click()
      document.body.removeChild(a)
      URL.revokeObjectURL(url)
    }
  }

  const exampleSmiles = [
    'CC(=O)Oc1ccccc1C(=O)O',  // Aspirin
    'CC(C)Cc1ccc(cc1)C(C)C(=O)O',  // Ibuprofen
    'CN1C=NC2=C1C(=O)N(C(=O)N2C)C',  // Caffeine
  ]

  const loadExample = () => {
    setSmilesList(exampleSmiles.join('\n'))
  }

  return (
    <div className="bg-mesh min-h-screen py-12">
      <div className="max-w-4xl mx-auto px-4 sm:px-6 lg:px-8">
        {/* Header */}
        <div className="mb-8">
          <Link to="/tools" className="inline-flex items-center text-gray-600 hover:text-gray-900 mb-4 transition-colors">
            <ArrowLeft className="w-4 h-4 mr-2" />
            {t('common.backToTools')}
          </Link>
          <div className="flex items-center justify-between">
            <div className="flex items-center space-x-4">
              <div className="w-14 h-14 rounded-2xl bg-gradient-to-br from-purple-500 to-pink-500 flex items-center justify-center shadow-lg">
                <Activity className="w-7 h-7 text-white" />
              </div>
              <div>
                <h1 className="text-3xl font-heading font-bold text-gray-900">{t('prediction.title')}</h1>
                <p className="text-gray-600">{t('prediction.subtitle')}</p>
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
          <form onSubmit={handlePredict}>
            {/* Predictor Selection */}
            <div className="mb-6">
              <label className="block text-sm font-medium text-gray-700 mb-2">
                {t('prediction.selectPredictor')}
              </label>
              {loadingPredictors ? (
                <div className="flex items-center space-x-2 text-gray-500">
                  <Loader2 className="w-4 h-4 animate-spin" />
                  <span>{t('prediction.loadingPredictors')}</span>
                </div>
              ) : availablePredictors.length > 0 ? (
                <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-3">
                  {availablePredictors.map((pred) => (
                    <label
                      key={pred.name}
                      className={cn(
                        "flex flex-col p-3 rounded-xl border cursor-pointer transition-all",
                        selectedPredictor === pred.name
                          ? "border-primary-500 bg-primary-50 shadow-sm"
                          : "border-gray-200 hover:border-gray-300"
                      )}
                    >
                      <input
                        type="radio"
                        name="predictor"
                        value={pred.name}
                        checked={selectedPredictor === pred.name}
                        onChange={(e) => setSelectedPredictor(e.target.value)}
                        className="sr-only"
                      />
                      <span className="font-medium text-gray-900">{pred.name}</span>
                      {pred.description && (
                        <span className="text-xs text-gray-500 mt-1">{pred.description}</span>
                      )}
                    </label>
                  ))}
                </div>
              ) : (
                <div className="p-4 bg-yellow-50 border border-yellow-200 rounded-xl text-yellow-700">
                  {t('prediction.noPredictors')}
                </div>
              )}
            </div>

            {/* Info Box */}
            <div className="mb-6 p-4 bg-blue-50 border border-blue-200 rounded-xl">
              <div className="flex items-start space-x-3">
                <Info className="w-5 h-5 text-blue-500 flex-shrink-0 mt-0.5" />
                <div className="text-sm text-blue-700">
                  <p className="font-medium">{t('prediction.infoTitle')}</p>
                  <p className="mt-1 text-blue-600">
                    {t('prediction.infoDesc')}
                  </p>
                </div>
              </div>
            </div>

            {/* SMILES Input */}
            <div className="mb-6">
              <div className="flex items-center justify-between mb-2">
                <label className="block text-sm font-medium text-gray-700">
                  {t('prediction.inputSmiles')} <span className="text-red-500">*</span>
                </label>
                <div className="flex items-center space-x-2">
                  <DrawMoleculeButton 
                    onSmilesSelected={(smiles) => setSmilesList(prev => prev ? prev + '\n' + smiles : smiles)}
                  >
                    {t('prediction.drawMolecule', 'Draw')}
                  </DrawMoleculeButton>
                  <label className="flex items-center space-x-1 px-3 py-1.5 text-xs bg-gray-100 hover:bg-gray-200 rounded-lg cursor-pointer transition-colors">
                    <Upload className="w-3 h-3" />
                    <span>{t('prediction.uploadCsv')}</span>
                    <input
                      type="file"
                      accept=".csv,.txt,.smi"
                      onChange={handleFileUpload}
                      className="sr-only"
                    />
                  </label>
                  <button
                    type="button"
                    onClick={loadExample}
                    className="text-xs text-primary-600 hover:text-primary-700 font-medium"
                  >
                    {t('prediction.loadExample')}
                  </button>
                </div>
              </div>
              <textarea
                value={smilesList}
                onChange={(e) => setSmilesList(e.target.value)}
                placeholder={t('prediction.placeholder')}
                className="input-field font-mono min-h-[150px]"
                rows={6}
              />
              <p className="text-xs text-gray-500 mt-1">
                {t('prediction.inputHint')}
              </p>
            </div>
            
            {/* Email Notification */}
            <div className="mb-6 bg-purple-50 border border-purple-200 rounded-lg p-4">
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
                    {t('screening.emailNotification.enable')}
                  </span>
                </label>
              </div>
              {emailNotify && (
                <div>
                  <input
                    type="email"
                    value={notificationEmail}
                    onChange={(e) => setNotificationEmail(e.target.value)}
                    placeholder={t('screening.emailNotification.placeholder')}
                    className="input-field text-sm"
                  />
                  <p className="text-xs text-purple-600 mt-2">
                    {t('screening.emailNotification.hint')}
                  </p>
                </div>
              )}
            </div>

            <button
              type="submit"
              disabled={!smilesList.trim() || !selectedPredictor || loading}
              className={cn(
                "btn-accent w-full flex items-center justify-center space-x-2",
                (!smilesList.trim() || !selectedPredictor || loading) && "opacity-50 cursor-not-allowed"
              )}
            >
              {loading ? (
                <>
                  <Loader2 className="w-5 h-5 animate-spin" />
                  <span>{t('prediction.predicting')}</span>
                </>
              ) : (
                <>
                  <Activity className="w-5 h-5" />
                  <span>{t('prediction.predict')}</span>
                </>
              )}
            </button>
            
            {/* Loading Progress Indicator */}
            {loading && (
              <motion.div
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                className="mt-4 p-4 bg-blue-50 border border-blue-200 rounded-xl"
              >
                <div className="flex items-center space-x-3">
                  <Loader2 className="w-5 h-5 text-blue-500 animate-spin" />
                  <div className="flex-1">
                    <p className="text-sm font-medium text-blue-800">
                      {t('progress.running')}
                    </p>
                    <p className="text-xs text-blue-600 mt-1">
                      {t('progress.modelLoadingNote')}
                    </p>
                  </div>
                </div>
                <div className="mt-3 h-2 bg-blue-200 rounded-full overflow-hidden">
                  <motion.div
                    className="h-full bg-gradient-to-r from-blue-400 via-blue-500 to-blue-400"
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
            <div className="flex items-start space-x-3">
              <AlertCircle className="w-5 h-5 text-red-500 flex-shrink-0 mt-0.5" />
              <p className="text-red-600">{error}</p>
            </div>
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
        {results && results.predictions && (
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
                    <p className="text-sm font-medium text-green-800">{t('prediction.resultsReady') || 'Results ready for download'}</p>
                    {resultExpiry && (
                      <p className="text-xs text-green-600 flex items-center">
                        <Clock className="w-3 h-3 mr-1" />
                        {t('prediction.expiresIn') || 'Available until'}: {new Date(resultExpiry).toLocaleString()}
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
              <div>
                <h3 className="font-semibold text-gray-900">
                  {t('prediction.results')} - {results.predictor_name || selectedPredictor}
                </h3>
                {results.task_type && (
                  <p className="text-sm text-gray-500 mt-1">
                    {t('prediction.taskType')}: {results.task_type}
                  </p>
                )}
              </div>
            </div>
            <div className="overflow-x-auto">
              <table className="min-w-full divide-y divide-gray-200">
                <thead className="bg-gray-50">
                  <tr>
                    <th className="px-4 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                      #
                    </th>
                    <th className="px-4 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                      SMILES
                    </th>
                    <th className="px-4 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                      Status
                    </th>
                    <th className="px-4 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">
                      Prediction
                    </th>
                  </tr>
                </thead>
                <tbody className="bg-white divide-y divide-gray-200">
                  {results.predictions.map((pred, index) => (
                    <tr key={index} className="hover:bg-gray-50">
                      <td className="px-4 py-3 whitespace-nowrap text-sm text-gray-500">
                        {index + 1}
                      </td>
                      <td className="px-4 py-3 text-sm font-mono text-gray-600 max-w-xs truncate" title={pred.smiles}>
                        {pred.smiles}
                      </td>
                      <td className="px-4 py-3 whitespace-nowrap">
                        {pred.valid ? (
                          <span className="inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-medium bg-green-100 text-green-800">
                            <CheckCircle className="w-3 h-3 mr-1" />
                            Valid
                          </span>
                        ) : (
                          <span className="inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-medium bg-red-100 text-red-800">
                            <AlertCircle className="w-3 h-3 mr-1" />
                            Invalid
                          </span>
                        )}
                      </td>
                      <td className="px-4 py-3 whitespace-nowrap text-sm">
                        {pred.valid ? (
                          <span className="font-medium text-primary-600">
                            {typeof pred.prediction === 'number' 
                              ? pred.prediction.toFixed(4) 
                              : pred.prediction}
                          </span>
                        ) : (
                          <span className="text-gray-400">-</span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </motion.div>
        )}
      </div>
    </div>
  )
}
