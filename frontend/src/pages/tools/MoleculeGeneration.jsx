import { useState, useEffect } from 'react'
import { motion } from 'framer-motion'
import { Atom, Loader2, ArrowLeft, Copy, Download, Info, Settings, ChevronDown, ChevronUp, Mail, Pencil, RotateCcw, Clock, ExternalLink, Play, History } from 'lucide-react'
import { Link } from 'react-router-dom'
import { useTranslation } from 'react-i18next'
import { generateMolecules, getAvailablePredictors, getJob } from '../../lib/api'
import { cn } from '../../lib/utils'
import ProgressIndicator from '../../components/ProgressIndicator'
import { DrawMoleculeButton } from '../../components/MoleculeDrawer'

// Storage key for persisting results
const STORAGE_KEY = 'drugminer_molecule_generation'
const EXPIRY_HOURS = 48

const generationModes = [
  { 
    id: 'scaffold_hopping', 
    nameKey: 'generation.modes.scaffoldHopping.name',
    descKey: 'generation.modes.scaffoldHopping.description',
    needsSeed: true,
  },
  { 
    id: 'optimization', 
    nameKey: 'generation.modes.optimization.name',
    descKey: 'generation.modes.optimization.description',
    needsSeed: true,
    needsNavigator: true,
  },
  { 
    id: 'random_walk', 
    nameKey: 'generation.modes.randomWalk.name',
    descKey: 'generation.modes.randomWalk.description',
    needsSeed: true,
  },
  { 
    id: 'migration', 
    nameKey: 'generation.modes.migration.name',
    descKey: 'generation.modes.migration.description',
    needsSeed: true,
    needsTarget: true,
  },
  { 
    id: 'fusion', 
    nameKey: 'generation.modes.fusion.name',
    descKey: 'generation.modes.fusion.description',
    needsFusion: true,
  },
]

export default function MoleculeGeneration() {
  const { t } = useTranslation()
  const [mode, setMode] = useState('scaffold_hopping')
  const [numMolecules, setNumMolecules] = useState(10)
  const [seedSmiles, setSeedSmiles] = useState('')
  const [targetSmiles, setTargetSmiles] = useState('')
  // Fusion mode states
  const [fusionGroup1, setFusionGroup1] = useState('')  // SMILES for group 1 (one per line)
  const [fusionGroup2, setFusionGroup2] = useState('')  // SMILES for group 2 (one per line)
  const [fusionGroup1Name, setFusionGroup1Name] = useState('Target1')
  const [fusionGroup2Name, setFusionGroup2Name] = useState('Target2')
  const [navigatorProperties, setNavigatorProperties] = useState([])
  const [availableNavigators, setAvailableNavigators] = useState([])
  const [loading, setLoading] = useState(false)
  const [results, setResults] = useState(null)
  const [error, setError] = useState(null)
  const [showAdvanced, setShowAdvanced] = useState(false)
  
  // Advanced parameters - optimized defaults for faster generation
  const [replicaNum, setReplicaNum] = useState(1)
  const [steps, setSteps] = useState(100)
  const [temperature, setTemperature] = useState(0.3)
  const [loud, setLoud] = useState(0.4)
  const [learningRate, setLearningRate] = useState(3.0e-5)
  
  // Email notification states
  const [emailNotify, setEmailNotify] = useState(false)
  const [notificationEmail, setNotificationEmail] = useState('')
  
  // Progress tracking
  const [taskId, setTaskId] = useState(null)
  const [showProgress, setShowProgress] = useState(false)
  
  // Result expiry tracking
  const [resultExpiry, setResultExpiry] = useState(null)
  
  // Job ID for result lookup - support multiple job ids
  const [currentJobId, setCurrentJobId] = useState(null)
  const [jobHistory, setJobHistory] = useState([]) // Array of { jobId, createdAt, expiresAt, description }
  const [loadingHistory, setLoadingHistory] = useState(false)
  
  const currentMode = generationModes.find(m => m.id === mode)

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
      if (job.result && job.result.molecules) {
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
          console.log('📦 Restored molecule generation results')
          if (parsed.results) setResults(parsed.results)
          if (parsed.seedSmiles) setSeedSmiles(parsed.seedSmiles)
          if (parsed.mode) setMode(parsed.mode)
          if (parsed.jobId) setCurrentJobId(parsed.jobId)
          if (parsed.jobHistory) {
            // Filter out expired jobs
            const now = Date.now()
            const validJobs = parsed.jobHistory.filter(job => job.expiresAt > now)
            setJobHistory(validJobs)
          }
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
          seedSmiles,
          mode,
          jobId: currentJobId,
          jobHistory,
          _timestamp: Date.now(),
          _expiry: expiry
        }))
      } catch (e) {
        console.warn('Failed to save state:', e)
      }
    }
  }, [results, seedSmiles, mode, currentJobId, jobHistory])

  // Clear saved state
  const handleClearResults = () => {
    setResults(null)
    setError(null)
    setResultExpiry(null)
    setCurrentJobId(null)
    // Keep job history, just clear current results
    localStorage.removeItem(STORAGE_KEY)
  }

  // Load available navigators on mount
  useEffect(() => {
    getAvailablePredictors()
      .then(res => {
        const predictors = res.data.predictors || []
        setAvailableNavigators(predictors)
      })
      .catch(() => {
        setAvailableNavigators([])
      })
  }, [])

  const toggleNavigator = (name) => {
    if (navigatorProperties.includes(name)) {
      setNavigatorProperties(navigatorProperties.filter(n => n !== name))
    } else {
      setNavigatorProperties([...navigatorProperties, name])
    }
  }

  const handleGenerate = async (e) => {
    e.preventDefault()
    if (currentMode?.needsSeed && !seedSmiles.trim()) return
    if (currentMode?.needsTarget && !targetSmiles.trim()) return
    // Validate fusion mode inputs
    if (currentMode?.needsFusion) {
      const group1Lines = fusionGroup1.trim().split('\n').filter(s => s.trim())
      const group2Lines = fusionGroup2.trim().split('\n').filter(s => s.trim())
      if (group1Lines.length < 1 || group2Lines.length < 1) {
        setError(t('generation.fusionError') || 'Each fusion group must contain at least 1 molecule')
        return
      }
    }

    setLoading(true)
    setError(null)
    setResults(null)
    setShowProgress(true)

    try {
      // Parse fusion groups if in fusion mode
      const fusionGroup1List = mode === 'fusion' 
        ? fusionGroup1.trim().split('\n').filter(s => s.trim()).map(s => s.trim())
        : null
      const fusionGroup2List = mode === 'fusion'
        ? fusionGroup2.trim().split('\n').filter(s => s.trim()).map(s => s.trim())
        : null

      const params = {
        mode,
        num_molecules: numMolecules,
        seed_smiles: currentMode?.needsSeed ? (seedSmiles.trim() || null) : null,
        target_smiles: mode === 'migration' ? targetSmiles.trim() : null,
        // Fusion mode parameters
        fusion_smiles_group1: fusionGroup1List,
        fusion_smiles_group2: fusionGroup2List,
        fusion_group1_name: fusionGroup1Name || 'Target1',
        fusion_group2_name: fusionGroup2Name || 'Target2',
        navigator_properties: mode === 'optimization' && navigatorProperties.length > 0 
          ? navigatorProperties 
          : null,
        // Advanced parameters
        replica_num: replicaNum,
        steps: steps,
        temperature: temperature,
        loud: loud,
        learning_rate: learningRate,
        // Email notification
        notification_email: emailNotify && notificationEmail ? notificationEmail : null,
      }
      const response = await generateMolecules(params)
      if (response.data.status === 'error') {
        setError(response.data.error || 'Generation failed')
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
            description: `${mode} generation`
          }
          setJobHistory(prev => {
            const now = Date.now()
            const validJobs = prev.filter(j => j.expiresAt > now && j.jobId !== jobId)
            return [newJob, ...validJobs].slice(0, 10)
          })
          
          console.log('📋 Task submitted with Job ID:', jobId)
        }
        // Try to get task_id from response if available
        if (response.data.task_id) {
          setTaskId(response.data.task_id)
        }
      }
    } catch (err) {
      setError(err.response?.data?.detail || 'Generation failed. Please try again.')
    } finally {
      setLoading(false)
      setShowProgress(false)
    }
  }

  const handleDownload = () => {
    if (!results?.molecules) return
    const content = results.molecules.map(m => m.smiles || m).join('\n')
    const blob = new Blob([content], { type: 'text/plain' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = 'generated_molecules.smi'
    document.body.appendChild(a)
    a.click()
    document.body.removeChild(a)
    URL.revokeObjectURL(url)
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
              <div className="w-14 h-14 rounded-2xl bg-gradient-to-br from-green-500 to-emerald-500 flex items-center justify-center shadow-lg">
                <Atom className="w-7 h-7 text-white" />
              </div>
              <div>
                <h1 className="text-3xl font-heading font-bold text-gray-900">{t('generation.title')}</h1>
                <p className="text-gray-600">{t('generation.subtitle')}</p>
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
          <form onSubmit={handleGenerate}>
            {/* Generation Mode */}
            <div className="mb-6">
              <label className="block text-sm font-medium text-gray-700 mb-3">
                {t('generation.generationMethod')}
              </label>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                {generationModes.map((m) => (
                  <label
                    key={m.id}
                    className={cn(
                      "flex flex-col p-4 rounded-xl border cursor-pointer transition-all",
                      mode === m.id
                        ? "border-primary-500 bg-primary-50 shadow-sm"
                        : "border-gray-200 hover:border-gray-300"
                    )}
                  >
                    <input
                      type="radio"
                      name="mode"
                      value={m.id}
                      checked={mode === m.id}
                      onChange={(e) => setMode(e.target.value)}
                      className="sr-only"
                    />
                    <span className="font-medium text-gray-900">{t(m.nameKey)}</span>
                    <span className="text-xs text-gray-500 mt-1">{t(m.descKey)}</span>
                  </label>
                ))}
              </div>
            </div>

            {/* Info Box */}
            <div className="mb-6 p-4 bg-blue-50 border border-blue-200 rounded-xl">
              <div className="flex items-start space-x-3">
                <Info className="w-5 h-5 text-blue-500 flex-shrink-0 mt-0.5" />
                <div className="text-sm text-blue-700">
                  <p className="font-medium">{t('generation.poweredBy')}</p>
                  <p className="mt-1 text-blue-600">
                    {t('generation.poweredByDesc')}
                  </p>
                </div>
              </div>
            </div>

            {/* Seed SMILES */}
            {currentMode?.needsSeed && (
              <div className="mb-6">
                <div className="flex items-center justify-between mb-2">
                  <label className="block text-sm font-medium text-gray-700">
                    {t('generation.seedSmiles')} <span className="text-red-500">*</span>
                  </label>
                  <DrawMoleculeButton 
                    initialSmiles={seedSmiles}
                    onSmilesSelected={(smiles) => setSeedSmiles(smiles)}
                  >
                    {t('generation.drawMolecule', 'Draw Molecule')}
                  </DrawMoleculeButton>
                </div>
                <textarea
                  value={seedSmiles}
                  onChange={(e) => setSeedSmiles(e.target.value)}
                  placeholder={t('generation.seedPlaceholder')}
                  className="input-field font-mono min-h-[80px]"
                  rows={2}
                />
              </div>
            )}

            {/* Target SMILES for migration mode */}
            {currentMode?.needsTarget && (
              <div className="mb-6">
                <div className="flex items-center justify-between mb-2">
                  <label className="block text-sm font-medium text-gray-700">
                    {t('generation.targetSmiles')} <span className="text-red-500">*</span>
                  </label>
                  <DrawMoleculeButton 
                    initialSmiles={targetSmiles}
                    onSmilesSelected={(smiles) => setTargetSmiles(smiles)}
                  >
                    {t('generation.drawMolecule', 'Draw Molecule')}
                  </DrawMoleculeButton>
                </div>
                <textarea
                  value={targetSmiles}
                  onChange={(e) => setTargetSmiles(e.target.value)}
                  placeholder={t('generation.targetPlaceholder')}
                  className="input-field font-mono min-h-[80px]"
                  rows={2}
                />
              </div>
            )}

            {/* Navigator Properties for optimization mode */}
            {currentMode?.needsNavigator && (
              <div className="mb-6">
                <label className="block text-sm font-medium text-gray-700 mb-2">
                  {t('generation.selectNavigators')}
                </label>
                <div className="flex flex-wrap gap-2">
                  {availableNavigators.map((nav) => (
                    <button
                      key={nav.name}
                      type="button"
                      onClick={() => toggleNavigator(nav.name)}
                      className={cn(
                        "px-3 py-2 rounded-lg text-sm font-medium transition-all",
                        navigatorProperties.includes(nav.name)
                          ? "bg-primary-500 text-white shadow-sm"
                          : "bg-gray-100 text-gray-700 hover:bg-gray-200"
                      )}
                      title={nav.description}
                    >
                      {nav.name}
                    </button>
                  ))}
                </div>
                {navigatorProperties.length > 0 && (
                  <p className="text-xs text-primary-600 mt-2">
                    {t('generation.selected')}: {navigatorProperties.join(', ')}
                  </p>
                )}
              </div>
            )}

            {/* Chemical Fusion inputs */}
            {currentMode?.needsFusion && (
              <div className="mb-6 space-y-4">
                {/* Fusion Info Box */}
                <div className="p-4 bg-purple-50 border border-purple-200 rounded-xl">
                  <div className="flex items-start space-x-3">
                    <Info className="w-5 h-5 text-purple-500 flex-shrink-0 mt-0.5" />
                    <div className="text-sm text-purple-700">
                      <p className="font-medium">{t('generation.fusionInfo.title', 'Chemical Fusion')}</p>
                      <p className="mt-1 text-purple-600">
                        {t('generation.fusionInfo.description', 'Fuse molecules from two target groups to create chimeric molecules that combine properties of both groups. Enter at least 1 SMILES per group.')}
                      </p>
                    </div>
                  </div>
                </div>
                
                {/* Group 1 */}
                <div>
                  <div className="flex items-center justify-between mb-2">
                    <label className="block text-sm font-medium text-gray-700">
                      {t('generation.fusionGroup1', 'Target Group 1')} <span className="text-red-500">*</span>
                    </label>
                    <input
                      type="text"
                      value={fusionGroup1Name}
                      onChange={(e) => setFusionGroup1Name(e.target.value)}
                      placeholder="Target1"
                      className="px-2 py-1 text-xs border border-gray-300 rounded w-24 text-center"
                    />
                  </div>
                  <textarea
                    value={fusionGroup1}
                    onChange={(e) => setFusionGroup1(e.target.value)}
                    placeholder={t('generation.fusionGroup1Placeholder', 'Enter SMILES for group 1 (one per line)\nExample:\nCC(=O)Oc1ccccc1C(=O)O\nCCO')}
                    className="input-field font-mono min-h-[100px]"
                    rows={4}
                  />
                  <p className="text-xs text-gray-500 mt-1">
                    {fusionGroup1.trim().split('\n').filter(s => s.trim()).length} {t('generation.molecules', 'molecules')}
                  </p>
                </div>
                
                {/* Group 2 */}
                <div>
                  <div className="flex items-center justify-between mb-2">
                    <label className="block text-sm font-medium text-gray-700">
                      {t('generation.fusionGroup2', 'Target Group 2')} <span className="text-red-500">*</span>
                    </label>
                    <input
                      type="text"
                      value={fusionGroup2Name}
                      onChange={(e) => setFusionGroup2Name(e.target.value)}
                      placeholder="Target2"
                      className="px-2 py-1 text-xs border border-gray-300 rounded w-24 text-center"
                    />
                  </div>
                  <textarea
                    value={fusionGroup2}
                    onChange={(e) => setFusionGroup2(e.target.value)}
                    placeholder={t('generation.fusionGroup2Placeholder', 'Enter SMILES for group 2 (one per line)\nExample:\nCCCCCCCCCCCCCCCC\nCCCCCC')}
                    className="input-field font-mono min-h-[100px]"
                    rows={4}
                  />
                  <p className="text-xs text-gray-500 mt-1">
                    {fusionGroup2.trim().split('\n').filter(s => s.trim()).length} {t('generation.molecules', 'molecules')}
                  </p>
                </div>
              </div>
            )}

            {/* Number of molecules */}
            <div className="mb-6">
              <label className="block text-sm font-medium text-gray-700 mb-2">
                {t('generation.numMolecules')}: {numMolecules}
              </label>
              <input
                type="range"
                min="5"
                max="100"
                step="5"
                value={numMolecules}
                onChange={(e) => setNumMolecules(parseInt(e.target.value))}
                className="w-full"
              />
              <div className="flex justify-between text-xs text-gray-500 mt-1">
                <span>5</span>
                <span>50</span>
                <span>100</span>
              </div>
            </div>

            {/* Advanced Settings */}
            <div className="mb-6">
              <button
                type="button"
                onClick={() => setShowAdvanced(!showAdvanced)}
                className="flex items-center space-x-2 text-sm text-gray-600 hover:text-gray-900 transition-colors"
              >
                <Settings className="w-4 h-4" />
                <span>{t('generation.advancedParameters')}</span>
                <svg
                  className={cn("w-4 h-4 transition-transform", showAdvanced && "rotate-180")}
                  fill="none"
                  viewBox="0 0 24 24"
                  stroke="currentColor"
                >
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 9l-7 7-7-7" />
                </svg>
              </button>
              
              {showAdvanced && (
                <div className="mt-4 p-4 bg-gray-50 rounded-lg space-y-4">
                  {/* Replica Number */}
                  <div>
                    <label className="block text-sm font-medium text-gray-700 mb-1">
                      {t('generation.replica')}: {replicaNum}
                    </label>
                    <input
                      type="range"
                      min="1"
                      max="100"
                      step="1"
                      value={replicaNum}
                      onChange={(e) => setReplicaNum(parseInt(e.target.value))}
                      className="w-full"
                    />
                    <p className="text-xs text-gray-500 mt-1">
                      {t('generation.replicaHint')}
                    </p>
                  </div>

                  {/* Steps */}
                  <div>
                    <label className="block text-sm font-medium text-gray-700 mb-1">
                      {t('generation.steps')}: {steps}
                    </label>
                    <input
                      type="range"
                      min="100"
                      max="1200"
                      step="50"
                      value={steps}
                      onChange={(e) => setSteps(parseInt(e.target.value))}
                      className="w-full"
                    />
                    <p className="text-xs text-gray-500 mt-1">
                      {t('generation.stepsHint')}
                    </p>
                  </div>

                  {/* Temperature */}
                  <div>
                    <label className="block text-sm font-medium text-gray-700 mb-1">
                      {t('generation.temperature')}: {temperature.toFixed(2)}
                    </label>
                    <input
                      type="range"
                      min="0.1"
                      max="1.0"
                      step="0.05"
                      value={temperature}
                      onChange={(e) => setTemperature(parseFloat(e.target.value))}
                      className="w-full"
                    />
                    <p className="text-xs text-gray-500 mt-1">
                      {t('generation.temperatureHint')}
                    </p>
                  </div>

                  {/* Loud (Noise Level) */}
                  <div>
                    <label className="block text-sm font-medium text-gray-700 mb-1">
                      {t('generation.loudness')}: {loud.toFixed(2)}
                    </label>
                    <input
                      type="range"
                      min="0.1"
                      max="0.8"
                      step="0.05"
                      value={loud}
                      onChange={(e) => setLoud(parseFloat(e.target.value))}
                      className="w-full"
                    />
                    <p className="text-xs text-gray-500 mt-1">
                      {t('generation.loudnessHint')}
                    </p>
                  </div>

                  {/* Learning Rate */}
                  <div>
                    <label className="block text-sm font-medium text-gray-700 mb-1">
                      {t('generation.learningRate')}: {learningRate.toExponential(1)}
                    </label>
                    <input
                      type="range"
                      min="0.00001"
                      max="0.0001"
                      step="0.00001"
                      value={learningRate}
                      onChange={(e) => setLearningRate(parseFloat(e.target.value))}
                      className="w-full"
                    />
                    <p className="text-xs text-gray-500 mt-1">
                      {t('generation.learningRateHint')}
                    </p>
                  </div>
                </div>
              )}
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
              disabled={(currentMode?.needsSeed && !seedSmiles.trim()) || (currentMode?.needsTarget && !targetSmiles.trim()) || loading}
              className={cn(
                "btn-accent w-full flex items-center justify-center space-x-2",
                ((currentMode?.needsSeed && !seedSmiles.trim()) || (currentMode?.needsTarget && !targetSmiles.trim()) || loading) && "opacity-50 cursor-not-allowed"
              )}
            >
              {loading ? (
                <>
                  <Loader2 className="w-5 h-5 animate-spin" />
                  <span>{t('generation.generating')}</span>
                </>
              ) : (
                <>
                  <Atom className="w-5 h-5" />
                  <span>{t('generation.generate')}</span>
                </>
              )}
            </button>
          </form>
          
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
                  <p className="text-xs text-blue-600">
                    {t('progress.generationNote')}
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
        {results && results.molecules && (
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
                    <p className="text-sm font-medium text-green-800">{t('generation.resultsReady') || 'Results ready for download'}</p>
                    {resultExpiry && (
                      <p className="text-xs text-green-600 flex items-center">
                        <Clock className="w-3 h-3 mr-1" />
                        {t('generation.expiresIn') || 'Available until'}: {new Date(resultExpiry).toLocaleString()}
                      </p>
                    )}
                  </div>
                </div>
                <div className="flex items-center space-x-2">
                  <button
                    onClick={handleDownload}
                    className="inline-flex items-center space-x-2 px-4 py-2 bg-green-600 text-white hover:bg-green-700 rounded-lg transition-colors text-sm font-medium shadow-sm"
                  >
                    <Download className="w-4 h-4" />
                    <span>Download SMI</span>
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
              <h3 className="font-semibold text-gray-900">
                Generated {results.molecules.length} Molecules
              </h3>
            </div>
            <div className="max-h-[500px] overflow-y-auto divide-y divide-gray-100">
              {results.molecules.map((mol, index) => {
                const smiles = typeof mol === 'string' ? mol : mol.smiles
                const similarity = typeof mol === 'object' ? mol.similarity : null
                const saScore = typeof mol === 'object' ? mol.sa_score : null
                return (
                  <div key={index} className="p-4 hover:bg-gray-50 transition-colors">
                    <div className="flex items-center justify-between">
                      <div className="flex items-center space-x-3 flex-1 min-w-0">
                        <span className="inline-flex items-center justify-center w-8 h-8 rounded-full bg-accent-100 text-accent-600 font-semibold text-sm flex-shrink-0">
                          {index + 1}
                        </span>
                        <code className="text-sm font-mono text-gray-600 break-all">
                          {smiles}
                        </code>
                      </div>
                      <button
                        onClick={() => navigator.clipboard.writeText(smiles)}
                        className="p-2 hover:bg-gray-200 rounded-lg transition-colors ml-2 flex-shrink-0"
                        title="Copy SMILES"
                      >
                        <Copy className="w-4 h-4 text-gray-500" />
                      </button>
                    </div>
                    {(similarity !== null || saScore !== null) && (
                      <div className="mt-2 ml-11 flex items-center space-x-4 text-xs">
                        {similarity !== null && (
                          <span className="text-gray-500">
                            Similarity: <span className="font-medium text-primary-600">{(similarity * 100).toFixed(1)}%</span>
                          </span>
                        )}
                        {saScore !== null && (
                          <span className="text-gray-500">
                            SA Score: <span className="font-medium text-emerald-600">{saScore.toFixed(2)}</span>
                          </span>
                        )}
                      </div>
                    )}
                  </div>
                )
              })}
            </div>
          </motion.div>
        )}
      </div>
    </div>
  )
}
