import { useState, useEffect, useRef } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { Filter, Loader2, ArrowLeft, Upload, Copy, Download, Dna, AlertCircle, CheckCircle, Mail, Eye, EyeOff, Box, ChevronDown, Settings2, Pencil, RotateCcw, Clock, ExternalLink, Play, History } from 'lucide-react'
import { Link } from 'react-router-dom'
import { useTranslation } from 'react-i18next'
import { getBoltz2Status, batchPredictAffinity, generateConformer, getDockingMethods, getJob } from '../../lib/api'
import { cn } from '../../lib/utils'
import MolStarViewer from '../../components/MolStarViewer'
import { DrawMoleculeButton } from '../../components/MoleculeDrawer'

// Storage key for persisting results
const STORAGE_KEY = 'drugminer_virtual_screening'
const EXPIRY_HOURS = 48

export default function VirtualScreening() {
  const { t } = useTranslation()
  const [smilesList, setSmilesList] = useState('')
  const [topK, setTopK] = useState(20)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  
  // Affinity mode states
  const [proteinSequence, setProteinSequence] = useState('')
  const [boltz2Available, setBoltz2Available] = useState(null)
  const [affinityResults, setAffinityResults] = useState(null)
  
  // Email notification states
  const [emailNotify, setEmailNotify] = useState(false)
  const [notificationEmail, setNotificationEmail] = useState('')
  
  // Protein structure visualization states
  const [pdbId, setPdbId] = useState('')
  const [pdbData, setPdbData] = useState(null)
  const [showViewer, setShowViewer] = useState(false)
  const [selectedMolecule, setSelectedMolecule] = useState(null)
  const [selectedLigandSdf, setSelectedLigandSdf] = useState('')
  const [ligandPreparing, setLigandPreparing] = useState(false)
  
  // Docking method selection
  const [dockingMethods, setDockingMethods] = useState([])
  const [selectedMethod, setSelectedMethod] = useState('boltz2')
  const [showMethodInfo, setShowMethodInfo] = useState(false)
  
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
      if (job.result && (job.result.hits || job.result.results)) {
        setAffinityResults(job.result)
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
          console.log('📦 Restored virtual screening results')
          if (parsed.affinityResults) setAffinityResults(parsed.affinityResults)
          if (parsed.smilesList) setSmilesList(parsed.smilesList)
          if (parsed.proteinSequence) setProteinSequence(parsed.proteinSequence)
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
    if (affinityResults) {
      try {
        // Use backend-provided expires_at if available, otherwise calculate from now
        const backendExpiry = affinityResults.expires_at ? new Date(affinityResults.expires_at).getTime() : null
        const expiry = backendExpiry || (Date.now() + EXPIRY_HOURS * 3600 * 1000)
        setResultExpiry(expiry)
        localStorage.setItem(STORAGE_KEY, JSON.stringify({
          affinityResults,
          smilesList,
          proteinSequence,
          jobId: currentJobId,
          jobHistory,
          _timestamp: Date.now(),
          _expiry: expiry
        }))
      } catch (e) {
        console.warn('Failed to save state:', e)
      }
    }
  }, [affinityResults, smilesList, proteinSequence, currentJobId, jobHistory])

  // Clear saved state
  const handleClearResults = () => {
    setAffinityResults(null)
    setError(null)
    setResultExpiry(null)
    setCurrentJobId(null)
    localStorage.removeItem(STORAGE_KEY)
  }

  // Check Boltz2 availability on mount
  useEffect(() => {
    const checkBoltz2 = async () => {
      try {
        const response = await getBoltz2Status()
        setBoltz2Available(response.data.installed)
      } catch (err) {
        setBoltz2Available(false)
      }
    }
    checkBoltz2()
    
    // Load available docking methods
    const loadDockingMethods = async () => {
      try {
        const response = await getDockingMethods()
        if (response.data?.methods) {
          setDockingMethods(response.data.methods)
        }
      } catch (err) {
        // Fallback to default methods
        setDockingMethods([
          { name: 'boltz2', description: 'Boltz2 Affinity Prediction', available: boltz2Available, gpu_accelerated: true },
          { name: 'vina', description: 'AutoDock Vina', available: false, gpu_accelerated: false },
          { name: 'diffdock', description: 'DiffDock ML-based Docking', available: false, gpu_accelerated: true }
        ])
      }
    }
    loadDockingMethods()
  }, [])

  // Handle PDB file upload
  const handlePdbUpload = (e) => {
    const file = e.target.files?.[0]
    if (!file) return

    const reader = new FileReader()
    reader.onload = (event) => {
      const content = event.target?.result
      if (typeof content === 'string') {
        setPdbData(content)
        setShowViewer(true)
      }
    }
    reader.readAsText(file)
  }

  // Fetch PDB from RCSB
  const handleFetchPdb = async () => {
    if (!pdbId.trim()) return
    
    try {
      const response = await fetch(`https://files.rcsb.org/download/${pdbId.toUpperCase()}.pdb`)
      if (!response.ok) throw new Error('PDB not found')
      const data = await response.text()
      setPdbData(data)
      setShowViewer(true)
    } catch (err) {
      setError(`Failed to fetch PDB ${pdbId}: ${err.message}`)
    }
  }

  const selectMoleculeForViewer = async (smiles) => {
    if (selectedMolecule === smiles) {
      setSelectedMolecule(null)
      setSelectedLigandSdf('')
      return
    }
    setSelectedMolecule(smiles)
    setSelectedLigandSdf('')
    setShowViewer(true)
    setLigandPreparing(true)
    try {
      const response = await generateConformer(smiles)
      setSelectedLigandSdf(response.data.sdf)
    } catch (conformerError) {
      setError(conformerError.response?.data?.detail || 'Could not generate a 3D ligand conformer')
    } finally {
      setLigandPreparing(false)
    }
  }

  const handleFileUpload = (e) => {
    const file = e.target.files?.[0]
    if (!file) return

    const reader = new FileReader()
    reader.onload = (event) => {
      const content = event.target?.result
      if (typeof content === 'string') {
        // Check if it's a CSV file
        const isCSV = file.name.endsWith('.csv') || content.includes(',')
        
        if (isCSV) {
          // Try to parse CSV: extract SMILES column
          const lines = content.split('\n').filter(l => l.trim())
          if (lines.length === 0) return
          
          // Check if first line is header
          const firstLine = lines[0].toLowerCase()
          const hasHeader = firstLine.includes('smiles') || firstLine.includes('molecule') || firstLine.includes('compound')
          
          const dataLines = hasHeader ? lines.slice(1) : lines
          
          // Determine the SMILES column index
          let smilesColIndex = 0
          if (hasHeader) {
            const headers = lines[0].split(',').map(h => h.trim().toLowerCase())
            const smilesIdx = headers.findIndex(h => h === 'smiles' || h === 'molecule' || h === 'canonical_smiles' || h === 'ligand')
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
        } else {
          // Plain text file - one SMILES per line
          setSmilesList(content)
        }
      }
    }
    reader.readAsText(file)
  }

  const handlePredict = async (e) => {
    e.preventDefault()
    if (!smilesList.trim() || !proteinSequence.trim()) return

    setLoading(true)
    setError(null)
    setAffinityResults(null)

    try {
      const smilesArray = smilesList
        .split('\n')
        .map(s => s.trim())
        .filter(s => s.length > 0)
      
      const options = { 
        topK,
        notificationEmail: emailNotify && notificationEmail ? notificationEmail : null
      }
      
      const response = await batchPredictAffinity(proteinSequence, smilesArray, options)
      setAffinityResults(response.data)
      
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
          description: `${selectedMethod} affinity prediction`
        }
        setJobHistory(prev => {
          // Filter out expired jobs and limit to 10
          const now = Date.now()
          const validJobs = prev.filter(j => j.expiresAt > now && j.jobId !== jobId)
          return [newJob, ...validJobs].slice(0, 10)
        })
        
        console.log('📋 Task submitted with Job ID:', jobId)
      }
    } catch (err) {
      setError(err.response?.data?.detail || t('common.error'))
    } finally {
      setLoading(false)
    }
  }

  const handleDownloadResults = () => {
    if (affinityResults?.results) {
      const content = affinityResults.results
        .map(item => `${item.rank}\t${item.smiles}\t${item.affinity_pred_value?.toFixed(3) || 'N/A'}\t${item.affinity_probability_binary?.toFixed(3) || 'N/A'}`)
        .join('\n')
      const blob = new Blob([`Rank\tSMILES\tlog10(IC50)\tBinder Prob\n${content}`], { type: 'text/tab-separated-values' })
      const url = URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      a.download = 'affinity_results.tsv'
      document.body.appendChild(a)
      a.click()
      document.body.removeChild(a)
      URL.revokeObjectURL(url)
    }
  }

  const exampleSmiles = `CC(=O)Oc1ccccc1C(=O)O
Cn1cnc2c1c(=O)n(c(=O)n2C)C
CC(C)Cc1ccc(C(C)C(=O)O)cc1
CC(=O)Nc1ccc(O)cc1
c1ccc2[nH]ccc2c1`

  const exampleProtein = `MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALQKGSRIIMLGQHPHGSDLFRLTYNTNSVPDLKLALQSLLSNYGHLPVVPVAGPATRPVQKLMQRFEALKEFLPLYPGDLFSMVKEMYKMAAYNLGLPVLCRPVESSAWTCLRQYRDQSPLASPGDCVQGTWLDQFRNQTSESQIPWYLQAYRRHVLPVPEKSKWRDQFWEVLGISNPERRNLIRSLPRDPVLTSSLSKSQLESPVRAHAAWYLEHPYLQPQR`

  const getStrengthLabel = (val) => {
    if (val === null || val === undefined) return { label: t('screening.strength.na'), color: 'gray' }
    if (val < -2) return { label: t('screening.strength.veryStrong'), color: 'green' }
    if (val < 0) return { label: t('screening.strength.strong'), color: 'emerald' }
    if (val < 2) return { label: t('screening.strength.moderate'), color: 'yellow' }
    return { label: t('screening.strength.weak'), color: 'red' }
  }

  return (
    <div className="bg-mesh min-h-screen py-12">
      <div className="max-w-5xl mx-auto px-4 sm:px-6 lg:px-8">
        {/* Header */}
        <div className="mb-8">
          <Link to="/tools" className="inline-flex items-center text-gray-600 hover:text-gray-900 mb-4 transition-colors">
            <ArrowLeft className="w-4 h-4 mr-2" />
            {t('common.backToTools')}
          </Link>
          <div className="flex items-center justify-between">
            <div className="flex items-center space-x-4">
              <div className="w-14 h-14 rounded-2xl bg-gradient-to-br from-indigo-500 to-purple-500 flex items-center justify-center shadow-lg">
                <Filter className="w-7 h-7 text-white" />
              </div>
              <div>
                <h1 className="text-3xl font-heading font-bold text-gray-900">{t('screening.title')}</h1>
                <p className="text-gray-600">{t('screening.subtitle')}</p>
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

        {/* Protein Structure Viewer */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          className="card p-6 mb-6"
        >
          <div className="flex items-center justify-between mb-4">
            <div className="flex items-center space-x-3">
              <Box className="w-5 h-5 text-indigo-600" />
              <h3 className="font-semibold text-gray-900">{t('screening.structureViewer') || 'Protein Structure Viewer'}</h3>
            </div>
            <button
              type="button"
              onClick={() => setShowViewer(!showViewer)}
              className="text-sm text-gray-500 hover:text-gray-700 flex items-center space-x-1"
            >
              {showViewer ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
              <span>{showViewer ? 'Hide' : 'Show'}</span>
            </button>
          </div>

          {/* PDB Input */}
          <div className="flex flex-wrap gap-4 mb-4">
            <div className="flex-1 min-w-[200px]">
              <label className="block text-sm font-medium text-gray-700 mb-2">
                {t('screening.pdbId') || 'PDB ID'}
              </label>
              <div className="flex space-x-2">
                <input
                  type="text"
                  value={pdbId}
                  onChange={(e) => setPdbId(e.target.value.toUpperCase())}
                  placeholder="e.g., 1ABC"
                  className="input-field flex-1"
                  maxLength={4}
                />
                <button
                  type="button"
                  onClick={handleFetchPdb}
                  disabled={!pdbId.trim()}
                  className={cn(
                    "px-4 py-2 rounded-lg font-medium transition-colors",
                    pdbId.trim() ? "bg-indigo-600 text-white hover:bg-indigo-700" : "bg-gray-200 text-gray-400 cursor-not-allowed"
                  )}
                >
                  {t('common.load') || 'Load'}
                </button>
              </div>
            </div>
            <div className="flex-1 min-w-[200px]">
              <label className="block text-sm font-medium text-gray-700 mb-2">
                {t('screening.uploadPdb') || 'Upload PDB File'}
              </label>
              <label className="flex items-center justify-center space-x-2 px-4 py-2 border-2 border-dashed border-gray-300 rounded-lg cursor-pointer hover:border-indigo-400 hover:bg-indigo-50 transition-colors">
                <Upload className="w-4 h-4 text-gray-400" />
                <span className="text-sm text-gray-600">{t('common.chooseFile') || 'Choose file'}</span>
                <input
                  type="file"
                  accept=".pdb,.ent"
                  onChange={handlePdbUpload}
                  className="sr-only"
                />
              </label>
            </div>
          </div>

          {/* MolStar Viewer */}
          <AnimatePresence>
            {showViewer && (pdbData || pdbId) && (
              <motion.div
                initial={{ opacity: 0, height: 0 }}
                animate={{ opacity: 1, height: 'auto' }}
                exit={{ opacity: 0, height: 0 }}
                className="overflow-hidden"
              >
                <MolStarViewer
                  pdbId={pdbData ? null : pdbId}
                  pdbData={pdbData}
                  ligands={selectedLigandSdf ? [{ sdf: selectedLigandSdf, name: 'Selected ligand' }] : []}
                  height={400}
                  showControls={true}
                  onError={(err) => setError(err.message)}
                  className="rounded-xl overflow-hidden border border-gray-200"
                />
                {selectedMolecule && (
                  <div className="mt-2 p-2 bg-green-50 border border-green-200 rounded-lg text-sm text-green-700">
                    <span className="font-medium">{t('screening.selectedLigand') || 'Selected Ligand'}:</span>{' '}
                    <code className="font-mono text-xs">{selectedMolecule.length > 50 ? selectedMolecule.slice(0, 50) + '...' : selectedMolecule}</code>
                    {ligandPreparing && <Loader2 className="ml-2 inline h-3.5 w-3.5 animate-spin" />}
                  </div>
                )}
              </motion.div>
            )}
          </AnimatePresence>

          {!pdbData && !pdbId && (
            <div className="text-center py-8 text-gray-400">
              <Box className="w-12 h-12 mx-auto mb-2 opacity-50" />
              <p className="text-sm">{t('screening.loadPdbHint') || 'Enter a PDB ID or upload a PDB file to visualize the protein structure'}</p>
            </div>
          )}
        </motion.div>

        {/* Docking Method Selection */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.1 }}
          className="card p-6 mb-6"
        >
          <div className="flex items-center justify-between mb-4">
            <div className="flex items-center space-x-3">
              <Settings2 className="w-5 h-5 text-purple-600" />
              <h3 className="font-semibold text-gray-900">{t('screening.dockingMethod') || 'Docking Method'}</h3>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            {(dockingMethods.length > 0 ? dockingMethods : [
              { name: 'boltz2', description: 'Boltz2 Affinity Prediction', available: boltz2Available, gpu_accelerated: true },
              { name: 'vina', description: 'AutoDock Vina', available: false, gpu_accelerated: false },
              { name: 'diffdock', description: 'DiffDock ML Docking', available: false, gpu_accelerated: true }
            ]).map((method) => (
              <button
                key={method.name}
                type="button"
                onClick={() => method.available && setSelectedMethod(method.name)}
                className={cn(
                  "relative p-4 rounded-xl border-2 text-left transition-all",
                  selectedMethod === method.name
                    ? "border-purple-500 bg-purple-50"
                    : method.available
                      ? "border-gray-200 hover:border-purple-300 hover:bg-purple-50/50"
                      : "border-gray-100 bg-gray-50 cursor-not-allowed opacity-60"
                )}
                disabled={!method.available}
              >
                <div className="flex items-start justify-between">
                  <div>
                    <div className="font-semibold text-gray-900 capitalize">{method.name}</div>
                    <div className="text-xs text-gray-500 mt-1">{method.description}</div>
                  </div>
                  {selectedMethod === method.name && (
                    <div className="w-5 h-5 rounded-full bg-purple-500 flex items-center justify-center">
                      <CheckCircle className="w-3 h-3 text-white" />
                    </div>
                  )}
                </div>
                <div className="flex items-center space-x-2 mt-3">
                  {method.gpu_accelerated && (
                    <span className="px-2 py-0.5 text-[10px] font-medium rounded-full bg-green-100 text-green-700">
                      GPU
                    </span>
                  )}
                  <span className={cn(
                    "px-2 py-0.5 text-[10px] font-medium rounded-full",
                    method.available ? "bg-green-100 text-green-700" : "bg-gray-200 text-gray-500"
                  )}>
                    {method.available ? t('common.available') : t('common.notInstalled')}
                  </span>
                </div>
              </button>
            ))}
          </div>
        </motion.div>

        {/* Input Form */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          className="card p-6 mb-6"
        >
          <form onSubmit={handlePredict}>
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              {/* Left: SMILES input */}
              <div>
                <div className="flex items-center justify-between mb-2">
                  <label className="block text-sm font-medium text-gray-700">
                    {t('screening.smilesInput')}
                  </label>
                  <div className="flex items-center space-x-2">
                    <DrawMoleculeButton 
                      onSmilesSelected={(smiles) => setSmilesList(prev => prev ? prev + '\n' + smiles : smiles)}
                    >
                      {t('screening.drawMolecule', 'Draw')}
                    </DrawMoleculeButton>
                    <label className="flex items-center space-x-2 px-3 py-1.5 text-sm bg-gray-100 hover:bg-gray-200 rounded-lg cursor-pointer transition-colors">
                      <Upload className="w-4 h-4" />
                      <span>{t('screening.uploadCsv')}</span>
                      <input
                        type="file"
                        accept=".smi,.txt,.csv"
                        onChange={handleFileUpload}
                        className="sr-only"
                      />
                    </label>
                  </div>
                </div>
                <textarea
                  value={smilesList}
                  onChange={(e) => setSmilesList(e.target.value)}
                  placeholder="CC(=O)Oc1ccccc1C(=O)O&#10;Cn1cnc2c1c(=O)n(c(=O)n2C)C&#10;..."
                  className="input-field font-mono min-h-[200px]"
                  rows={8}
                />
                <div className="mt-2 flex items-center justify-between">
                  <button
                    type="button"
                    onClick={() => setSmilesList(exampleSmiles)}
                    className="text-sm text-primary-600 hover:text-primary-700"
                  >
                    {t('screening.loadExampleCompounds')}
                  </button>
                  <span className="text-xs text-gray-500">
                    {t('screening.csvHint')}
                  </span>
                </div>
              </div>

              {/* Right: Protein Sequence */}
              <div className="space-y-6">
                <div>
                  <label className="block text-sm font-medium text-gray-700 mb-2">
                    {t('screening.proteinSequence')}
                  </label>
                  <textarea
                    value={proteinSequence}
                    onChange={(e) => setProteinSequence(e.target.value)}
                    placeholder={t('screening.proteinPlaceholder')}
                    className="input-field font-mono min-h-[120px]"
                    rows={4}
                  />
                  <button
                    type="button"
                    onClick={() => setProteinSequence(exampleProtein)}
                    className="mt-2 text-sm text-primary-600 hover:text-primary-700"
                  >
                    {t('screening.loadExampleProtein')}
                  </button>
                </div>

                {/* Docking Method Info */}
                <div className="bg-blue-50 border border-blue-200 rounded-lg p-4">
                  <h4 className="font-medium text-blue-900 mb-2 flex items-center">
                    <Dna className="w-4 h-4 mr-2" />
                    {selectedMethod === 'boltz2' ? t('screening.boltz2Info.title') : 
                     selectedMethod === 'vina' ? 'AutoDock Vina' : 'DiffDock'}
                  </h4>
                  {selectedMethod === 'boltz2' ? (
                    <ul className="text-sm text-blue-800 space-y-1">
                      <li>• {t('screening.boltz2Info.point1')}</li>
                      <li>• {t('screening.boltz2Info.point2')}</li>
                      <li>• {t('screening.boltz2Info.point3')}</li>
                    </ul>
                  ) : selectedMethod === 'vina' ? (
                    <>
                      <ul className="text-sm text-blue-800 space-y-1 mb-3">
                        <li>• {t('screening.vinaInfo.point1')}</li>
                        <li>• {t('screening.vinaInfo.point2')}</li>
                        <li>• {t('screening.vinaInfo.point3')}</li>
                        <li>• {t('screening.vinaInfo.point4')}</li>
                      </ul>
                      <div className="mt-2 p-2 bg-white/50 rounded text-xs">
                        <p className="font-medium text-blue-900 mb-1">{t('screening.vinaInfo.examples')}:</p>
                        <p className="text-blue-700">PDB ID: <code className="bg-blue-100 px-1 rounded">1HSG</code> (HIV-1 Protease)</p>
                        <p className="text-blue-700">PDB ID: <code className="bg-blue-100 px-1 rounded">6LU7</code> (SARS-CoV-2 Mpro)</p>
                      </div>
                    </>
                  ) : (
                    <>
                      <ul className="text-sm text-blue-800 space-y-1 mb-3">
                        <li>• {t('screening.diffdockInfo.point1')}</li>
                        <li>• {t('screening.diffdockInfo.point2')}</li>
                        <li>• {t('screening.diffdockInfo.point3')}</li>
                        <li>• {t('screening.diffdockInfo.point4')}</li>
                      </ul>
                    </>
                  )}
                </div>

                {/* Top K */}
                <div>
                  <label className="block text-sm font-medium text-gray-700 mb-2">
                    {t('screening.topResults')}: {topK}
                  </label>
                  <input
                    type="range"
                    min="10"
                    max="100"
                    step="10"
                    value={topK}
                    onChange={(e) => setTopK(parseInt(e.target.value))}
                    className="w-full"
                  />
                </div>
                
                {/* Email Notification */}
                <div className="bg-purple-50 border border-purple-200 rounded-lg p-4">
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
              </div>
            </div>

            <button
              type="submit"
              disabled={!smilesList.trim() || !proteinSequence.trim() || loading || !boltz2Available}
              className={cn(
                "btn-primary w-full mt-6 flex items-center justify-center space-x-2",
                (!smilesList.trim() || !proteinSequence.trim() || loading || !boltz2Available) && "opacity-50 cursor-not-allowed"
              )}
            >
              {loading ? (
                <>
                  <Loader2 className="w-5 h-5 animate-spin" />
                  <span>{t('screening.predictingAffinity')}</span>
                </>
              ) : (
                <>
                  <Dna className="w-5 h-5" />
                  <span>{t('screening.predictAffinity')}</span>
                </>
              )}
            </button>
            
            {/* Loading Progress Indicator - VirtualScreening takes a long time */}
            {loading && (
              <motion.div
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                className="mt-4 p-4 bg-indigo-50 border border-indigo-200 rounded-xl"
              >
                <div className="flex items-center space-x-3">
                  <Loader2 className="w-5 h-5 text-indigo-500 animate-spin" />
                  <div className="flex-1">
                    <p className="text-sm font-medium text-indigo-800">
                      {t('progress.running')}
                    </p>
                    <p className="text-xs text-indigo-600 mt-1">
                      {t('screening.boltz2Info.description')}
                    </p>
                    <p className="text-xs text-indigo-600">
                      ⏱️ {t('screening.estimatedTime')}: 2-10 {t('screening.minutes')}
                    </p>
                  </div>
                </div>
                <div className="mt-3 h-2 bg-indigo-200 rounded-full overflow-hidden">
                  <motion.div
                    className="h-full bg-gradient-to-r from-indigo-400 via-indigo-500 to-indigo-400"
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

        {/* Affinity Results */}
        {affinityResults && affinityResults.results && (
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
                    <p className="text-sm font-medium text-green-800">{t('screening.resultsReady') || 'Results ready for download'}</p>
                    {resultExpiry && (
                      <p className="text-xs text-green-600 flex items-center">
                        <Clock className="w-3 h-3 mr-1" />
                        {t('screening.expiresIn') || 'Available until'}: {new Date(resultExpiry).toLocaleString()}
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
                    <span>{t('common.download')} TSV</span>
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
            
            <div className="px-6 py-4 bg-gradient-to-r from-indigo-50 to-purple-50 border-b border-gray-200">
              <div>
                <h3 className="font-semibold text-gray-900 flex items-center">
                  <Dna className="w-5 h-5 mr-2 text-indigo-600" />
                  {t('screening.affinityResults')}
                </h3>
                <p className="text-sm text-gray-500">
                  {t('screening.processedSuccess', { success: affinityResults.successful, total: affinityResults.total_ligands })}
                </p>
              </div>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full">
                <thead className="bg-gray-50 border-b border-gray-200">
                  <tr>
                    <th className="text-left px-6 py-3 text-xs font-semibold text-gray-500 uppercase tracking-wider">{t('screening.columns.rank')}</th>
                    <th className="text-left px-6 py-3 text-xs font-semibold text-gray-500 uppercase tracking-wider">{t('screening.columns.smiles')}</th>
                    <th className="text-left px-6 py-3 text-xs font-semibold text-gray-500 uppercase tracking-wider">
                      {t('screening.columns.log10IC50')}
                      <span className="block text-[10px] font-normal normal-case">μM, lower = better</span>
                    </th>
                    <th className="text-left px-6 py-3 text-xs font-semibold text-gray-500 uppercase tracking-wider">
                      {t('screening.columns.binderProb')}
                      <span className="block text-[10px] font-normal normal-case">0-1 scale</span>
                    </th>
                    <th className="text-left px-6 py-3 text-xs font-semibold text-gray-500 uppercase tracking-wider">{t('screening.columns.strength')}</th>
                    <th className="px-6 py-3"></th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-gray-100">
                  {affinityResults.results.map((item, index) => {
                    const strength = getStrengthLabel(item.affinity_pred_value)
                    const isSelected = selectedMolecule === item.smiles
                    
                    return (
                      <tr 
                        key={index} 
                        className={cn(
                          "hover:bg-gray-50 cursor-pointer transition-colors",
                          isSelected && "bg-indigo-50 hover:bg-indigo-100"
                        )}
                        onClick={() => selectMoleculeForViewer(item.smiles)}
                      >
                        <td className="px-6 py-4">
                          <span className={cn(
                            "inline-flex items-center justify-center w-8 h-8 rounded-full font-semibold text-sm",
                            index < 3 ? "bg-indigo-100 text-indigo-700" : "bg-gray-100 text-gray-600"
                          )}>
                            {item.rank}
                          </span>
                        </td>
                        <td className="px-6 py-4">
                          <code className="text-sm font-mono text-gray-600 break-all max-w-[200px] block">
                            {item.smiles.length > 50 ? item.smiles.slice(0, 50) + '...' : item.smiles}
                          </code>
                        </td>
                        <td className="px-6 py-4">
                          <span className="text-sm font-medium text-gray-900">
                            {item.affinity_pred_value?.toFixed(2) || 'N/A'}
                          </span>
                        </td>
                        <td className="px-6 py-4">
                          <div className="flex items-center space-x-2">
                            <div className="w-16 h-2 bg-gray-200 rounded-full overflow-hidden">
                              <div 
                                className="h-full bg-gradient-to-r from-green-500 to-emerald-500 rounded-full"
                                style={{ width: `${(item.affinity_probability_binary || 0) * 100}%` }}
                              />
                            </div>
                            <span className="text-sm text-gray-600">
                              {item.affinity_probability_binary?.toFixed(2) || 'N/A'}
                            </span>
                          </div>
                        </td>
                        <td className="px-6 py-4">
                          <span className={cn(
                            "px-2 py-1 rounded-full text-xs font-medium",
                            strength.color === 'green' && "bg-green-100 text-green-700",
                            strength.color === 'emerald' && "bg-emerald-100 text-emerald-700",
                            strength.color === 'yellow' && "bg-yellow-100 text-yellow-700",
                            strength.color === 'red' && "bg-red-100 text-red-700",
                            strength.color === 'gray' && "bg-gray-100 text-gray-600"
                          )}>
                            {strength.label}
                          </span>
                        </td>
                        <td className="px-6 py-4">
                          <div className="flex items-center space-x-1">
                            {(pdbData || pdbId) && (
                              <button
                                onClick={(e) => {
                                  e.stopPropagation()
                                  selectMoleculeForViewer(item.smiles)
                                }}
                                className={cn(
                                  "p-2 rounded-lg transition-colors",
                                  isSelected ? "bg-indigo-200 text-indigo-700" : "hover:bg-gray-200"
                                )}
                                title={t('screening.visualize') || 'Visualize in 3D'}
                              >
                                <Eye className="w-4 h-4" />
                              </button>
                            )}
                            <button
                              onClick={(e) => {
                                e.stopPropagation()
                                navigator.clipboard.writeText(item.smiles)
                              }}
                              className="p-2 hover:bg-gray-200 rounded-lg transition-colors"
                              title={t('common.copy')}
                            >
                              <Copy className="w-4 h-4 text-gray-500" />
                            </button>
                          </div>
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          </motion.div>
        )}
      </div>
    </div>
  )
}
