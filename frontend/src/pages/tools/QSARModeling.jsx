import { useEffect, useMemo, useState } from 'react'
import { motion } from 'framer-motion'
import { Link } from 'react-router-dom'
import { useTranslation } from 'react-i18next'
import {
  AlertCircle,
  ArrowLeft,
  BarChart3,
  CheckCircle,
  Download,
  FileText,
  Info,
  LineChart,
  Loader2,
  RotateCcw,
  Settings2,
  Square,
  Table,
  Trash2,
  Upload,
} from 'lucide-react'
import api, { deleteUserQSARModel, getUserQSARModels, predictWithUserQSARModel, trainQSARModel } from '../../lib/api'
import { cn } from '../../lib/utils'

const sampleCsv = `SMILES,pIC50
CC(=O)Oc1ccccc1C(=O)O,5.2
CC(C)Cc1ccc(cc1)C(C)C(=O)O,6.1
CN1C=NC2=C1C(=O)N(C(=O)N2C)C,4.8
CCN(CC)CCOC(=O)c1ccc(N)cc1,5.7
CC(C)NCC(O)COc1cccc2ccccc12,6.4
COc1ccc2[nH]cc(CCN)c2c1,5.9
CCOC(=O)c1cncn1C,4.6
CC(C)(C)NCC(O)c1ccc(O)c(CO)c1,6.8
CC(C)Cc1ccc(O)cc1,5.3
CC1=C(C(=O)NC(=O)N1)N,4.9
CCOC(=O)N1CCC(CC1)N2CCCCC2,6.0
CCN1C(=O)NC(c2ccccc2)C1=O,5.5
CCOC(=O)c1ccc(O)cc1,5.1
CCN(CC)C(=O)c1ccccc1,5.8
COc1ccccc1O,4.7
CC(C)NCC(O)c1ccc(O)cc1,6.6
CCOc1ccc(CCN)cc1,5.4
COc1ccc(CN)cc1,4.9
CC(C)c1ccc(O)cc1,5.0
CCOC(=O)c1ccccc1O,5.2
CCN(CC)CCOc1ccccc1,5.6
CC(C)(C)c1ccc(O)cc1,5.3
COc1ccc2ccccc2c1,5.7
CC(=O)Nc1ccc(O)cc1,4.8
CC(C)COc1ccccc1,5.1
CCN(CC)c1ccccc1,5.4
COc1cc(C)ccc1O,4.9
CC(C)NCC(O)c1ccccc1,6.2
CCOC(=O)c1ccncc1,5.5
CCN1CCCCC1,4.6
COc1ccc(C(=O)O)cc1,5.0
CC(C)c1ccccc1O,5.2`

function parseCsv(text) {
  const rows = []
  let row = []
  let cell = ''
  let inQuotes = false

  for (let i = 0; i < text.length; i += 1) {
    const char = text[i]
    const next = text[i + 1]

    if (char === '"') {
      if (inQuotes && next === '"') {
        cell += '"'
        i += 1
      } else {
        inQuotes = !inQuotes
      }
    } else if (char === ',' && !inQuotes) {
      row.push(cell.trim())
      cell = ''
    } else if ((char === '\n' || char === '\r') && !inQuotes) {
      if (char === '\r' && next === '\n') i += 1
      row.push(cell.trim())
      if (row.some((value) => value !== '')) rows.push(row)
      row = []
      cell = ''
    } else {
      cell += char
    }
  }

  row.push(cell.trim())
  if (row.some((value) => value !== '')) rows.push(row)
  if (rows.length < 2) return { headers: [], dataRows: [] }
  return { headers: rows[0].map((h, i) => h || `Column ${i + 1}`), dataRows: rows.slice(1) }
}

function formatMetric(value) {
  if (typeof value !== 'number' || Number.isNaN(value)) return '-'
  if (Math.abs(value) >= 100) return value.toFixed(1)
  if (Math.abs(value) >= 10) return value.toFixed(2)
  return value.toFixed(3)
}

export default function QSARModeling() {
  const { i18n } = useTranslation()
  const isZh = i18n.language?.startsWith('zh')
  const text = {
    back: isZh ? '返回工具' : 'Back to Tools',
    title: isZh ? '自定义QSAR建模' : 'Custom QSAR Modeling',
    subtitle: isZh ? '上传自己的SMILES-性质数据，基于Ouroboros_M1c特征训练QSAR模型并评估测试集表现' : 'Upload your own SMILES-property data, train a QSAR model with Ouroboros_M1c representations, and evaluate held-out test performance',
    uploadTitle: isZh ? '上传训练数据' : 'Upload Training Data',
    uploadHint: isZh ? 'CSV第一行应为表头，至少包含SMILES列和数值标签列。后端会先做skeleton scaffold划分，再用Ouroboros_M1c训练QSAR。' : 'The first CSV row should be a header with a SMILES column and a numeric label column. The backend performs skeleton scaffold partitioning before training with Ouroboros_M1c.',
    chooseFile: isZh ? '选择CSV文件' : 'Choose CSV File',
    loadExample: isZh ? '加载示例' : 'Load Example',
    smilesColumn: isZh ? 'SMILES列' : 'SMILES Column',
    labelColumn: isZh ? '标签列' : 'Label Column',
    validRows: isZh ? '可训练行数' : 'Trainable Rows',
    skippedRows: isZh ? '跳过行数' : 'Skipped Rows',
    settings: isZh ? '训练设置' : 'Training Settings',
    modelName: isZh ? '任务名称' : 'Run Name',
    taskType: isZh ? '任务类型' : 'Task Type',
    auto: isZh ? '自动判断' : 'Auto',
    regression: isZh ? '回归' : 'Regression',
    classification: isZh ? '分类' : 'Classification',
    metric: isZh ? '验证指标' : 'Validation Metric',
    epochs: isZh ? '训练轮数' : 'Training Epochs',
    partition: isZh ? '数据划分' : 'Data Partition',
    train: isZh ? '开始训练QSAR模型' : 'Train QSAR Model',
    training: isZh ? '训练中' : 'Training',
    cancelTask: isZh ? '取消任务' : 'Cancel job',

    minRows: isZh ? '至少需要30行可训练数据' : 'At least 30 trainable rows are required',
    results: isZh ? '训练结果' : 'Training Results',
    dataset: isZh ? '数据集' : 'Dataset',
    trainSize: isZh ? '训练集' : 'Train Set',
    testSet: isZh ? '测试集' : 'Test Set',
    invalid: isZh ? '无效SMILES' : 'Invalid SMILES',
    download: isZh ? '下载CSV' : 'Download CSV',
    clear: isZh ? '清除结果' : 'Clear results',
    predictions: isZh ? '测试集预测' : 'Test Predictions',
    job: isZh ? '任务ID' : 'Job ID',
    jobs: isZh ? '查看任务' : 'View Jobs',
    noFile: isZh ? '尚未上传数据' : 'No data uploaded yet',
    library: isZh ? '我的QSAR模型库' : 'My QSAR Model Library',
    noModels: isZh ? '训练成功的模型会出现在这里' : 'Successfully trained models will appear here',
    selectModel: isZh ? '选择模型' : 'Select Model',
    predictInput: isZh ? '待预测SMILES' : 'SMILES to Predict',
    predictHint: isZh ? '每行一个SMILES，最多5000个' : 'One SMILES per line, up to 5000',
    predict: isZh ? '使用该模型预测' : 'Predict with Model',
    predicting: isZh ? '预测中...' : 'Predicting...',
    deleteModel: isZh ? '删除模型' : 'Delete Model',
    modelCreated: isZh ? '创建时间' : 'Created',
    modelMetric: isZh ? '指标' : 'Metric',
    predictionResults: isZh ? '复用预测结果' : 'Reuse Prediction Results',
  }

  const [fileName, setFileName] = useState('')
  const [headers, setHeaders] = useState([])
  const [dataRows, setDataRows] = useState([])
  const [smilesColumn, setSmilesColumn] = useState('')
  const [labelColumn, setLabelColumn] = useState('')
  const [modelName, setModelName] = useState('UserQSAR')
  const [taskType, setTaskType] = useState('auto')
  const [metric, setMetric] = useState('SPEARMANR')
  const [epochs, setEpochs] = useState(120)
  const [loading, setLoading] = useState(false)
  const [activeJobId, setActiveJobId] = useState(null)
  const [jobProgress, setJobProgress] = useState(0)
  const [error, setError] = useState(null)
  const [results, setResults] = useState(null)
  const [models, setModels] = useState([])
  const [modelsLoading, setModelsLoading] = useState(false)
  const [selectedModelId, setSelectedModelId] = useState('')
  const [predictText, setPredictText] = useState('CC(=O)Oc1ccccc1C(=O)O')
  const [predictLoading, setPredictLoading] = useState(false)
  const [predictResults, setPredictResults] = useState(null)

  const loadModels = async () => {
    setModelsLoading(true)
    try {
      const response = await getUserQSARModels()
      const nextModels = response.data.models || []
      setModels(nextModels)
      if (!selectedModelId && nextModels.length > 0) setSelectedModelId(nextModels[0].id)
    } catch (err) {
      console.warn('Failed to load user QSAR models:', err)
    } finally {
      setModelsLoading(false)
    }
  }

  useEffect(() => {
    loadModels()
  }, [])

  const applyCsv = (name, content) => {
    const parsed = parseCsv(content)
    setFileName(name)
    setHeaders(parsed.headers)
    setDataRows(parsed.dataRows)
    setResults(null)
    setError(null)

    const lowerHeaders = parsed.headers.map((h) => h.toLowerCase())
    const smilesIdx = lowerHeaders.findIndex((h) => ['smiles', 'canonical_smiles', 'molecule'].includes(h))
    const labelIdx = lowerHeaders.findIndex((h, idx) => idx !== smilesIdx && ['label', 'activity', 'pchembl', 'pic50', 'ic50', 'target', 'y'].includes(h))
    setSmilesColumn(String(smilesIdx >= 0 ? smilesIdx : 0))
    setLabelColumn(String(labelIdx >= 0 ? labelIdx : Math.min(1, Math.max(0, parsed.headers.length - 1))))
  }

  const handleFileUpload = (event) => {
    const file = event.target.files?.[0]
    if (!file) return
    const reader = new FileReader()
    reader.onload = (e) => applyCsv(file.name, String(e.target?.result || ''))
    reader.readAsText(file)
  }

  const trainingRows = useMemo(() => {
    if (!headers.length || smilesColumn === '' || labelColumn === '') return []
    const smilesIdx = Number(smilesColumn)
    const labelIdx = Number(labelColumn)
    return dataRows
      .map((row) => ({ smiles: row[smilesIdx] || '', label: Number(row[labelIdx]) }))
      .filter((row) => row.smiles.trim() && Number.isFinite(row.label))
  }, [headers, dataRows, smilesColumn, labelColumn])

  const skippedRows = Math.max(0, dataRows.length - trainingRows.length)

  const waitForJob = async (jobId) => {
    while (true) {
      const response = await api.get(`/jobs/${jobId}`)
      const job = response.data
      setJobProgress(Number(job.progress || 0))
      if (job.status === 'completed') return job.result || {}
      if (job.status === 'failed' || job.status === 'cancelled') {
        throw new Error(job.error || (job.status === 'cancelled' ? text.cancelTask : 'Training failed'))
      }
      await new Promise((resolve) => window.setTimeout(resolve, 2000))
    }
  }

  const cancelActiveJob = async () => {
    if (!activeJobId) return
    await api.post(`/jobs/${activeJobId}/cancel`)
  }

  const handleTrain = async (event) => {

    event.preventDefault()
    if (trainingRows.length < 30) {
      setError(text.minRows)
      return
    }

    setLoading(true)
    setError(null)
    setResults(null)
    try {
      const response = await trainQSARModel({
        model_name: modelName,
        task_type: taskType,
        rows: trainingRows,
        metric,
        partition_method: 'skeleton',
        epochs: Number(epochs),
        random_seed: 1207,
      })
      let trainingResult = response.data
      if (trainingResult.status === 'queued') {
        setActiveJobId(trainingResult.job_id)
        setJobProgress(0)
        trainingResult = await waitForJob(trainingResult.job_id)
      }
      if (trainingResult.status === 'error') {
        setError((trainingResult.error || 'Training failed').split('\n')[0])
      } else {
        setResults(trainingResult)
        await loadModels()
        if (trainingResult.user_model_id) setSelectedModelId(trainingResult.user_model_id)
      }
    } catch (err) {
      setError(err.response?.data?.detail || err.message || 'Training failed')
    } finally {
      setLoading(false)
      setActiveJobId(null)
      setJobProgress(0)
    }
  }

  const downloadBlob = async (downloadUrl, filename) => {
    if (!downloadUrl) return
    const url = downloadUrl.startsWith('/api') ? downloadUrl.slice(4) : downloadUrl
    const response = await api.get(url, { responseType: 'blob' })
    const blobUrl = URL.createObjectURL(response.data)
    const a = document.createElement('a')
    a.href = blobUrl
    a.download = filename
    document.body.appendChild(a)
    a.click()
    document.body.removeChild(a)
    URL.revokeObjectURL(blobUrl)
  }

  const handleDownload = async () => {
    await downloadBlob(results?.download_url, `qsar_training_${results?.job_id || 'results'}.csv`)
  }

  const handlePredict = async () => {
    const smilesList = predictText.split(/\r?\n/).map((line) => line.trim()).filter(Boolean)
    if (!selectedModelId || smilesList.length === 0) return
    setPredictLoading(true)
    setError(null)
    setPredictResults(null)
    try {
      const response = await predictWithUserQSARModel(selectedModelId, smilesList)
      if (response.data.status === 'error') {
        setError((response.data.error || 'Prediction failed').split('\n')[0])
      } else {
        setPredictResults(response.data)
      }
    } catch (err) {
      setError(err.response?.data?.detail || err.message || 'Prediction failed')
    } finally {
      setPredictLoading(false)
    }
  }

  const handleDeleteModel = async () => {
    if (!selectedModelId) return
    if (!window.confirm(text.deleteModel + '?')) return
    await deleteUserQSARModel(selectedModelId)
    setSelectedModelId('')
    setPredictResults(null)
    await loadModels()
  }

  const selectedModel = models.find((model) => model.id === selectedModelId)
  const metricEntries = Object.entries(results?.metrics || {})

  return (
    <div className="bg-mesh min-h-screen py-12">
      <div className="max-w-5xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="mb-8">
          <Link to="/tools" className="inline-flex items-center text-gray-600 hover:text-gray-900 mb-4 transition-colors">
            <ArrowLeft className="w-4 h-4 mr-2" />
            {text.back}
          </Link>
          <div className="flex items-center space-x-4">
            <div className="w-14 h-14 rounded-2xl bg-gradient-to-br from-teal-500 to-blue-500 flex items-center justify-center shadow-lg">
              <LineChart className="w-7 h-7 text-white" />
            </div>
            <div>
              <h1 className="text-3xl font-heading font-bold text-gray-900">{text.title}</h1>
              <p className="text-gray-600 max-w-3xl">{text.subtitle}</p>
            </div>
          </div>
        </div>

        <form onSubmit={handleTrain}>
          <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} className="card p-6 mb-6">
            <div className="flex items-start justify-between gap-4 mb-5">
              <div>
                <h2 className="text-lg font-semibold text-gray-900 flex items-center">
                  <FileText className="w-5 h-5 mr-2 text-primary-600" />
                  {text.uploadTitle}
                </h2>
                <p className="text-sm text-gray-600 mt-1 max-w-3xl">{text.uploadHint}</p>
              </div>
              <button type="button" onClick={() => applyCsv('example_qsar.csv', sampleCsv)} className="px-3 py-2 text-sm bg-gray-100 hover:bg-gray-200 rounded-lg transition-colors whitespace-nowrap">
                {text.loadExample}
              </button>
            </div>

            <div className="p-4 border-2 border-dashed border-gray-200 rounded-xl bg-gray-50 mb-5">
              <label className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 cursor-pointer">
                <div className="flex items-center space-x-3">
                  <div className="w-10 h-10 rounded-xl bg-white border border-gray-200 flex items-center justify-center">
                    <Upload className="w-5 h-5 text-gray-500" />
                  </div>
                  <div>
                    <p className="text-sm font-medium text-gray-900">{fileName || text.noFile}</p>
                    <p className="text-xs text-gray-500">CSV, TXT</p>
                  </div>
                </div>
                <span className="btn-primary text-sm inline-flex justify-center">{text.chooseFile}</span>
                <input type="file" accept=".csv,.txt" onChange={handleFileUpload} className="sr-only" />
              </label>
            </div>

            {headers.length > 0 && (
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <div>
                  <label className="block text-sm font-medium text-gray-700 mb-2">{text.smilesColumn}</label>
                  <select value={smilesColumn} onChange={(e) => setSmilesColumn(e.target.value)} className="input-field">
                    {headers.map((header, idx) => <option key={`${header}-${idx}`} value={idx}>{header}</option>)}
                  </select>
                </div>
                <div>
                  <label className="block text-sm font-medium text-gray-700 mb-2">{text.labelColumn}</label>
                  <select value={labelColumn} onChange={(e) => setLabelColumn(e.target.value)} className="input-field">
                    {headers.map((header, idx) => <option key={`${header}-${idx}`} value={idx}>{header}</option>)}
                  </select>
                </div>
              </div>
            )}

            {headers.length > 0 && (
              <div className="grid grid-cols-2 gap-3 mt-5">
                <div className="p-3 bg-green-50 border border-green-100 rounded-xl">
                  <p className="text-xs text-green-700">{text.validRows}</p>
                  <p className="text-2xl font-semibold text-green-900">{trainingRows.length}</p>
                </div>
                <div className="p-3 bg-yellow-50 border border-yellow-100 rounded-xl">
                  <p className="text-xs text-yellow-700">{text.skippedRows}</p>
                  <p className="text-2xl font-semibold text-yellow-900">{skippedRows}</p>
                </div>
              </div>
            )}
          </motion.div>

          <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.05 }} className="card p-6 mb-6">
            <h2 className="text-lg font-semibold text-gray-900 flex items-center mb-5">
              <Settings2 className="w-5 h-5 mr-2 text-primary-600" />
              {text.settings}
            </h2>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <div>
                <label className="block text-sm font-medium text-gray-700 mb-2">{text.modelName}</label>
                <input value={modelName} onChange={(e) => setModelName(e.target.value)} className="input-field" />
              </div>
              <div>
                <label className="block text-sm font-medium text-gray-700 mb-2">{text.taskType}</label>
                <select value={taskType} onChange={(e) => setTaskType(e.target.value)} className="input-field">
                  <option value="auto">{text.auto}</option>
                  <option value="regression">{text.regression}</option>
                  <option value="classification">{text.classification}</option>
                </select>
              </div>
              <div>
                <label className="block text-sm font-medium text-gray-700 mb-2">Ouroboros Model</label>
                <input value="Ouroboros_M1c" disabled className="input-field bg-gray-50 text-gray-500" />
              </div>
              <div>
                <label className="block text-sm font-medium text-gray-700 mb-2">{text.partition}</label>
                <input value="skeleton scaffold split (test 30%, valid 10%)" disabled className="input-field bg-gray-50 text-gray-500" />
              </div>
              <div>
                <label className="block text-sm font-medium text-gray-700 mb-2">{text.metric}</label>
                <select value={metric} onChange={(e) => setMetric(e.target.value)} className="input-field">
                  <option value="SPEARMANR">SPEARMANR</option>
                  <option value="RMSE">RMSE</option>
                  <option value="AUROC">AUROC</option>
                  <option value="ACC">ACC</option>
                </select>
              </div>
              <div>
                <label className="block text-sm font-medium text-gray-700 mb-2">{text.epochs}</label>
                <input type="number" min="10" max="2000" step="10" value={epochs} onChange={(e) => setEpochs(e.target.value)} className="input-field" />
              </div>
            </div>

            <div className="mt-5 p-4 bg-blue-50 border border-blue-200 rounded-xl flex items-start space-x-3">
              <Info className="w-5 h-5 text-blue-500 flex-shrink-0 mt-0.5" />
              <p className="text-sm text-blue-700">{isZh ? '这个训练任务会计入重型任务额度，并会调用Ouroboros_M1c进行模型训练。建议先用几十到几百行数据测试列选择和标签格式，再上传更大的数据集。' : 'This counts as a heavy task and runs Ouroboros_M1c model training. Test column selection and label format with tens to hundreds of rows before uploading larger datasets.'}</p>
            </div>

            <div className={cn('mt-5 grid gap-3', activeJobId ? 'sm:grid-cols-[1fr_auto]' : 'grid-cols-1')}>
              <button type="submit" disabled={loading || trainingRows.length < 30} className={cn('btn-accent w-full flex items-center justify-center space-x-2', (loading || trainingRows.length < 30) && 'opacity-50 cursor-not-allowed')}>
                {loading ? <Loader2 className="w-5 h-5 animate-spin" /> : <LineChart className="w-5 h-5" />}
                <span>{loading ? `${text.training} ${Math.round(jobProgress)}%` : text.train}</span>
              </button>
              {activeJobId && (
                <button type="button" onClick={cancelActiveJob} className="btn-secondary inline-flex items-center justify-center gap-2" title={text.cancelTask}>
                  <Square className="w-4 h-4" />
                  <span>{text.cancelTask}</span>
                </button>
              )}
            </div>
          </motion.div>
        </form>

        <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.08 }} className="card p-6 mb-6">
          <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-4 mb-5">
            <div>
              <h2 className="text-lg font-semibold text-gray-900 flex items-center">
                <LineChart className="w-5 h-5 mr-2 text-primary-600" />
                {text.library}
              </h2>
              <p className="text-sm text-gray-600 mt-1">{models.length ? `${models.length} ${isZh ? '个可复用模型' : 'reusable models'}` : text.noModels}</p>
            </div>
            <button type="button" onClick={loadModels} disabled={modelsLoading} className="px-3 py-2 text-sm bg-gray-100 hover:bg-gray-200 rounded-lg transition-colors inline-flex items-center gap-2">
              {modelsLoading && <Loader2 className="w-4 h-4 animate-spin" />}
              <span>{isZh ? '刷新' : 'Refresh'}</span>
            </button>
          </div>

          {models.length > 0 && (
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
              <div className="lg:col-span-1 space-y-4">
                <div>
                  <label className="block text-sm font-medium text-gray-700 mb-2">{text.selectModel}</label>
                  <select value={selectedModelId} onChange={(e) => setSelectedModelId(e.target.value)} className="input-field">
                    {models.map((model) => (
                      <option key={model.id} value={model.id}>{model.name} · {model.task_type}</option>
                    ))}
                  </select>
                </div>
                {selectedModel && (
                  <div className="border border-gray-100 rounded-xl p-4 bg-gray-50 text-sm text-gray-700 space-y-2">
                    <div className="flex justify-between gap-3"><span>{text.modelMetric}</span><span className="font-medium">{selectedModel.metric || '-'}</span></div>
                    <div className="flex justify-between gap-3"><span>{text.trainSize}</span><span className="font-medium">{selectedModel.train_size}</span></div>
                    <div className="flex justify-between gap-3"><span>{text.testSet}</span><span className="font-medium">{selectedModel.test_size}</span></div>
                    <div className="flex justify-between gap-3"><span>{text.modelCreated}</span><span className="font-medium text-right">{new Date(selectedModel.created_at).toLocaleString()}</span></div>
                  </div>
                )}
                <button type="button" onClick={handleDeleteModel} disabled={!selectedModelId} className="inline-flex items-center gap-2 px-3 py-2 text-sm text-red-600 hover:bg-red-50 rounded-lg disabled:opacity-50 disabled:cursor-not-allowed">
                  <Trash2 className="w-4 h-4" />
                  <span>{text.deleteModel}</span>
                </button>
              </div>

              <div className="lg:col-span-2">
                <label className="block text-sm font-medium text-gray-700 mb-2">{text.predictInput}</label>
                <textarea value={predictText} onChange={(e) => setPredictText(e.target.value)} rows={6} className="input-field font-mono text-sm" placeholder={text.predictHint} />
                <button type="button" onClick={handlePredict} disabled={predictLoading || !selectedModelId || !predictText.trim()} className={cn('btn-primary mt-3 inline-flex items-center gap-2', (predictLoading || !selectedModelId || !predictText.trim()) && 'opacity-50 cursor-not-allowed')}>
                  {predictLoading ? <Loader2 className="w-4 h-4 animate-spin" /> : <LineChart className="w-4 h-4" />}
                  <span>{predictLoading ? text.predicting : text.predict}</span>
                </button>
              </div>
            </div>
          )}

          {predictResults && (
            <div className="mt-6 border border-gray-100 rounded-xl overflow-hidden">
              <div className="px-4 py-3 bg-gray-50 flex items-center justify-between gap-3">
                <h3 className="font-semibold text-gray-900">{text.predictionResults}</h3>
                {predictResults.download_url && (
                  <button type="button" onClick={() => downloadBlob(predictResults.download_url, `user_qsar_prediction_${predictResults.job_id || 'results'}.csv`)} className="inline-flex items-center space-x-2 px-3 py-2 bg-primary-600 text-white hover:bg-primary-700 rounded-lg transition-colors text-sm font-medium">
                    <Download className="w-4 h-4" />
                    <span>{text.download}</span>
                  </button>
                )}
              </div>
              <div className="overflow-x-auto">
                <table className="min-w-full divide-y divide-gray-200">
                  <thead className="bg-white">
                    <tr>
                      {['SMILES', 'Canonical', 'Valid', 'Prediction', 'Probability'].map((header) => (
                        <th key={header} className="px-4 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">{header}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="bg-white divide-y divide-gray-200">
                    {(predictResults.predictions || []).slice(0, 100).map((item, index) => (
                      <tr key={`${item.smiles}-${index}`} className="hover:bg-gray-50">
                        <td className="px-4 py-3 text-sm font-mono text-gray-600 max-w-xs truncate" title={item.smiles}>{item.smiles}</td>
                        <td className="px-4 py-3 text-sm font-mono text-gray-600 max-w-xs truncate" title={item.canonical_smiles}>{item.canonical_smiles || '-'}</td>
                        <td className="px-4 py-3 text-sm text-gray-700">{item.valid ? 'Yes' : 'No'}</td>
                        <td className="px-4 py-3 text-sm font-medium text-primary-600">{formatMetric(item.prediction)}</td>
                        <td className="px-4 py-3 text-sm text-gray-700">{item.probability === null || item.probability === undefined ? '-' : formatMetric(item.probability)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </motion.div>

        {error && (
          <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} className="bg-red-50 border border-red-200 rounded-xl p-4 mb-6">
            <div className="flex items-start space-x-3">
              <AlertCircle className="w-5 h-5 text-red-500 flex-shrink-0 mt-0.5" />
              <p className="text-red-700 text-sm">{error}</p>
            </div>
          </motion.div>
        )}

        {results && (
          <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} className="card overflow-hidden">
            <div className="px-6 py-4 bg-gradient-to-r from-green-50 to-emerald-50 border-b border-green-200 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
              <div className="flex items-center space-x-3">
                <CheckCircle className="w-5 h-5 text-green-600" />
                <div>
                  <h3 className="font-semibold text-green-900">{text.results} - {results.model_name}</h3>
                  <p className="text-xs text-green-700">{text.job}: {results.job_id} · {results.task_type}</p>
                </div>
              </div>
              <div className="flex items-center gap-2">
                <Link to="/jobs" className="px-3 py-2 text-sm bg-white border border-green-200 text-green-700 hover:bg-green-50 rounded-lg transition-colors">{text.jobs}</Link>
                {results.download_url && (
                  <button onClick={handleDownload} className="inline-flex items-center space-x-2 px-3 py-2 bg-green-600 text-white hover:bg-green-700 rounded-lg transition-colors text-sm font-medium">
                    <Download className="w-4 h-4" />
                    <span>{text.download}</span>
                  </button>
                )}
                <button onClick={() => setResults(null)} className="p-2 text-gray-500 hover:text-red-500 hover:bg-red-50 rounded-lg transition-colors" title={text.clear}>
                  <RotateCcw className="w-4 h-4" />
                </button>
              </div>
            </div>

            <div className="p-6">
              <div className="grid grid-cols-2 md:grid-cols-4 gap-3 mb-6">
                <div className="p-4 bg-gray-50 rounded-xl">
                  <p className="text-xs text-gray-500">{text.dataset}</p>
                  <p className="text-xl font-semibold text-gray-900">{results.n_valid}/{results.n_total}</p>
                </div>
                <div className="p-4 bg-gray-50 rounded-xl">
                  <p className="text-xs text-gray-500">{text.trainSize}</p>
                  <p className="text-xl font-semibold text-gray-900">{results.train_size}</p>
                </div>
                <div className="p-4 bg-gray-50 rounded-xl">
                  <p className="text-xs text-gray-500">{text.testSet}</p>
                  <p className="text-xl font-semibold text-gray-900">{results.test_size}</p>
                </div>
                <div className="p-4 bg-gray-50 rounded-xl">
                  <p className="text-xs text-gray-500">{text.invalid}</p>
                  <p className="text-xl font-semibold text-gray-900">{results.n_invalid}</p>
                </div>
              </div>

              {metricEntries.length > 0 && (
                <div className="mb-6">
                  <h4 className="font-semibold text-gray-900 flex items-center mb-3">
                    <BarChart3 className="w-5 h-5 mr-2 text-primary-600" />
                    Metrics
                  </h4>
                  <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                    {metricEntries.map(([key, value]) => (
                      <div key={key} className="p-4 border border-gray-100 rounded-xl bg-white">
                        <p className="text-xs uppercase text-gray-500">{key.replaceAll('_', ' ')}</p>
                        <p className="text-2xl font-semibold text-primary-600">{formatMetric(value)}</p>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              <h4 className="font-semibold text-gray-900 flex items-center mb-3">
                <Table className="w-5 h-5 mr-2 text-primary-600" />
                {text.predictions}
              </h4>
              <div className="overflow-x-auto border border-gray-100 rounded-xl">
                <table className="min-w-full divide-y divide-gray-200">
                  <thead className="bg-gray-50">
                    <tr>
                      {['#', 'SMILES', 'Label', 'Prediction', 'Probability'].map((header) => (
                        <th key={header} className="px-4 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">{header}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="bg-white divide-y divide-gray-200">
                    {(results.predictions || []).slice(0, 100).map((item, index) => (
                      <tr key={`${item.row}-${index}`} className="hover:bg-gray-50">
                        <td className="px-4 py-3 text-sm text-gray-500">{item.row}</td>
                        <td className="px-4 py-3 text-sm font-mono text-gray-600 max-w-xs truncate" title={item.smiles}>{item.smiles}</td>
                        <td className="px-4 py-3 text-sm text-gray-700">{formatMetric(item.label)}</td>
                        <td className="px-4 py-3 text-sm font-medium text-primary-600">{formatMetric(item.prediction)}</td>
                        <td className="px-4 py-3 text-sm text-gray-700">{item.probability === undefined ? '-' : formatMetric(item.probability)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </motion.div>
        )}
      </div>
    </div>
  )
}
