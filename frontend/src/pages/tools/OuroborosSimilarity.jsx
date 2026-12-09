import { useMemo, useState } from 'react'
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
  Loader2,
  Network,
  RotateCcw,
  Upload,
} from 'lucide-react'
import api, { compareOuroborosSimilarity } from '../../lib/api'
import { cn } from '../../lib/utils'
import { DrawMoleculeButton } from '../../components/MoleculeDrawer'

const exampleCsv = `SMILES,Name
CC(=O)Oc1ccccc1C(=O)O,Aspirin
CC(C)Cc1ccc(cc1)C(C)C(=O)O,Ibuprofen
CN1C=NC2=C1C(=O)N(C(=O)N2C)C,Caffeine
CCOC(=O)c1ccc(N)cc1,Benzocaine
COc1ccc2[nH]cc(CCN)c2c1,Tryptamine analog`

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

function fmt(value) {
  if (typeof value !== 'number' || Number.isNaN(value)) return '-'
  return value.toFixed(4)
}

export default function OuroborosSimilarity() {
  const { i18n } = useTranslation()
  const isZh = i18n.language?.startsWith('zh')
  const text = {
    back: isZh ? '返回工具' : 'Back to Tools',
    title: isZh ? 'Ouroboros相似性比较' : 'Ouroboros Similarity',
    subtitle: isZh ? '用Ouroboros_M1c embedding计算两个分子或一个分子对一批分子的相似性' : 'Compare two molecules or one query against a target set with Ouroboros_M1c embeddings',
    query: isZh ? 'Query SMILES' : 'Query SMILES',
    target: isZh ? 'Target SMILES' : 'Target SMILES',
    single: isZh ? '两个SMILES' : 'Two SMILES',
    batch: isZh ? 'SMILES + CSV' : 'SMILES + CSV',
    upload: isZh ? '上传CSV/TXT' : 'Upload CSV/TXT',
    loadExample: isZh ? '加载示例CSV' : 'Load Example CSV',
    smilesColumn: isZh ? 'SMILES列' : 'SMILES Column',
    targets: isZh ? '目标分子数' : 'Target Molecules',
    topK: isZh ? '返回数量' : 'Top K',
    run: isZh ? '计算Ouroboros相似性' : 'Compute Ouroboros Similarity',
    running: isZh ? '正在编码并计算...' : 'Encoding and comparing...',
    noTargets: isZh ? '请提供至少一个target SMILES' : 'Provide at least one target SMILES',
    noQuery: isZh ? '请输入query SMILES' : 'Enter a query SMILES',
    results: isZh ? '相似性结果' : 'Similarity Results',
    metric: isZh ? '指标' : 'Metric',
    valid: isZh ? '有效目标' : 'Valid Targets',
    invalid: isZh ? '无效目标' : 'Invalid Targets',
    download: isZh ? '下载CSV' : 'Download CSV',
    jobs: isZh ? '查看任务' : 'View Jobs',
    clear: isZh ? '清除结果' : 'Clear results',
    fileEmpty: isZh ? '尚未上传文件' : 'No file uploaded',
  }

  const [mode, setMode] = useState('single')
  const [querySmiles, setQuerySmiles] = useState('CC(=O)Oc1ccccc1C(=O)O')
  const [targetSmiles, setTargetSmiles] = useState('CC(C)Cc1ccc(cc1)C(C)C(=O)O')
  const [headers, setHeaders] = useState([])
  const [dataRows, setDataRows] = useState([])
  const [smilesColumn, setSmilesColumn] = useState('')
  const [fileName, setFileName] = useState('')
  const [topK, setTopK] = useState(100)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [results, setResults] = useState(null)

  const applyCsv = (name, content) => {
    const parsed = parseCsv(content)
    setFileName(name)
    setHeaders(parsed.headers)
    setDataRows(parsed.dataRows)
    setResults(null)
    setError(null)
    const lower = parsed.headers.map((h) => h.toLowerCase())
    const idx = lower.findIndex((h) => ['smiles', 'canonical_smiles', 'molecule', 'compound'].includes(h))
    setSmilesColumn(String(idx >= 0 ? idx : 0))
    setMode('batch')
  }

  const handleFile = (event) => {
    const file = event.target.files?.[0]
    if (!file) return
    const reader = new FileReader()
    reader.onload = (e) => applyCsv(file.name, String(e.target?.result || ''))
    reader.readAsText(file)
  }

  const targetList = useMemo(() => {
    if (mode !== 'batch' || smilesColumn === '') return []
    const idx = Number(smilesColumn)
    return dataRows.map((row) => row[idx] || '').filter((s) => s.trim())
  }, [mode, dataRows, smilesColumn])

  const handleRun = async (event) => {
    event.preventDefault()
    const query = querySmiles.trim()
    if (!query) {
      setError(text.noQuery)
      return
    }
    const payload = {
      query_smiles: query,
      top_k: Number(topK),
      model_name: 'Ouroboros_M1c',
    }
    if (mode === 'single') {
      if (!targetSmiles.trim()) {
        setError(text.noTargets)
        return
      }
      payload.target_smiles = targetSmiles.trim()
    } else {
      if (targetList.length === 0) {
        setError(text.noTargets)
        return
      }
      payload.target_smiles_list = targetList
    }

    setLoading(true)
    setError(null)
    setResults(null)
    try {
      const response = await compareOuroborosSimilarity(payload)
      if (response.data.status === 'error') {
        setError((response.data.error || 'Similarity failed').split('\n')[0])
      } else {
        setResults(response.data)
      }
    } catch (err) {
      setError(err.response?.data?.detail || err.message || 'Similarity failed')
    } finally {
      setLoading(false)
    }
  }

  const handleDownload = async () => {
    if (!results?.download_url) return
    const url = results.download_url.startsWith('/api') ? results.download_url.slice(4) : results.download_url
    const response = await api.get(url, { responseType: 'blob' })
    const blobUrl = URL.createObjectURL(response.data)
    const a = document.createElement('a')
    a.href = blobUrl
    a.download = `ouroboros_similarity_${results.job_id || 'results'}.csv`
    document.body.appendChild(a)
    a.click()
    document.body.removeChild(a)
    URL.revokeObjectURL(blobUrl)
  }

  return (
    <div className="bg-mesh min-h-screen py-12">
      <div className="max-w-5xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="mb-8">
          <Link to="/tools" className="inline-flex items-center text-gray-600 hover:text-gray-900 mb-4 transition-colors">
            <ArrowLeft className="w-4 h-4 mr-2" />
            {text.back}
          </Link>
          <div className="flex items-center space-x-4">
            <div className="w-14 h-14 rounded-2xl bg-gradient-to-br from-sky-500 to-violet-500 flex items-center justify-center shadow-lg">
              <Network className="w-7 h-7 text-white" />
            </div>
            <div>
              <h1 className="text-3xl font-heading font-bold text-gray-900">{text.title}</h1>
              <p className="text-gray-600 max-w-3xl">{text.subtitle}</p>
            </div>
          </div>
        </div>

        <form onSubmit={handleRun}>
          <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} className="card p-6 mb-6">
            <div className="flex flex-wrap gap-2 mb-6">
              {[{ id: 'single', label: text.single }, { id: 'batch', label: text.batch }].map((item) => (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setMode(item.id)}
                  className={cn(
                    'px-4 py-2 rounded-lg text-sm font-medium transition-colors',
                    mode === item.id ? 'bg-primary-600 text-white' : 'bg-gray-100 text-gray-700 hover:bg-gray-200'
                  )}
                >
                  {item.label}
                </button>
              ))}
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
              <div>
                <div className="flex items-center justify-between mb-2">
                  <label className="block text-sm font-medium text-gray-700">{text.query}</label>
                  <DrawMoleculeButton onSmilesSelected={(smiles) => setQuerySmiles(smiles)}>
                    Draw
                  </DrawMoleculeButton>
                </div>
                <textarea value={querySmiles} onChange={(e) => setQuerySmiles(e.target.value)} className="input-field font-mono min-h-[120px]" />
              </div>

              {mode === 'single' ? (
                <div>
                  <div className="flex items-center justify-between mb-2">
                    <label className="block text-sm font-medium text-gray-700">{text.target}</label>
                    <DrawMoleculeButton onSmilesSelected={(smiles) => setTargetSmiles(smiles)}>
                      Draw
                    </DrawMoleculeButton>
                  </div>
                  <textarea value={targetSmiles} onChange={(e) => setTargetSmiles(e.target.value)} className="input-field font-mono min-h-[120px]" />
                </div>
              ) : (
                <div>
                  <div className="flex items-center justify-between mb-2">
                    <label className="block text-sm font-medium text-gray-700">{text.target}</label>
                    <button type="button" onClick={() => applyCsv('example_similarity.csv', exampleCsv)} className="text-xs text-primary-600 hover:text-primary-700 font-medium">
                      {text.loadExample}
                    </button>
                  </div>
                  <label className="flex items-center justify-between gap-3 p-4 border-2 border-dashed border-gray-200 rounded-xl bg-gray-50 cursor-pointer hover:bg-gray-100 transition-colors">
                    <div className="flex items-center space-x-3">
                      <Upload className="w-5 h-5 text-gray-500" />
                      <div>
                        <p className="text-sm font-medium text-gray-900">{fileName || text.fileEmpty}</p>
                        <p className="text-xs text-gray-500">CSV, TXT</p>
                      </div>
                    </div>
                    <span className="btn-primary text-sm">{text.upload}</span>
                    <input type="file" accept=".csv,.txt,.smi" onChange={handleFile} className="sr-only" />
                  </label>
                  {headers.length > 0 && (
                    <div className="mt-4 grid grid-cols-1 sm:grid-cols-2 gap-4">
                      <div>
                        <label className="block text-sm font-medium text-gray-700 mb-2">{text.smilesColumn}</label>
                        <select value={smilesColumn} onChange={(e) => setSmilesColumn(e.target.value)} className="input-field">
                          {headers.map((header, idx) => <option key={`${header}-${idx}`} value={idx}>{header}</option>)}
                        </select>
                      </div>
                      <div className="p-3 bg-blue-50 border border-blue-100 rounded-xl">
                        <p className="text-xs text-blue-700">{text.targets}</p>
                        <p className="text-2xl font-semibold text-blue-900">{targetList.length}</p>
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>

            <div className="mt-5 grid grid-cols-1 sm:grid-cols-3 gap-4 items-end">
              <div>
                <label className="block text-sm font-medium text-gray-700 mb-2">Ouroboros Model</label>
                <input value="Ouroboros_M1c" disabled className="input-field bg-gray-50 text-gray-500" />
              </div>
              <div>
                <label className="block text-sm font-medium text-gray-700 mb-2">{text.metric}</label>
                <input value="cosine" disabled className="input-field bg-gray-50 text-gray-500" />
              </div>
              <div>
                <label className="block text-sm font-medium text-gray-700 mb-2">{text.topK}</label>
                <input type="number" min="1" max="2000" value={topK} onChange={(e) => setTopK(e.target.value)} className="input-field" />
              </div>
            </div>

            <button type="submit" disabled={loading} className={cn('btn-accent w-full mt-5 flex items-center justify-center space-x-2', loading && 'opacity-50 cursor-not-allowed')}>
              {loading ? <Loader2 className="w-5 h-5 animate-spin" /> : <Network className="w-5 h-5" />}
              <span>{loading ? text.running : text.run}</span>
            </button>
          </motion.div>
        </form>

        {error && (
          <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} className="bg-red-50 border border-red-200 rounded-xl p-4 mb-6">
            <div className="flex items-start space-x-3">
              <AlertCircle className="w-5 h-5 text-red-500 flex-shrink-0 mt-0.5" />
              <p className="text-sm text-red-700">{error}</p>
            </div>
          </motion.div>
        )}

        {results && (
          <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} className="card overflow-hidden">
            <div className="px-6 py-4 bg-gradient-to-r from-green-50 to-emerald-50 border-b border-green-200 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
              <div className="flex items-center space-x-3">
                <CheckCircle className="w-5 h-5 text-green-600" />
                <div>
                  <h3 className="font-semibold text-green-900">{text.results}</h3>
                  <p className="text-xs text-green-700">Job: {results.job_id} · {text.metric}: {results.metric}</p>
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
                  <p className="text-xs text-gray-500">{text.targets}</p>
                  <p className="text-xl font-semibold text-gray-900">{results.total_targets}</p>
                </div>
                <div className="p-4 bg-gray-50 rounded-xl">
                  <p className="text-xs text-gray-500">{text.valid}</p>
                  <p className="text-xl font-semibold text-gray-900">{results.valid_targets}</p>
                </div>
                <div className="p-4 bg-gray-50 rounded-xl">
                  <p className="text-xs text-gray-500">{text.invalid}</p>
                  <p className="text-xl font-semibold text-gray-900">{results.invalid_targets}</p>
                </div>
                <div className="p-4 bg-gray-50 rounded-xl">
                  <p className="text-xs text-gray-500">{text.metric}</p>
                  <p className="text-xl font-semibold text-gray-900">{results.metric}</p>
                </div>
              </div>

              <h4 className="font-semibold text-gray-900 flex items-center mb-3">
                <BarChart3 className="w-5 h-5 mr-2 text-primary-600" />
                {text.results}
              </h4>
              <div className="overflow-x-auto border border-gray-100 rounded-xl">
                <table className="min-w-full divide-y divide-gray-200">
                  <thead className="bg-gray-50">
                    <tr>
                      {['Rank', 'Target SMILES', 'Similarity'].map((header) => (
                        <th key={header} className="px-4 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">{header}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="bg-white divide-y divide-gray-200">
                    {(results.results || []).map((item) => (
                      <tr key={`${item.rank}-${item.smiles}`} className="hover:bg-gray-50">
                        <td className="px-4 py-3 text-sm text-gray-500">{item.rank}</td>
                        <td className="px-4 py-3 text-sm font-mono text-gray-600 max-w-xl truncate" title={item.smiles}>{item.smiles}</td>
                        <td className="px-4 py-3 text-sm font-medium text-primary-600">{fmt(item.similarity)}</td>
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
