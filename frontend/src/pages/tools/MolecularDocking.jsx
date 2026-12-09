import { useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { motion } from 'framer-motion'
import { useTranslation } from 'react-i18next'
import {
  AlertCircle,
  ArrowLeft,
  Download,
  FileArchive,
  FileText,
  FlaskConical,
  Loader2,
  Plus,
  Settings2,
  Table,
  Upload,
  X,
} from 'lucide-react'
import { DrawMoleculeButton } from '../../components/MoleculeDrawer'
import MolStarViewer from '../../components/MolStarViewer'
import api, { getResultText, runMolecularDocking } from '../../lib/api'
import { cn } from '../../lib/utils'

const sampleTargetsCsv = `target_name,uniprot_id,pdb_id,chain,structure_type,cocrystal_ligand_resname
CDK2,P24941,,A,holo,
EGFR_cocrystal,,4HJO,A,cocrystal,0WM`

const sampleLigandsCsv = `ID,SMILES
Seliciclib,CC(C)NC1=NC(=C2C=CN=C2N1)NCC3=CC=CC=C3
Imatinib,CC1=C(C=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CN=CC=C5`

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
      if (row.some(Boolean)) rows.push(row)
      row = []
      cell = ''
    } else {
      cell += char
    }
  }
  row.push(cell.trim())
  if (row.some(Boolean)) rows.push(row)
  if (rows.length < 2) return []
  const headers = rows[0].map((h) => h.toLowerCase())
  return rows.slice(1).map((values) => Object.fromEntries(headers.map((header, i) => [header, values[i] || ''])))
}

function uniqueRows(rows, key) {
  const seen = new Set()
  return rows.filter((row) => {
    const value = key(row)
    if (!value || seen.has(value)) return false
    seen.add(value)
    return true
  })
}

export default function MolecularDocking() {
  const { i18n } = useTranslation()
  const isZh = i18n.language?.startsWith('zh')
  const text = {
    back: isZh ? '返回工具' : 'Back to Tools',
    title: isZh ? '分子对接' : 'Molecular Docking',
    subtitle: isZh ? '上传靶标和配体，调用XDock完成多靶标/多口袋分子对接并生成评分、报告和完整结果包。' : 'Upload targets and ligands, run XDock for multi-target or multi-pocket docking, and export scores, reports, and archives.',
    targets: isZh ? '靶标输入' : 'Targets',
    ligands: isZh ? '配体输入' : 'Ligands',
    settings: isZh ? '对接设置' : 'Docking Settings',
    uploadTargets: isZh ? '上传targets.csv' : 'Upload targets.csv',
    uploadLigands: isZh ? '上传ligands.csv' : 'Upload ligands.csv',
    loadExample: isZh ? '加载示例' : 'Load Example',
    addTarget: isZh ? '添加靶标' : 'Add Target',
    addLigand: isZh ? '添加配体' : 'Add Ligand',
    run: isZh ? '开始XDock分子对接' : 'Run XDock Docking',
    running: isZh ? '对接运行中...' : 'Docking...',
    results: isZh ? '对接结果' : 'Docking Results',
    runName: isZh ? '任务名称' : 'Run Name',
    outputMode: isZh ? '输出模式' : 'Output Mode',
    pocketMethod: isZh ? '口袋检测' : 'Pocket Method',
    engines: isZh ? '对接引擎' : 'Docking Engines',
    maxPockets: isZh ? '最大口袋数' : 'Max Pockets',
    exhaustiveness: isZh ? '搜索深度' : 'Exhaustiveness',
    poses: isZh ? '构象数' : 'Poses',
    workers: isZh ? '并行数' : 'Workers',
    downloadScore: isZh ? '评分矩阵' : 'Score Matrix',
    downloadSummary: isZh ? '全量明细' : 'Docking Summary',
    downloadReport: isZh ? 'HTML报告' : 'HTML Report',
    downloadArchive: isZh ? '完整结果包' : 'Full Archive',
    jobs: isZh ? '查看任务' : 'View Jobs',
    noTargets: isZh ? '至少需要一个靶标：UniProt、PDB ID、序列或PDB文件任选一种。' : 'At least one target is required with UniProt, PDB ID, sequence, or a PDB file.',
    noLigands: isZh ? '至少需要一个配体SMILES。' : 'At least one ligand SMILES is required.',
  }

  const [runName, setRunName] = useState('XDock_Run')
  const [targets, setTargets] = useState([
    { target_name: 'CDK2', uniprot_id: 'P24941', pdb_id: '', sequence: '', chain: 'A', structure_type: 'holo', cocrystal_ligand_resname: '', pdb_file_name: '', pdb_content: '' },
  ])
  const [ligands, setLigands] = useState([
    { ligand_id: 'Ligand_1', smiles: 'CC(=O)Oc1ccccc1C(=O)O' },
  ])
  const [outputMode, setOutputMode] = useState('multi_target')
  const [engines, setEngines] = useState(['vina'])
  const [pocketMethod, setPocketMethod] = useState('auto')
  const [maxPockets, setMaxPockets] = useState(8)
  const [exhaustiveness, setExhaustiveness] = useState(8)
  const [nPoses, setNPoses] = useState(5)
  const [workers, setWorkers] = useState(2)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [results, setResults] = useState(null)
  const [selectedStructureId, setSelectedStructureId] = useState('')
  const [viewerData, setViewerData] = useState('')
  const [viewerFormat, setViewerFormat] = useState('pdb')
  const [viewerLoading, setViewerLoading] = useState(false)

  const validTargets = useMemo(() => targets.filter((target) => target.target_name?.trim() && (target.uniprot_id?.trim() || target.pdb_id?.trim() || target.sequence?.trim() || target.pdb_content?.trim())), [targets])
  const validLigands = useMemo(() => ligands.filter((ligand) => ligand.ligand_id?.trim() && ligand.smiles?.trim()), [ligands])

  const updateTarget = (index, patch) => {
    setTargets((current) => current.map((target, i) => (i === index ? { ...target, ...patch } : target)))
  }

  const updateLigand = (index, patch) => {
    setLigands((current) => current.map((ligand, i) => (i === index ? { ...ligand, ...patch } : ligand)))
  }

  const handleTargetCsv = (file) => {
    if (!file) return
    const reader = new FileReader()
    reader.onload = (event) => {
      const parsed = parseCsv(String(event.target?.result || '')).map((row, index) => ({
        target_name: row.target_name || row.name || `Target_${index + 1}`,
        uniprot_id: row.uniprot_id || '',
        pdb_id: row.pdb_id || '',
        sequence: row.sequence || '',
        chain: row.chain || 'A',
        structure_type: row.structure_type || 'holo',
        cocrystal_ligand_resname: row.cocrystal_ligand_resname || '',
        mutation: row.mutation || '',
        domain_start: row.domain_start || '',
        domain_end: row.domain_end || '',
        pdb_file_name: '',
        pdb_content: '',
      }))
      setTargets(uniqueRows(parsed, (row) => row.target_name))
    }
    reader.readAsText(file)
  }

  const handleLigandCsv = (file) => {
    if (!file) return
    const reader = new FileReader()
    reader.onload = (event) => {
      const parsed = parseCsv(String(event.target?.result || '')).map((row, index) => ({
        ligand_id: row.id || row.ligand_id || row.name || `Ligand_${index + 1}`,
        smiles: row.smiles || row.canonical_smiles || '',
      }))
      setLigands(uniqueRows(parsed, (row) => row.ligand_id).filter((row) => row.smiles))
    }
    reader.readAsText(file)
  }

  const handlePdbUpload = (index, file) => {
    if (!file) return
    const reader = new FileReader()
    reader.onload = (event) => updateTarget(index, { pdb_file_name: file.name, pdb_content: String(event.target?.result || ''), pdb_id: '', uniprot_id: '', sequence: '' })
    reader.readAsText(file)
  }

  const loadExample = () => {
    handleTargetCsv(new File([sampleTargetsCsv], 'targets.csv', { type: 'text/csv' }))
    handleLigandCsv(new File([sampleLigandsCsv], 'ligands.csv', { type: 'text/csv' }))
    setRunName('XDock_Example')
  }

  const toggleEngine = (engine) => {
    setEngines((current) => {
      const next = current.includes(engine) ? current.filter((item) => item !== engine) : [...current, engine]
      return next.length ? next : ['vina']
    })
  }

  const loadViewerStructure = async (item) => {
    if (!item?.download_url) return
    setViewerLoading(true)
    try {
      const data = await getResultText(item.download_url)
      setViewerData(data)
      setViewerFormat(item.format === 'cif' ? 'mmcif' : item.format || 'pdb')
      setSelectedStructureId(item.id)
    } catch (viewerError) {
      setError(viewerError.response?.data?.detail || 'Could not load the selected docking structure')
    } finally {
      setViewerLoading(false)
    }
  }
  const submit = async (event) => {
    event.preventDefault()
    if (!validTargets.length) {
      setError(text.noTargets)
      return
    }
    if (!validLigands.length) {
      setError(text.noLigands)
      return
    }
    setLoading(true)
    setError(null)
    setResults(null)
    setViewerData('')
    setSelectedStructureId('')
    setViewerLoading(false)
    try {
      const response = await runMolecularDocking({
        run_name: runName,
        targets: validTargets,
        ligands: validLigands,
        output_mode: outputMode,
        engines,
        pocket_method: pocketMethod,
        max_pockets: Number(maxPockets),
        exhaustiveness: Number(exhaustiveness),
        n_poses: Number(nPoses),
        workers: Number(workers),
        docking_timeout: 600,
        pipeline_timeout: 7200,
        hit_threshold: -7.0,
        export_complexes: 'best',
        export_top_n: 10,
        visualize: true,
        interactions: true,
      })
      if (response.data.status === 'error') setError((response.data.error || 'Docking failed').split('\n').slice(-8).join('\n'))
      else {
        const completedRun = response.data
        setResults(completedRun)
        const firstStructure = completedRun.viewer_manifest?.structures?.[0]
        if (firstStructure) await loadViewerStructure(firstStructure)
      }
    } catch (err) {
      setError(err.response?.data?.detail || err.message || 'Docking failed')
    } finally {
      setLoading(false)
    }
  }

  const download = async (url, fallback) => {
    if (!url) return
    const path = url.startsWith('/api') ? url.slice(4) : url
    const response = await api.get(path, { responseType: 'blob' })
    const blobUrl = URL.createObjectURL(response.data)
    const a = document.createElement('a')
    a.href = blobUrl
    a.download = fallback
    document.body.appendChild(a)
    a.click()
    document.body.removeChild(a)
    URL.revokeObjectURL(blobUrl)
  }

  return (
    <div className="bg-mesh min-h-screen py-12">
      <div className="max-w-6xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="mb-8">
          <Link to="/tools" className="inline-flex items-center text-gray-600 hover:text-gray-900 mb-4 transition-colors">
            <ArrowLeft className="w-4 h-4 mr-2" />{text.back}
          </Link>
          <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }}>
            <div className="flex items-center mb-4">
              <div className="w-14 h-14 rounded-2xl bg-gradient-to-br from-cyan-500 to-blue-600 flex items-center justify-center mr-4 shadow-lg">
                <FlaskConical className="w-7 h-7 text-white" />
              </div>
              <div>
                <h1 className="text-4xl font-heading font-bold text-gray-900">{text.title}</h1>
                <p className="text-gray-600 mt-2 max-w-3xl">{text.subtitle}</p>
              </div>
            </div>
          </motion.div>
        </div>

        <form onSubmit={submit} className="space-y-8">
          <section className="card p-6">
            <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4 mb-5">
              <div>
                <h2 className="text-xl font-semibold text-gray-900 flex items-center"><FileText className="w-5 h-5 mr-2 text-primary-600" />{text.targets}</h2>
                <p className="text-sm text-gray-600 mt-1">targets.csv columns: target_name, uniprot_id, pdb_id, sequence, chain, structure_type, cocrystal_ligand_resname</p>
              </div>
              <div className="flex flex-wrap gap-2">
                <button type="button" onClick={() => setTargets((rows) => [...rows, { target_name: `Target_${rows.length + 1}`, uniprot_id: '', pdb_id: '', sequence: '', chain: 'A', structure_type: 'holo', cocrystal_ligand_resname: '', pdb_file_name: '', pdb_content: '' }])} className="btn-secondary text-sm"><Plus className="w-4 h-4 mr-1" />{text.addTarget}</button>
                <label className="btn-secondary text-sm cursor-pointer"><Upload className="w-4 h-4 mr-1" />{text.uploadTargets}<input type="file" accept=".csv,.txt" className="hidden" onChange={(e) => handleTargetCsv(e.target.files?.[0])} /></label>
                <button type="button" onClick={loadExample} className="btn-primary text-sm">{text.loadExample}</button>
              </div>
            </div>

            <div className="space-y-3">
              {targets.map((target, index) => (
                <div key={index} className="grid grid-cols-1 lg:grid-cols-12 gap-3 rounded-lg border border-gray-200 p-3 bg-white/70">
                  <input value={target.target_name} onChange={(e) => updateTarget(index, { target_name: e.target.value })} className="input-field lg:col-span-2" placeholder="Target name" />
                  <input value={target.uniprot_id || ''} onChange={(e) => updateTarget(index, { uniprot_id: e.target.value })} className="input-field lg:col-span-2" placeholder="UniProt ID" />
                  <input value={target.pdb_id || ''} onChange={(e) => updateTarget(index, { pdb_id: e.target.value })} className="input-field lg:col-span-1" placeholder="PDB ID" />
                  <input value={target.chain || ''} onChange={(e) => updateTarget(index, { chain: e.target.value })} className="input-field lg:col-span-1" placeholder="Chain" />
                  <select value={target.structure_type || 'holo'} onChange={(e) => updateTarget(index, { structure_type: e.target.value })} className="input-field lg:col-span-2">
                    <option value="holo">holo</option><option value="apo">apo</option><option value="cocrystal">cocrystal</option>
                  </select>
                  <input value={target.cocrystal_ligand_resname || ''} onChange={(e) => updateTarget(index, { cocrystal_ligand_resname: e.target.value })} className="input-field lg:col-span-2" placeholder="Ligand resname" />
                  <label className="btn-secondary text-sm cursor-pointer lg:col-span-1 justify-center">PDB<input type="file" accept=".pdb,.ent,.txt" className="hidden" onChange={(e) => handlePdbUpload(index, e.target.files?.[0])} /></label>
                  <button type="button" onClick={() => setTargets((rows) => rows.filter((_, i) => i !== index))} className="btn-secondary text-sm lg:col-span-1 justify-center"><X className="w-4 h-4" /></button>
                  {target.pdb_file_name && <p className="lg:col-span-12 text-xs text-primary-600">{target.pdb_file_name}</p>}
                  <textarea value={target.sequence || ''} onChange={(e) => updateTarget(index, { sequence: e.target.value })} className="input-field lg:col-span-12 h-20" placeholder="Optional amino acid sequence" />
                </div>
              ))}
            </div>
          </section>

          <section className="card p-6">
            <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4 mb-5">
              <h2 className="text-xl font-semibold text-gray-900 flex items-center"><Table className="w-5 h-5 mr-2 text-primary-600" />{text.ligands}</h2>
              <div className="flex flex-wrap gap-2">
                <button type="button" onClick={() => setLigands((rows) => [...rows, { ligand_id: `Ligand_${rows.length + 1}`, smiles: '' }])} className="btn-secondary text-sm"><Plus className="w-4 h-4 mr-1" />{text.addLigand}</button>
                <label className="btn-secondary text-sm cursor-pointer"><Upload className="w-4 h-4 mr-1" />{text.uploadLigands}<input type="file" accept=".csv,.smi,.txt" className="hidden" onChange={(e) => handleLigandCsv(e.target.files?.[0])} /></label>
              </div>
            </div>
            <div className="space-y-3">
              {ligands.map((ligand, index) => (
                <div key={index} className="grid grid-cols-1 md:grid-cols-12 gap-3">
                  <input value={ligand.ligand_id} onChange={(e) => updateLigand(index, { ligand_id: e.target.value })} className="input-field md:col-span-3" placeholder="ID" />
                  <div className="flex min-w-0 gap-2 md:col-span-8">
                    <input value={ligand.smiles} onChange={(e) => updateLigand(index, { smiles: e.target.value })} className="input-field min-w-0 flex-1 font-mono" placeholder="SMILES" />
                    <DrawMoleculeButton
                      initialSmiles={ligand.smiles}
                      onSmilesSelected={(smiles) => updateLigand(index, { smiles })}
                      className="shrink-0"
                    >
                      {isZh ? '绘制' : 'Draw'}
                    </DrawMoleculeButton>
                  </div>
                  <button type="button" onClick={() => setLigands((rows) => rows.filter((_, i) => i !== index))} className="btn-secondary md:col-span-1 justify-center"><X className="w-4 h-4" /></button>
                </div>
              ))}
            </div>
          </section>

          <section className="card p-6">
            <h2 className="text-xl font-semibold text-gray-900 flex items-center mb-5"><Settings2 className="w-5 h-5 mr-2 text-primary-600" />{text.settings}</h2>
            <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
              <label className="block"><span className="text-sm font-medium text-gray-700">{text.runName}</span><input value={runName} onChange={(e) => setRunName(e.target.value)} className="input-field mt-1" /></label>
              <label className="block"><span className="text-sm font-medium text-gray-700">{text.outputMode}</span><select value={outputMode} onChange={(e) => setOutputMode(e.target.value)} className="input-field mt-1"><option value="multi_target">multi_target</option><option value="single_target_multi_pocket">single_target_multi_pocket</option></select></label>
              <label className="block"><span className="text-sm font-medium text-gray-700">{text.pocketMethod}</span><select value={pocketMethod} onChange={(e) => setPocketMethod(e.target.value)} className="input-field mt-1"><option value="auto">auto</option><option value="ligand_site">ligand_site</option><option value="fpocket">fpocket</option><option value="sasa">sasa</option><option value="p2rank">p2rank</option></select></label>
              <div><span className="text-sm font-medium text-gray-700">{text.engines}</span><div className="flex flex-wrap gap-2 mt-2">{['vina', 'smina', 'gnina'].map((engine) => <button type="button" key={engine} onClick={() => toggleEngine(engine)} className={cn('px-3 py-2 rounded-lg border text-sm', engines.includes(engine) ? 'bg-primary-600 text-white border-primary-600' : 'bg-white text-gray-700 border-gray-200')}>{engine}</button>)}</div></div>
              <label className="block"><span className="text-sm font-medium text-gray-700">{text.maxPockets}</span><input type="number" min="1" max="50" value={maxPockets} onChange={(e) => setMaxPockets(e.target.value)} className="input-field mt-1" /></label>
              <label className="block"><span className="text-sm font-medium text-gray-700">{text.exhaustiveness}</span><input type="number" min="1" max="64" value={exhaustiveness} onChange={(e) => setExhaustiveness(e.target.value)} className="input-field mt-1" /></label>
              <label className="block"><span className="text-sm font-medium text-gray-700">{text.poses}</span><input type="number" min="1" max="20" value={nPoses} onChange={(e) => setNPoses(e.target.value)} className="input-field mt-1" /></label>
              <label className="block"><span className="text-sm font-medium text-gray-700">{text.workers}</span><input type="number" min="1" max="16" value={workers} onChange={(e) => setWorkers(e.target.value)} className="input-field mt-1" /></label>
            </div>
          </section>

          {error && <div className="rounded-lg border border-red-200 bg-red-50 p-4 text-red-700 whitespace-pre-wrap"><AlertCircle className="w-5 h-5 inline mr-2" />{error}</div>}

          <button type="submit" disabled={loading} className="btn-primary w-full py-4 text-base disabled:opacity-60">
            {loading ? <><Loader2 className="w-5 h-5 mr-2 animate-spin" />{text.running}</> : <>{text.run}</>}
          </button>
        </form>

        {results && (
          <section className="card p-6 mt-8">
            <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4 mb-5">
              <div><h2 className="text-xl font-semibold text-gray-900">{text.results}</h2><p className="text-sm text-gray-500">Job ID: {results.job_id}</p></div>
              <Link to="/jobs" className="btn-secondary text-sm">{text.jobs}</Link>
            </div>
            <div className="grid grid-cols-2 md:grid-cols-4 gap-3 mb-6">
              <button onClick={() => download(results.score_matrix_url, `xdock_score_matrix_${results.job_id}.csv`)} disabled={!results.score_matrix_url} className="btn-secondary text-sm"><Download className="w-4 h-4 mr-1" />{text.downloadScore}</button>
              <button onClick={() => download(results.summary_url, `xdock_summary_${results.job_id}.csv`)} disabled={!results.summary_url} className="btn-secondary text-sm"><Download className="w-4 h-4 mr-1" />{text.downloadSummary}</button>
              <button onClick={() => download(results.report_url, `xdock_report_${results.job_id}.html`)} disabled={!results.report_url} className="btn-secondary text-sm"><FileText className="w-4 h-4 mr-1" />{text.downloadReport}</button>
              <button onClick={() => download(results.archive_url, `xdock_output_${results.job_id}.zip`)} disabled={!results.archive_url} className="btn-primary text-sm"><FileArchive className="w-4 h-4 mr-1" />{text.downloadArchive}</button>
            </div>
            {results.viewer_manifest?.structures?.length > 0 && (
              <div className="mb-6 border-y border-gray-200 py-5">
                <div className="mb-3 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
                  <div>
                    <h3 className="font-semibold text-gray-900">{isZh ? '对接构象查看' : 'Docking structure viewer'}</h3>
                    <p className="mt-1 text-xs text-gray-500">{results.viewer_manifest.structures.length} {isZh ? '个可查看结构' : 'viewable structures'}</p>
                  </div>
                  <select
                    value={selectedStructureId}
                    onChange={(event) => {
                      const selected = results.viewer_manifest.structures.find((item) => item.id === event.target.value)
                      if (selected) loadViewerStructure(selected)
                    }}
                    className="input-field max-w-md py-2 text-sm"
                  >
                    {results.viewer_manifest.structures.map((item) => (
                      <option key={item.id} value={item.id}>{item.kind + ': ' + item.name}</option>
                    ))}
                  </select>
                </div>
                {viewerLoading && (
                  <div className="flex h-72 items-center justify-center bg-gray-950 text-gray-300">
                    <Loader2 className="mr-2 h-5 w-5 animate-spin text-cyan-400" />Loading structure...
                  </div>
                )}
                {!viewerLoading && viewerData && (
                  <MolStarViewer structureData={viewerData} structureFormat={viewerFormat} height={560} />
                )}
              </div>
            )}

            <div className="overflow-x-auto">
              <table className="min-w-full divide-y divide-gray-200 text-sm">
                <thead className="bg-gray-50"><tr>{['ligand', 'target', 'pocket', 'engine', 'score', 'rank'].map((header) => <th key={header} className="px-4 py-3 text-left font-medium text-gray-500 uppercase tracking-wider">{header}</th>)}</tr></thead>
                <tbody className="divide-y divide-gray-100 bg-white">{(results.top_results || []).slice(0, 50).map((row, index) => <tr key={index}><td className="px-4 py-3">{row.ligand || '-'}</td><td className="px-4 py-3">{row.target || '-'}</td><td className="px-4 py-3">{row.pocket || '-'}</td><td className="px-4 py-3">{row.engine || '-'}</td><td className="px-4 py-3 font-mono">{typeof row.score === 'number' ? row.score.toFixed(3) : row.score || '-'}</td><td className="px-4 py-3">{row.rank || '-'}</td></tr>)}</tbody>
              </table>
            </div>
          </section>
        )}
      </div>
    </div>
  )
}
