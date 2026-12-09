import { useEffect, useRef, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import {
  ArrowLeft,
  Box,
  Database,
  FileUp,
  FlaskConical,
  Loader2,
  Search,
} from 'lucide-react'
import { useTranslation } from 'react-i18next'

import { DrawMoleculeButton } from '../../components/MoleculeDrawer'
import MolStarViewer from '../../components/MolStarViewer'
import { generateConformer } from '../../lib/api'
import { cn } from '../../lib/utils'

const formatFromName = (name = '') => {
  const extension = name.toLowerCase().split('.').pop()
  if (extension === 'cif' || extension === 'mmcif' || extension === 'bcif') return 'mmcif'
  if (extension === 'sdf' || extension === 'sd') return 'sdf'
  if (extension === 'mol2') return 'mol2'
  if (extension === 'mol') return 'mol'
  if (extension === 'pdbqt') return 'pdbqt'
  return 'pdb'
}

export default function StructureViewer() {
  const { i18n } = useTranslation()
  const isZh = i18n.language === 'zh'
  const [searchParams] = useSearchParams()
  const querySmiles = searchParams.get('smiles') || ''
  const initialQueryPrepared = useRef(false)
  const [mode, setMode] = useState(querySmiles ? 'smiles' : 'pdb')
  const [pdbDraft, setPdbDraft] = useState('1CRN')
  const [smiles, setSmiles] = useState(querySmiles || 'CC(=O)Oc1ccccc1C(=O)O')
  const [source, setSource] = useState(querySmiles ? null : { pdbId: '1CRN' })
  const [sourceLabel, setSourceLabel] = useState(querySmiles ? '' : 'PDB 1CRN')
  const [conformerInfo, setConformerInfo] = useState(null)
  const [preparing, setPreparing] = useState(false)
  const [error, setError] = useState('')

  const text = {
    back: isZh ? '返回工具' : 'Back to tools',
    title: isZh ? '3D 结构工作台' : '3D Structure Workbench',
    subtitle: isZh ? '查看 PDB 蛋白、上传结构文件，或由 SMILES 生成三维小分子构象。' : 'Inspect PDB proteins, uploaded structures, and 3D ligand conformers generated from SMILES.',
    pdb: isZh ? 'PDB 编号' : 'PDB ID',
    upload: isZh ? '本地结构' : 'Local structure',
    smiles: 'SMILES',
    load: isZh ? '加载结构' : 'Load structure',
    generate: isZh ? '生成 3D 构象' : 'Generate 3D conformer',
    draw: isZh ? '绘制分子' : 'Draw molecule',
  }

  const loadPdb = () => {
    const clean = pdbDraft.trim()
    if (!/^[a-z0-9]{4}$/i.test(clean)) {
      setError(isZh ? 'PDB 编号应为 4 位字母或数字。' : 'PDB ID must contain four letters or numbers.')
      return
    }
    setError('')
    setConformerInfo(null)
    setSource({ pdbId: clean.toUpperCase() })
    setSourceLabel('PDB ' + clean.toUpperCase())
  }

  const loadFile = async (file) => {
    if (!file) return
    setError('')
    try {
      const data = await file.text()
      const format = formatFromName(file.name)
      setSource({ structureData: data, structureFormat: format })
      setSourceLabel(file.name)
      setConformerInfo(null)
    } catch {
      setError(isZh ? '无法读取结构文件。' : 'Could not read the structure file.')
    }
  }

  const prepareSmiles = async (value = smiles) => {
    const clean = value.trim()
    if (!clean) return
    setPreparing(true)
    setError('')
    try {
      const response = await generateConformer(clean)
      setSmiles(response.data.canonical_smiles)
      setConformerInfo(response.data)
      setSource({ structureData: response.data.sdf, structureFormat: 'sdf' })
      setSourceLabel(response.data.canonical_smiles)
    } catch (requestError) {
      setError(requestError.response?.data?.detail || requestError.message || 'Conformer generation failed')
    } finally {
      setPreparing(false)
    }
  }

  useEffect(() => {
    if (querySmiles && !initialQueryPrepared.current) {
      initialQueryPrepared.current = true
      prepareSmiles(querySmiles)
    }
  }, [])

  const modes = [
    { id: 'pdb', label: text.pdb, icon: Database },
    { id: 'upload', label: text.upload, icon: FileUp },
    { id: 'smiles', label: text.smiles, icon: FlaskConical },
  ]

  return (
    <div className="min-h-screen bg-gray-50 py-8">
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
        <Link to="/tools" className="mb-5 inline-flex items-center text-sm text-gray-600 hover:text-gray-900">
          <ArrowLeft className="mr-2 h-4 w-4" />{text.back}
        </Link>

        <header className="mb-6 border-b border-gray-200 pb-5">
          <div className="flex items-start gap-4">
            <div className="flex h-12 w-12 shrink-0 items-center justify-center rounded-lg bg-indigo-600">
              <Box className="h-6 w-6 text-white" />
            </div>
            <div>
              <h1 className="text-3xl font-bold text-gray-900">{text.title}</h1>
              <p className="mt-2 text-gray-600">{text.subtitle}</p>
            </div>
          </div>
        </header>

        <section className="mb-5 border border-gray-200 bg-white p-4">
          <div className="mb-4 inline-flex max-w-full overflow-x-auto rounded-lg border border-gray-200 bg-gray-50 p-1">
            {modes.map(({ id, label, icon: Icon }) => (
              <button key={id} type="button" onClick={() => setMode(id)} className={cn('inline-flex min-w-max items-center gap-2 rounded-md px-4 py-2 text-sm', mode === id ? 'bg-white font-medium text-indigo-700 shadow-sm' : 'text-gray-600 hover:text-gray-900')}>
                <Icon className="h-4 w-4" />{label}
              </button>
            ))}
          </div>

          {mode === 'pdb' && (
            <div className="flex flex-col gap-3 sm:flex-row">
              <div className="relative flex-1">
                <Search className="absolute left-3 top-3.5 h-4 w-4 text-gray-400" />
                <input value={pdbDraft} onChange={(event) => setPdbDraft(event.target.value)} className="input-field pl-9 font-mono uppercase" maxLength={4} placeholder="1CRN" />
              </div>
              <button type="button" onClick={loadPdb} className="btn-primary">{text.load}</button>
            </div>
          )}

          {mode === 'upload' && (
            <label className="flex min-h-24 cursor-pointer items-center justify-center gap-3 rounded-lg border border-dashed border-gray-300 bg-gray-50 px-5 text-sm text-gray-600 hover:border-indigo-400 hover:text-indigo-700">
              <FileUp className="h-5 w-5" />
              <span>PDB, mmCIF, SDF, MOL, MOL2, PDBQT</span>
              <input type="file" accept=".pdb,.ent,.cif,.mmcif,.bcif,.sdf,.sd,.mol,.mol2,.pdbqt" className="hidden" onChange={(event) => loadFile(event.target.files?.[0])} />
            </label>
          )}

          {mode === 'smiles' && (
            <div className="flex flex-col gap-3">
              <textarea value={smiles} onChange={(event) => setSmiles(event.target.value)} className="input-field min-h-20 font-mono text-sm" placeholder="SMILES" />
              <div className="flex flex-wrap justify-end gap-2">
                <DrawMoleculeButton initialSmiles={smiles} onSmilesSelected={(value) => { setSmiles(value); prepareSmiles(value) }}>{text.draw}</DrawMoleculeButton>
                <button type="button" onClick={() => prepareSmiles()} disabled={preparing || !smiles.trim()} className="btn-primary">
                  {preparing ? <Loader2 className="mr-2 h-4 w-4 animate-spin" /> : <Box className="mr-2 h-4 w-4" />}
                  {text.generate}
                </button>
              </div>
            </div>
          )}
        </section>

        {error && <div className="mb-5 rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-700">{error}</div>}

        <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-sm">
          <span className="truncate font-medium text-gray-800">{sourceLabel || (isZh ? '等待加载结构' : 'Waiting for a structure')}</span>
          {conformerInfo && <span className="text-gray-500">{conformerInfo.method} · {conformerInfo.optimized ? (isZh ? '已优化' : 'optimized') : (isZh ? '未优化' : 'unoptimized')}</span>}
        </div>

        {source ? (
          <MolStarViewer {...source} height={640} />
        ) : (
          <div className="flex h-[640px] items-center justify-center border border-gray-300 bg-gray-950 text-sm text-gray-400">
            {preparing ? <Loader2 className="h-6 w-6 animate-spin text-indigo-400" /> : (isZh ? '请选择并加载一个结构。' : 'Choose and load a structure.')}
          </div>
        )}
      </div>
    </div>
  )
}
