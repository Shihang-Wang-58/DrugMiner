import { useState } from 'react'
import { Link } from 'react-router-dom'
import { ArrowLeft, Box, Check, Copy, Pencil } from 'lucide-react'
import { useTranslation } from 'react-i18next'

import MoleculeDrawer from '../../components/MoleculeDrawer'

const DEFAULT_SMILES = 'CC(=O)Oc1ccccc1C(=O)O'

export default function MoleculeEditor() {
  const { i18n } = useTranslation()
  const isZh = i18n.language === 'zh'
  const [smiles, setSmiles] = useState(DEFAULT_SMILES)
  const [copied, setCopied] = useState(false)

  const copySmiles = async () => {
    if (!smiles) return
    await navigator.clipboard.writeText(smiles)
    setCopied(true)
    setTimeout(() => setCopied(false), 1500)
  }

  return (
    <div className="min-h-screen bg-gray-50 py-8">
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
        <Link to="/tools" className="mb-5 inline-flex items-center text-sm text-gray-600 hover:text-gray-900">
          <ArrowLeft className="mr-2 h-4 w-4" />
          {isZh ? '返回工具' : 'Back to tools'}
        </Link>

        <header className="mb-6 border-b border-gray-200 pb-5">
          <div className="flex items-start gap-4">
            <div className="flex h-12 w-12 shrink-0 items-center justify-center rounded-lg bg-cyan-600">
              <Pencil className="h-6 w-6 text-white" />
            </div>
            <div>
              <h1 className="text-3xl font-bold text-gray-900">{isZh ? '分子编辑器' : 'Molecule Editor'}</h1>
              <p className="mt-2 text-gray-600">
                {isZh ? '使用 Ketcher 绘制、导入和规范化化学结构。' : 'Draw, import, and standardize chemical structures with Ketcher.'}
              </p>
            </div>
          </div>
        </header>

        <MoleculeDrawer
          initialSmiles={DEFAULT_SMILES}
          onSmilesChange={setSmiles}
          height={720}
          title={isZh ? '结构绘制' : 'Structure drawing'}
          className="border border-gray-200"
        />

        <section className="mt-4 flex flex-col gap-3 border border-gray-200 bg-white p-4 md:flex-row md:items-center">
          <div className="min-w-0 flex-1">
            <p className="mb-1 text-xs font-semibold uppercase text-gray-500">{isZh ? '当前规范 SMILES' : 'Current canonical SMILES'}</p>
            <p className="break-all font-mono text-sm text-gray-800">{smiles || '-'}</p>
          </div>
          <div className="flex shrink-0 gap-2">
            <button type="button" onClick={copySmiles} disabled={!smiles} className="btn-secondary px-4 py-2">
              {copied ? <Check className="mr-2 h-4 w-4 text-green-600" /> : <Copy className="mr-2 h-4 w-4" />}
              {isZh ? '复制' : 'Copy'}
            </button>
            <Link
              to={smiles ? '/tools/structure-viewer?smiles=' + encodeURIComponent(smiles) : '/tools/structure-viewer'}
              className="btn-primary inline-flex items-center px-4 py-2"
            >
              <Box className="mr-2 h-4 w-4" />
              {isZh ? '查看 3D' : 'View in 3D'}
            </Link>
          </div>
        </section>
      </div>
    </div>
  )
}
