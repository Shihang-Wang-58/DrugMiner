import { useState } from 'react'
import { motion } from 'framer-motion'
import { FlaskConical, Loader2, Check, X, Copy, ArrowLeft, Atom, Beaker, Pencil } from 'lucide-react'
import { Link } from 'react-router-dom'
import { useTranslation } from 'react-i18next'
import { analyzeMolecule } from '../../lib/api'
import { cn } from '../../lib/utils'
import { DrawMoleculeButton } from '../../components/MoleculeDrawer'

// Property categories for organized display
const propertyCategories = {
  'Drug-likeness': ['QED', 'SA_score', 'fraction_csp3'],
  'Physicochemical': ['molecular_weight', 'exact_mass', 'logP', 'TPSA'],
  'Hydrogen Bonding': ['num_h_donors', 'num_h_acceptors'],
  'Structural': ['num_rotatable_bonds', 'num_rings', 'num_aromatic_rings', 'num_heavy_atoms', 'num_heteroatoms'],
  'Composition': ['formula'],
}

const propertyLabels = {
  QED: 'QED Score',
  SA_score: 'SA Score',
  fraction_csp3: 'Fraction Csp³',
  molecular_weight: 'Molecular Weight',
  exact_mass: 'Exact Mass',
  logP: 'LogP',
  TPSA: 'TPSA (Ų)',
  num_h_donors: 'H-Bond Donors',
  num_h_acceptors: 'H-Bond Acceptors',
  num_rotatable_bonds: 'Rotatable Bonds',
  num_rings: 'Total Rings',
  num_aromatic_rings: 'Aromatic Rings',
  num_heavy_atoms: 'Heavy Atoms',
  num_heteroatoms: 'Heteroatoms',
  formula: 'Molecular Formula',
}

const propertyDescriptions = {
  qed: 'Quantitative estimate of drug-likeness (0-1, higher is better)',
  sa_score: 'Synthetic accessibility score (1-10, lower is easier to synthesize)',
  logp: 'Partition coefficient (lipophilicity)',
  tpsa: 'Topological polar surface area',
  fraction_csp3: 'Fraction of sp³ carbons (complexity indicator)',
}

export default function MoleculeValidation() {
  const { t } = useTranslation()
  const [smiles, setSmiles] = useState('')
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)

  const handleValidate = async (e) => {
    e.preventDefault()
    if (!smiles.trim()) return

    setLoading(true)
    setError(null)
    setResult(null)

    try {
      const response = await analyzeMolecule(smiles.trim())
      setResult(response.data)
    } catch (err) {
      setError(err.response?.data?.detail || 'Analysis failed. Please check your input.')
    } finally {
      setLoading(false)
    }
  }

  const exampleSmiles = [
    { name: 'Aspirin', smiles: 'CC(=O)Oc1ccccc1C(=O)O' },
    { name: 'Caffeine', smiles: 'Cn1cnc2c1c(=O)n(c(=O)n2C)C' },
    { name: 'Ibuprofen', smiles: 'CC(C)Cc1ccc(C(C)C(=O)O)cc1' },
    { name: 'Paracetamol', smiles: 'CC(=O)Nc1ccc(O)cc1' },
  ]

  const formatValue = (key, value) => {
    if (typeof value === 'number') {
      if (key === 'molecular_weight' || key === 'exact_mass') {
        return value.toFixed(4)
      }
      return value.toFixed(3)
    }
    return value
  }

  const getQEDColor = (qed) => {
    if (qed >= 0.7) return 'text-green-600'
    if (qed >= 0.4) return 'text-yellow-600'
    return 'text-red-600'
  }

  const getSAColor = (sa) => {
    if (sa <= 3) return 'text-green-600'
    if (sa <= 5) return 'text-yellow-600'
    return 'text-red-600'
  }

  return (
    <div className="bg-mesh min-h-screen py-12">
      <div className="max-w-6xl mx-auto px-4 sm:px-6 lg:px-8">
        {/* Header */}
        <div className="mb-8">
          <Link to="/tools" className="inline-flex items-center text-gray-600 hover:text-gray-900 mb-4 transition-colors">
            <ArrowLeft className="w-4 h-4 mr-2" />
            {t('common.backToTools')}
          </Link>
          <div className="flex items-center space-x-4">
            <div className="w-14 h-14 rounded-2xl bg-gradient-to-br from-blue-500 to-cyan-500 flex items-center justify-center shadow-lg">
              <FlaskConical className="w-7 h-7 text-white" />
            </div>
            <div>
              <h1 className="text-3xl font-heading font-bold text-gray-900">{t('validation.title')}</h1>
              <p className="text-gray-600">{t('validation.subtitle')}</p>
            </div>
          </div>
        </div>

        {/* Input Form */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          className="card p-6 mb-6"
        >
          <form onSubmit={handleValidate}>
            <div className="flex items-center justify-between mb-2">
              <label className="block text-sm font-medium text-gray-700">
                {t('validation.inputSmiles')}
              </label>
              <DrawMoleculeButton 
                initialSmiles={smiles}
                onSmilesSelected={(s) => setSmiles(s)}
              >
                {t('validation.drawMolecule', 'Draw Molecule')}
              </DrawMoleculeButton>
            </div>
            <textarea
              value={smiles}
              onChange={(e) => setSmiles(e.target.value)}
              placeholder={t('validation.placeholder')}
              className="input-field mb-4 min-h-[100px] font-mono"
              rows={3}
            />
            
            {/* Example molecules */}
            <div className="mb-4">
              <span className="text-sm text-gray-500">{t('validation.tryExample')}</span>
              <div className="flex flex-wrap gap-2 mt-2">
                {exampleSmiles.map((example) => (
                  <button
                    key={example.name}
                    type="button"
                    onClick={() => setSmiles(example.smiles)}
                    className="px-3 py-1.5 text-sm bg-gray-100 hover:bg-gray-200 rounded-lg transition-colors"
                  >
                    {example.name}
                  </button>
                ))}
              </div>
            </div>

            <button
              type="submit"
              disabled={!smiles.trim() || loading}
              className={cn(
                "btn-primary w-full flex items-center justify-center space-x-2",
                (!smiles.trim() || loading) && "opacity-50 cursor-not-allowed"
              )}
            >
              {loading ? (
                <>
                  <Loader2 className="w-5 h-5 animate-spin" />
                  <span>{t('validation.analyzing')}</span>
                </>
              ) : (
                <>
                  <Atom className="w-5 h-5" />
                  <span>{t('validation.analyze')}</span>
                </>
              )}
            </button>
          </form>
        </motion.div>

        {/* Error */}
        {error && (
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            className="bg-red-50 border border-red-200 rounded-xl p-4 mb-6 flex items-start space-x-3"
          >
            <X className="w-5 h-5 text-red-500 flex-shrink-0 mt-0.5" />
            <div>
              <h3 className="font-medium text-red-800">Analysis Error</h3>
              <p className="text-red-600 text-sm mt-1">{error}</p>
            </div>
          </motion.div>
        )}

        {/* Results */}
        {result && (
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            className="space-y-6"
          >
            {/* Status Header */}
            <div className="card overflow-hidden">
              {result.valid !== false ? (
                <div className="bg-green-50 px-6 py-4 flex items-center space-x-3">
                  <Check className="w-6 h-6 text-green-500" />
                  <span className="font-semibold text-green-800">Valid Molecule</span>
                </div>
              ) : (
                <div className="bg-red-50 px-6 py-4 flex items-center space-x-3">
                  <X className="w-6 h-6 text-red-500" />
                  <div>
                    <span className="font-semibold text-red-800">Invalid Molecule</span>
                    {result.error && (
                      <p className="text-sm text-red-600 mt-1">{result.error}</p>
                    )}
                  </div>
                </div>
              )}
            </div>

            {/* Two Column Layout */}
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              {/* Left: Molecule Visualization */}
              <div className="card p-6">
                <h3 className="font-semibold text-gray-900 mb-4 flex items-center space-x-2">
                  <Beaker className="w-5 h-5 text-blue-500" />
                  <span>Molecular Structure</span>
                </h3>
                {result.image && (
                  <div className="bg-white rounded-lg border border-gray-200 p-4 flex items-center justify-center">
                    <img 
                      src={`data:image/png;base64,${result.image}`} 
                      alt="Molecule structure" 
                      className="max-w-full h-auto"
                      style={{ maxHeight: '350px' }}
                    />
                  </div>
                )}
                
                {/* Canonical SMILES */}
                <div className="mt-4">
                  <h4 className="text-sm font-medium text-gray-700 mb-2">Canonical SMILES</h4>
                  <div className="flex items-center space-x-2 bg-gray-100 rounded-lg p-3">
                    <code className="flex-1 font-mono text-sm text-gray-800 break-all">
                      {result.canonical_smiles}
                    </code>
                    <button
                      onClick={() => navigator.clipboard.writeText(result.canonical_smiles)}
                      className="p-2 hover:bg-gray-200 rounded-lg transition-colors"
                      title="Copy to clipboard"
                    >
                      <Copy className="w-4 h-4 text-gray-500" />
                    </button>
                  </div>
                </div>
              </div>

              {/* Right: Key Properties Highlight */}
              <div className="card p-6">
                <h3 className="font-semibold text-gray-900 mb-4 flex items-center space-x-2">
                  <FlaskConical className="w-5 h-5 text-purple-500" />
                  <span>Key Drug-likeness Indicators</span>
                </h3>
                
                <div className="space-y-4">
                  {/* QED Score */}
                  <div className="bg-gradient-to-r from-blue-50 to-cyan-50 rounded-lg p-4">
                    <div className="flex justify-between items-center mb-2">
                      <span className="font-medium text-gray-700">QED Score</span>
                      <span className={cn("text-2xl font-bold", getQEDColor(result.properties?.QED || 0))}>
                        {(result.properties?.QED || 0).toFixed(3)}
                      </span>
                    </div>
                    <div className="w-full bg-gray-200 rounded-full h-2">
                      <div 
                        className="bg-gradient-to-r from-blue-500 to-cyan-500 h-2 rounded-full transition-all"
                        style={{ width: `${(result.properties?.QED || 0) * 100}%` }}
                      />
                    </div>
                    <p className="text-xs text-gray-500 mt-2">{propertyDescriptions.qed}</p>
                  </div>

                  {/* SA Score */}
                  <div className="bg-gradient-to-r from-purple-50 to-pink-50 rounded-lg p-4">
                    <div className="flex justify-between items-center mb-2">
                      <span className="font-medium text-gray-700">SA Score</span>
                      <span className={cn("text-2xl font-bold", getSAColor(result.properties?.SA_score || 0))}>
                        {(result.properties?.SA_score || 0).toFixed(2)}
                      </span>
                    </div>
                    <div className="w-full bg-gray-200 rounded-full h-2">
                      <div 
                        className="bg-gradient-to-r from-purple-500 to-pink-500 h-2 rounded-full transition-all"
                        style={{ width: `${Math.min((result.properties?.SA_score || 0) / 10, 1) * 100}%` }}
                      />
                    </div>
                    <p className="text-xs text-gray-500 mt-2">{propertyDescriptions.sa_score}</p>
                  </div>

                  {/* LogP */}
                  <div className="bg-gradient-to-r from-green-50 to-teal-50 rounded-lg p-4">
                    <div className="flex justify-between items-center">
                      <span className="font-medium text-gray-700">LogP</span>
                      <span className="text-2xl font-bold text-gray-900">
                        {(result.properties?.logP || 0).toFixed(2)}
                      </span>
                    </div>
                    <p className="text-xs text-gray-500 mt-2">{propertyDescriptions.logp}</p>
                  </div>
                </div>
              </div>
            </div>

            {/* All Properties */}
            <div className="card p-6">
              <h3 className="font-semibold text-gray-900 mb-4">All Molecular Properties</h3>
              
              {Object.entries(propertyCategories).map(([category, props]) => (
                <div key={category} className="mb-6 last:mb-0">
                  <h4 className="text-sm font-medium text-gray-500 uppercase tracking-wide mb-3">{category}</h4>
                  <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-5 gap-3">
                    {props.map((prop) => (
                      result.properties && result.properties[prop] !== undefined && (
                        <div key={prop} className="bg-gray-50 rounded-lg p-3">
                          <dt className="text-xs text-gray-500">
                            {propertyLabels[prop] || prop.replace(/_/g, ' ')}
                          </dt>
                          <dd className="text-lg font-semibold text-gray-900 mt-1">
                            {formatValue(prop, result.properties[prop])}
                          </dd>
                        </div>
                      )
                    ))}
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
