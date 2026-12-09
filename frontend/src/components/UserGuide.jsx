import { useState } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { useTranslation } from 'react-i18next'
import {
  ChevronDown,
  ChevronRight,
  FlaskConical,
  Search,
  Activity,
  Atom,
  Filter,
  MessageCircle,
  CheckCircle,
  ArrowRight,
  AlertTriangle,
  Lightbulb,
  Clock,
  FileInput,
  FileOutput,
  Settings2,
  Play
} from 'lucide-react'
import { cn } from '../lib/utils'

// Video tutorials for different features
const videoTutorials = import.meta.env.VITE_TUTORIAL_VIDEOS === 'true' ? [
  {
    id: 'agent',
    titleKey: 'guide.videoTutorial.videos.agent.title',
    descKey: 'guide.videoTutorial.videos.agent.description',
    src: '/videos/DrugMiner-Agent.mp4',
    poster: '/images/video-poster-agent.png'
  },
  {
    id: 'similarity',
    titleKey: 'guide.videoTutorial.videos.similarity.title',
    descKey: 'guide.videoTutorial.videos.similarity.description',
    src: '/videos/DrugMiner-similarity.mp4',
    poster: '/images/video-poster-similarity.png'
  },
  {
    id: 'generation',
    titleKey: 'guide.videoTutorial.videos.generation.title',
    descKey: 'guide.videoTutorial.videos.generation.description',
    src: '/videos/DrugMiner-generation.mp4',
    poster: '/images/video-poster-generation.png'
  },
  {
    id: 'property',
    titleKey: 'guide.videoTutorial.videos.property.title',
    descKey: 'guide.videoTutorial.videos.property.description',
    src: '/videos/DrugMiner-property.mp4',
    poster: '/images/video-poster-property.png'
  },
  {
    id: 'analysis',
    titleKey: 'guide.videoTutorial.videos.analysis.title',
    descKey: 'guide.videoTutorial.videos.analysis.description',
    src: '/videos/DrugMiner-analysis.mp4',
    poster: '/images/video-poster-analysis.png'
  }
] : []

const toolGuides = [
  {
    id: 'validation',
    icon: FlaskConical,
    titleKey: 'guide.tools.validation.title',
    descKey: 'guide.tools.validation.description',
    inputs: [
      { name: 'SMILES', type: 'string', required: true, descKey: 'guide.tools.validation.inputs.smiles' }
    ],
    outputs: [
      { name: 'valid', type: 'boolean', descKey: 'guide.tools.validation.outputs.valid' },
      { name: 'canonical_smiles', type: 'string', descKey: 'guide.tools.validation.outputs.canonical' },
      { name: 'properties', type: 'object', descKey: 'guide.tools.validation.outputs.properties' },
      { name: 'image', type: 'base64', descKey: 'guide.tools.validation.outputs.image' }
    ],
    tipsKey: 'guide.tools.validation.tips',
    exampleSmiles: 'CC(=O)Oc1ccccc1C(=O)O'
  },
  {
    id: 'similarity',
    icon: Search,
    titleKey: 'guide.tools.similarity.title',
    descKey: 'guide.tools.similarity.description',
    inputs: [
      { name: 'query_smiles', type: 'string', required: true, descKey: 'guide.tools.similarity.inputs.query' },
      { name: 'method', type: 'enum', required: false, descKey: 'guide.tools.similarity.inputs.method', options: ['fingerprint', 'ouroboros', 'pharmprofile'] },
      { name: 'library', type: 'string', required: false, descKey: 'guide.tools.similarity.inputs.library' },
      { name: 'top_k', type: 'integer', required: false, descKey: 'guide.tools.similarity.inputs.topk', default: '10' },
      { name: 'fingerprint_type', type: 'enum', required: false, descKey: 'guide.tools.similarity.inputs.fptype', options: ['morgan', 'rdkit', 'maccs'] }
    ],
    outputs: [
      { name: 'results', type: 'array', descKey: 'guide.tools.similarity.outputs.results' },
      { name: 'similarity_scores', type: 'float[]', descKey: 'guide.tools.similarity.outputs.scores' }
    ],
    tipsKey: 'guide.tools.similarity.tips'
  },
  {
    id: 'prediction',
    icon: Activity,
    titleKey: 'guide.tools.prediction.title',
    descKey: 'guide.tools.prediction.description',
    inputs: [
      { name: 'smiles_list', type: 'string[]', required: true, descKey: 'guide.tools.prediction.inputs.smiles' },
      { name: 'predictor', type: 'string', required: true, descKey: 'guide.tools.prediction.inputs.predictor', options: ['Caco2', 'CHEMBL4792_Ki', 'Solubility', 'Lipophilicity'] }
    ],
    outputs: [
      { name: 'predictions', type: 'array', descKey: 'guide.tools.prediction.outputs.predictions' },
      { name: 'task_type', type: 'string', descKey: 'guide.tools.prediction.outputs.tasktype' }
    ],
    tipsKey: 'guide.tools.prediction.tips'
  },
  {
    id: 'generation',
    icon: Atom,
    titleKey: 'guide.tools.generation.title',
    descKey: 'guide.tools.generation.description',
    inputs: [
      { name: 'seed_smiles', type: 'string', required: true, descKey: 'guide.tools.generation.inputs.seed' },
      { name: 'target_smiles', type: 'string', required: false, descKey: 'guide.tools.generation.inputs.target' },
      { name: 'mode', type: 'enum', required: true, descKey: 'guide.tools.generation.inputs.mode', options: ['scaffold_hopping', 'optimization', 'random_walk', 'migration'] },
      { name: 'replica_num', type: 'integer', required: false, descKey: 'guide.tools.generation.inputs.replica', default: '3' },
      { name: 'steps', type: 'integer', required: false, descKey: 'guide.tools.generation.inputs.steps', default: '200' },
      { name: 'navigators', type: 'string[]', required: false, descKey: 'guide.tools.generation.inputs.navigators' },
      { name: 'temperature', type: 'float', required: false, descKey: 'guide.tools.generation.inputs.temp', default: '0.6' },
      { name: 'loudness', type: 'float', required: false, descKey: 'guide.tools.generation.inputs.loudness', default: '0.4' }
    ],
    outputs: [
      { name: 'molecules', type: 'array', descKey: 'guide.tools.generation.outputs.molecules' },
      { name: 'similarity', type: 'float[]', descKey: 'guide.tools.generation.outputs.similarity' },
      { name: 'properties', type: 'object[]', descKey: 'guide.tools.generation.outputs.properties' }
    ],
    tipsKey: 'guide.tools.generation.tips',
    warningKey: 'guide.tools.generation.warning'
  },
  {
    id: 'screening',
    icon: Filter,
    titleKey: 'guide.tools.screening.title',
    descKey: 'guide.tools.screening.description',
    inputs: [
      { name: 'smiles_list', type: 'string[]', required: true, descKey: 'guide.tools.screening.inputs.smiles' },
      { name: 'protein_sequence', type: 'string', required: true, descKey: 'guide.tools.screening.inputs.protein' },
      { name: 'top_k', type: 'integer', required: false, descKey: 'guide.tools.screening.inputs.topk', default: '10' }
    ],
    outputs: [
      { name: 'rankings', type: 'array', descKey: 'guide.tools.screening.outputs.rankings' },
      { name: 'log10_ic50', type: 'float[]', descKey: 'guide.tools.screening.outputs.ic50' },
      { name: 'binder_probability', type: 'float[]', descKey: 'guide.tools.screening.outputs.binder' }
    ],
    tipsKey: 'guide.tools.screening.tips',
    warningKey: 'guide.tools.screening.warning'
  },
  {
    id: 'agent',
    icon: MessageCircle,
    titleKey: 'guide.tools.agent.title',
    descKey: 'guide.tools.agent.description',
    inputs: [
      { name: 'message', type: 'string', required: true, descKey: 'guide.tools.agent.inputs.message' },
      { name: 'history', type: 'array', required: false, descKey: 'guide.tools.agent.inputs.history' }
    ],
    outputs: [
      { name: 'response', type: 'string', descKey: 'guide.tools.agent.outputs.response' },
      { name: 'tool_calls', type: 'array', descKey: 'guide.tools.agent.outputs.toolcalls' }
    ],
    tipsKey: 'guide.tools.agent.tips'
  }
]

function ToolGuideCard({ guide, isExpanded, onToggle, t }) {
  const Icon = guide.icon
  
  return (
    <div className="border border-gray-200 rounded-lg overflow-hidden">
      <button
        onClick={onToggle}
        className="w-full px-5 py-4 flex items-center justify-between hover:bg-gray-50 transition-colors"
      >
        <div className="flex items-center space-x-3">
          <div className="w-10 h-10 rounded-lg bg-gradient-to-br from-primary-100 to-purple-100 flex items-center justify-center">
            <Icon className="w-5 h-5 text-primary-600" />
          </div>
          <div className="text-left">
            <h3 className="font-semibold text-gray-900">{t(guide.titleKey)}</h3>
            <p className="text-sm text-gray-500">{t(guide.descKey)}</p>
          </div>
        </div>
        {isExpanded ? (
          <ChevronDown className="w-5 h-5 text-gray-400" />
        ) : (
          <ChevronRight className="w-5 h-5 text-gray-400" />
        )}
      </button>
      
      <AnimatePresence>
        {isExpanded && (
          <motion.div
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: 'auto', opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            className="overflow-hidden"
          >
            <div className="px-5 py-4 border-t border-gray-100 bg-gray-50 space-y-5">
              {/* Inputs */}
              <div>
                <h4 className="flex items-center text-sm font-semibold text-gray-900 mb-3">
                  <FileInput className="w-4 h-4 mr-2 text-primary-500" />
                  {t('guide.inputs')}
                </h4>
                <div className="space-y-2">
                  {guide.inputs.map((input, idx) => (
                    <div key={idx} className="flex items-start p-3 bg-white rounded-lg border border-gray-100">
                      <div className="flex-1">
                        <div className="flex items-center space-x-2">
                          <code className="text-sm font-mono text-primary-600">{input.name}</code>
                          <span className="text-xs px-1.5 py-0.5 bg-gray-100 text-gray-600 rounded">{input.type}</span>
                          {input.required && (
                            <span className="text-xs px-1.5 py-0.5 bg-red-100 text-red-600 rounded">{t('guide.required')}</span>
                          )}
                          {input.default && (
                            <span className="text-xs text-gray-500">{t('guide.default')}: {input.default}</span>
                          )}
                        </div>
                        <p className="text-sm text-gray-600 mt-1">{t(input.descKey)}</p>
                        {input.options && (
                          <div className="flex flex-wrap gap-1 mt-2">
                            {input.options.map((opt, i) => (
                              <span key={i} className="text-xs px-2 py-1 bg-gray-100 text-gray-700 rounded-full">{opt}</span>
                            ))}
                          </div>
                        )}
                      </div>
                    </div>
                  ))}
                </div>
              </div>
              
              {/* Outputs */}
              <div>
                <h4 className="flex items-center text-sm font-semibold text-gray-900 mb-3">
                  <FileOutput className="w-4 h-4 mr-2 text-green-500" />
                  {t('guide.outputs')}
                </h4>
                <div className="space-y-2">
                  {guide.outputs.map((output, idx) => (
                    <div key={idx} className="flex items-start p-3 bg-white rounded-lg border border-gray-100">
                      <div className="flex-1">
                        <div className="flex items-center space-x-2">
                          <code className="text-sm font-mono text-green-600">{output.name}</code>
                          <span className="text-xs px-1.5 py-0.5 bg-gray-100 text-gray-600 rounded">{output.type}</span>
                        </div>
                        <p className="text-sm text-gray-600 mt-1">{t(output.descKey)}</p>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
              
              {/* Tips */}
              {guide.tipsKey && (
                <div className="p-4 bg-blue-50 border border-blue-200 rounded-lg">
                  <div className="flex items-start space-x-2">
                    <Lightbulb className="w-5 h-5 text-blue-500 mt-0.5" />
                    <div>
                      <h4 className="font-medium text-blue-900 mb-1">{t('guide.tips')}</h4>
                      <p className="text-sm text-blue-800">{t(guide.tipsKey)}</p>
                    </div>
                  </div>
                </div>
              )}
              
              {/* Warning */}
              {guide.warningKey && (
                <div className="p-4 bg-orange-50 border border-orange-200 rounded-lg">
                  <div className="flex items-start space-x-2">
                    <AlertTriangle className="w-5 h-5 text-orange-500 mt-0.5" />
                    <div>
                      <h4 className="font-medium text-orange-900 mb-1">{t('guide.warning')}</h4>
                      <p className="text-sm text-orange-800">{t(guide.warningKey)}</p>
                    </div>
                  </div>
                </div>
              )}
              
              {/* Example */}
              {guide.exampleSmiles && (
                <div className="p-4 bg-gray-100 rounded-lg">
                  <h4 className="text-sm font-medium text-gray-900 mb-2">{t('guide.example')}</h4>
                  <code className="text-sm font-mono text-gray-700 bg-white px-2 py-1 rounded border">
                    {guide.exampleSmiles}
                  </code>
                </div>
              )}
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}

export default function UserGuide() {
  const { t } = useTranslation()
  const [expandedTool, setExpandedTool] = useState(null)
  
  return (
    <div className="space-y-4">
      <div className="mb-6">
        <h3 className="text-lg font-semibold text-gray-900 mb-2">{t('guide.title')}</h3>
        <p className="text-sm text-gray-600">{t('guide.description')}</p>
      </div>
      
      {/* Optional, separately supplied tutorial videos. */}
      {videoTutorials.length > 0 && <div className="mb-8 p-5 bg-gradient-to-r from-blue-50 to-indigo-50 border border-blue-200 rounded-lg">
        <h3 className="font-semibold text-gray-900 mb-4 flex items-center">
          <svg xmlns="http://www.w3.org/2000/svg" className="w-5 h-5 mr-2 text-blue-600" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
            <polygon points="5 3 19 12 5 21 5 3"></polygon>
          </svg>
          {t('guide.videoTutorial.title', 'Video Tutorials')}
        </h3>
        <p className="text-sm text-gray-600 mb-4">{t('guide.videoTutorial.description', 'Watch these videos to learn how to use DrugMiner effectively.')}</p>
        
        {/* Video Grid */}
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {videoTutorials.map((video) => (
            <div key={video.id} className="bg-white rounded-lg overflow-hidden shadow-sm border border-gray-100">
              <div className="relative" style={{ paddingBottom: '56.25%' }}>
                <video
                  className="absolute top-0 left-0 w-full h-full"
                  controls
                  poster={undefined}
                  preload="metadata"
                >
                  <source src={video.src} type="video/mp4" />
                  {t('guide.videoTutorial.notSupported', 'Your browser does not support the video tag.')}
                </video>
              </div>
              <div className="p-3">
                <h4 className="font-medium text-gray-900 text-sm">{t(video.titleKey, video.id)}</h4>
                <p className="text-xs text-gray-500 mt-1">{t(video.descKey, '')}</p>
              </div>
            </div>
          ))}
        </div>
      </div>}
      
      {toolGuides.map((guide) => (
        <ToolGuideCard
          key={guide.id}
          guide={guide}
          isExpanded={expandedTool === guide.id}
          onToggle={() => setExpandedTool(expandedTool === guide.id ? null : guide.id)}
          t={t}
        />
      ))}
      
      {/* General Tips */}
      <div className="mt-8 p-5 bg-gradient-to-r from-primary-50 to-purple-50 border border-primary-200 rounded-lg">
        <h3 className="font-semibold text-gray-900 mb-3 flex items-center">
          <Settings2 className="w-5 h-5 mr-2 text-primary-600" />
          {t('guide.generalTips.title')}
        </h3>
        <ul className="space-y-2 text-sm text-gray-700">
          <li className="flex items-start">
            <CheckCircle className="w-4 h-4 text-green-500 mr-2 mt-0.5" />
            {t('guide.generalTips.tip1')}
          </li>
          <li className="flex items-start">
            <CheckCircle className="w-4 h-4 text-green-500 mr-2 mt-0.5" />
            {t('guide.generalTips.tip2')}
          </li>
          <li className="flex items-start">
            <CheckCircle className="w-4 h-4 text-green-500 mr-2 mt-0.5" />
            {t('guide.generalTips.tip3')}
          </li>
          <li className="flex items-start">
            <CheckCircle className="w-4 h-4 text-green-500 mr-2 mt-0.5" />
            {t('guide.generalTips.tip4')}
          </li>
          <li className="flex items-start">
            <Clock className="w-4 h-4 text-orange-500 mr-2 mt-0.5" />
            {t('guide.generalTips.tip5')}
          </li>
        </ul>
      </div>
    </div>
  )
}
