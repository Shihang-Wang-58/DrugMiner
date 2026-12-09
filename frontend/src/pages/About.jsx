import { motion } from 'framer-motion'
import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { 
  Bot, 
  Github, 
  BookOpen, 
  Code, 
  Server,
  Cpu,
  Database,
  Terminal,
  ExternalLink,
  Atom,
  Search,
  Activity,
  FlaskConical,
  Filter,
  MessageCircle,
  Zap,
  Target,
  Layers,
  ArrowRight,
  CheckCircle,
  AlertCircle,
  HelpCircle
} from 'lucide-react'
import { cn } from '../lib/utils'
import UserGuide from '../components/UserGuide'

export default function About() {
  const { t } = useTranslation()
  const [activeSection, setActiveSection] = useState('overview')

  const sections = [
    { id: 'overview', titleKey: 'about.nav.overview' },
    { id: 'userguide', titleKey: 'about.nav.userguide' },
    { id: 'architecture', titleKey: 'about.nav.architecture' },
    { id: 'features', titleKey: 'about.nav.features' },
    { id: 'api', titleKey: 'about.nav.api' },
    { id: 'input', titleKey: 'about.nav.input' },
    { id: 'limitations', titleKey: 'about.nav.limitations' },
    { id: 'installation', titleKey: 'about.nav.installation' },
  ]

  const techStack = [
    { name: 'Ouroboros', descriptionKey: 'about.tech.ouroboros', icon: Atom },
    { name: 'PharmProfiler', descriptionKey: 'about.tech.pharmprofiler', icon: Target },
    { name: 'PyTorch', descriptionKey: 'about.tech.pytorch', icon: Code },
    { name: 'FastAPI', descriptionKey: 'about.tech.fastapi', icon: Server },
    { name: 'React', descriptionKey: 'about.tech.react', icon: Terminal },
    { name: 'RDKit', descriptionKey: 'about.tech.rdkit', icon: Database },
  ]

  const features = [
    {
      icon: FlaskConical,
      titleKey: 'about.features.analysis.title',
      descriptionKey: 'about.features.analysis.description',
    },
    {
      icon: Search,
      titleKey: 'about.features.similarity.title',
      descriptionKey: 'about.features.similarity.description',
    },
    {
      icon: Activity,
      titleKey: 'about.features.prediction.title',
      descriptionKey: 'about.features.prediction.description',
    },
    {
      icon: Atom,
      titleKey: 'about.features.generation.title',
      descriptionKey: 'about.features.generation.description',
    },
    {
      icon: Filter,
      titleKey: 'about.features.screening.title',
      descriptionKey: 'about.features.screening.description',
    },
    {
      icon: MessageCircle,
      titleKey: 'about.features.agent.title',
      descriptionKey: 'about.features.agent.description',
    },
  ]

  const apiEndpoints = [
    { 
      categoryKey: 'about.api.categories.analysis',
      endpoints: [
        { method: 'POST', path: '/api/analysis/validate', descriptionKey: 'about.api.endpoints.validate' },
        { method: 'POST', path: '/api/analysis/encode', descriptionKey: 'about.api.endpoints.encode' },
        { method: 'POST', path: '/api/analysis/cluster', descriptionKey: 'about.api.endpoints.cluster' },
      ]
    },
    {
      categoryKey: 'about.api.categories.prediction',
      endpoints: [
        { method: 'POST', path: '/api/prediction/predict', descriptionKey: 'about.api.endpoints.predict' },
        { method: 'GET', path: '/api/prediction/available', descriptionKey: 'about.api.endpoints.available' },
      ]
    },
    {
      categoryKey: 'about.api.categories.similarity',
      endpoints: [
        { method: 'POST', path: '/api/screening/similarity', descriptionKey: 'about.api.endpoints.similarity' },
        { method: 'POST', path: '/api/screening/batch', descriptionKey: 'about.api.endpoints.batch' },
      ]
    },
    {
      categoryKey: 'about.api.categories.generation',
      endpoints: [
        { method: 'POST', path: '/api/generation/simple', descriptionKey: 'about.api.endpoints.simple' },
        { method: 'POST', path: '/api/generation/check', descriptionKey: 'about.api.endpoints.check' },
        { method: 'POST', path: '/api/generation/exploration', descriptionKey: 'about.api.endpoints.exploration' },
        { method: 'POST', path: '/api/generation/migration', descriptionKey: 'about.api.endpoints.migration' },
        { method: 'POST', path: '/api/generation/fusion', descriptionKey: 'about.api.endpoints.fusion' },
      ]
    },
    {
      categoryKey: 'about.api.categories.agent',
      endpoints: [
        { method: 'POST', path: '/api/agent/chat', descriptionKey: 'about.api.endpoints.chat' },
        { method: 'GET', path: '/api/agent/tools', descriptionKey: 'about.api.endpoints.tools' },
      ]
    },
  ]

  const generationModes = [
    {
      modeKey: 'about.modes.scaffold.mode',
      descriptionKey: 'about.modes.scaffold.description',
      useCaseKey: 'about.modes.scaffold.useCase',
    },
    {
      modeKey: 'about.modes.optimization.mode',
      descriptionKey: 'about.modes.optimization.description',
      useCaseKey: 'about.modes.optimization.useCase',
    },
    {
      modeKey: 'about.modes.randomwalk.mode',
      descriptionKey: 'about.modes.randomwalk.description',
      useCaseKey: 'about.modes.randomwalk.useCase',
    },
    {
      modeKey: 'about.modes.migration.mode',
      descriptionKey: 'about.modes.migration.description',
      useCaseKey: 'about.modes.migration.useCase',
    },
  ]

  return (
    <div className="bg-mesh min-h-screen">
      {/* Header */}
      <section className="py-16 bg-gradient-to-b from-primary-50/50 to-transparent">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 lg:px-8 text-center">
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            className="inline-flex items-center space-x-2 bg-white/80 backdrop-blur-sm rounded-full px-4 py-2 shadow-sm border border-gray-100 mb-6"
          >
            <BookOpen className="w-4 h-4 text-primary-500" />
            <span className="text-sm font-medium text-gray-600">{t('about.documentation')}</span>
          </motion.div>
          
          <motion.h1
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.1 }}
            className="text-4xl md:text-5xl font-heading font-bold text-gray-900 mb-4"
          >
            {t('about.title')}
          </motion.h1>
          <motion.p
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.2 }}
            className="text-xl text-gray-600 max-w-3xl mx-auto"
          >
            {t('about.subtitle')}
          </motion.p>
        </div>
      </section>

      {/* Navigation */}
      <nav className="sticky top-16 z-40 bg-white/80 backdrop-blur-md border-b border-gray-200 py-3">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="flex space-x-1 overflow-x-auto">
            {sections.map((section) => (
              <a
                key={section.id}
                href={`#${section.id}`}
                onClick={() => setActiveSection(section.id)}
                className={cn(
                  "px-4 py-2 text-sm font-medium rounded-lg whitespace-nowrap transition-colors",
                  activeSection === section.id
                    ? "bg-primary-100 text-primary-700"
                    : "text-gray-600 hover:bg-gray-100"
                )}
              >
                {t(section.titleKey)}
              </a>
            ))}
          </div>
        </div>
      </nav>

      <div className="max-w-6xl mx-auto px-4 sm:px-6 lg:px-8 py-12">
        {/* Overview Section */}
        <section id="overview" className="mb-16 scroll-mt-32">
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true }}
            className="card p-8"
          >
            <h2 className="text-2xl font-bold text-gray-900 mb-6 flex items-center">
              <Layers className="w-6 h-6 mr-3 text-primary-500" />
              {t('about.nav.overview')}
            </h2>
            
            <div className="prose prose-lg max-w-none text-gray-600 mb-8">
              <p>
                {t('about.overview.intro')}
              </p>
              <p>
                {t('about.overview.description')}
              </p>
            </div>
            
            {/* Ouroboros Architecture Image */}
            <div className="mb-8 flex justify-center">
              <div className="relative max-w-3xl w-full">
                <img 
                  src="/images/ouroboros.png" 
                  alt="Ouroboros Model Architecture"
                  className="w-full rounded-xl shadow-lg border border-gray-100"
                />
                <p className="text-center text-sm text-gray-500 mt-3">
                  {t('about.overview.imageCaption') || 'Ouroboros Molecular Foundation Model Architecture'}
                </p>
              </div>
            </div>
            
            {/* Video Placeholder - Uncomment when demo video is ready */}
            {/* 
            <div className="mb-8">
              <h3 className="text-lg font-semibold text-gray-900 mb-4">{t('about.overview.demoVideo') || 'Demo Video'}</h3>
              <div className="relative max-w-4xl mx-auto aspect-video bg-gray-900 rounded-xl overflow-hidden shadow-lg">
                <video 
                  src="/videos/demo.mp4" 
                  controls
                  poster="/images/video-poster.jpg"
                  className="w-full h-full object-cover"
                >
                  Your browser does not support the video tag.
                </video>
              </div>
            </div>
            */}

            <h3 className="text-lg font-semibold text-gray-900 mb-4">{t('about.overview.capabilities')}</h3>
            <div className="grid md:grid-cols-2 gap-4 mb-8">
              <div className="flex items-start space-x-3 p-4 bg-gray-50 rounded-lg">
                <Zap className="w-5 h-5 text-primary-500 mt-0.5" />
                <div>
                  <h4 className="font-medium text-gray-900">{t('about.overview.api.title')}</h4>
                  <p className="text-sm text-gray-600">{t('about.overview.api.description')}</p>
                </div>
              </div>
              <div className="flex items-start space-x-3 p-4 bg-gray-50 rounded-lg">
                <Database className="w-5 h-5 text-primary-500 mt-0.5" />
                <div>
                  <h4 className="font-medium text-gray-900">{t('about.overview.libraries.title')}</h4>
                  <p className="text-sm text-gray-600">{t('about.overview.libraries.description')}</p>
                </div>
              </div>
              <div className="flex items-start space-x-3 p-4 bg-gray-50 rounded-lg">
                <MessageCircle className="w-5 h-5 text-primary-500 mt-0.5" />
                <div>
                  <h4 className="font-medium text-gray-900">{t('about.overview.agent.title')}</h4>
                  <p className="text-sm text-gray-600">{t('about.overview.agent.description')}</p>
                </div>
              </div>
              <div className="flex items-start space-x-3 p-4 bg-gray-50 rounded-lg">
                <Atom className="w-5 h-5 text-primary-500 mt-0.5" />
                <div>
                  <h4 className="font-medium text-gray-900">{t('about.overview.generative.title')}</h4>
                  <p className="text-sm text-gray-600">{t('about.overview.generative.description')}</p>
                </div>
              </div>
            </div>

            <h3 className="text-lg font-semibold text-gray-900 mb-4">{t('about.overview.techStack')}</h3>
            <div className="grid grid-cols-2 md:grid-cols-3 gap-4">
              {techStack.map((tech, index) => (
                <motion.div
                  key={tech.name}
                  initial={{ opacity: 0, y: 20 }}
                  whileInView={{ opacity: 1, y: 0 }}
                  viewport={{ once: true }}
                  transition={{ delay: index * 0.05 }}
                  className="p-4 border border-gray-200 rounded-lg text-center hover:shadow-md transition-shadow"
                >
                  <div className="w-10 h-10 rounded-lg bg-gradient-to-br from-primary-100 to-purple-100 flex items-center justify-center mx-auto mb-3">
                    <tech.icon className="w-5 h-5 text-primary-600" />
                  </div>
                  <h4 className="font-semibold text-gray-900 text-sm">{tech.name}</h4>
                  <p className="text-xs text-gray-500 mt-1">{t(tech.descriptionKey)}</p>
                </motion.div>
              ))}
            </div>
          </motion.div>
        </section>

        {/* User Guide Section */}
        <section id="userguide" className="mb-16 scroll-mt-32">
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true }}
            className="card p-8"
          >
            <h2 className="text-2xl font-bold text-gray-900 mb-6 flex items-center">
              <HelpCircle className="w-6 h-6 mr-3 text-primary-500" />
              {t('about.nav.userguide')}
            </h2>
            <UserGuide />
          </motion.div>
        </section>

        {/* Architecture Section */}
        <section id="architecture" className="mb-16 scroll-mt-32">
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true }}
            className="card p-8"
          >
            <h2 className="text-2xl font-bold text-gray-900 mb-6 flex items-center">
              <Cpu className="w-6 h-6 mr-3 text-primary-500" />
              {t('about.nav.architecture')}
            </h2>
            
            <div className="prose prose-lg max-w-none text-gray-600 mb-8">
              <p>
                {t('about.architecture.description')}
              </p>
            </div>

            <h3 className="text-lg font-semibold text-gray-900 mb-4">{t('about.architecture.coreComponents')}</h3>
            <div className="grid md:grid-cols-2 gap-4 mb-8">
              <div className="p-5 border border-gray-200 rounded-lg">
                <h4 className="font-semibold text-gray-900 mb-2">{t('about.architecture.encoder.title')}</h4>
                <p className="text-sm text-gray-600">
                  {t('about.architecture.encoder.description')}
                </p>
              </div>
              <div className="p-5 border border-gray-200 rounded-lg">
                <h4 className="font-semibold text-gray-900 mb-2">{t('about.architecture.decoder.title')}</h4>
                <p className="text-sm text-gray-600">
                  {t('about.architecture.decoder.description')}
                </p>
              </div>
              <div className="p-5 border border-gray-200 rounded-lg">
                <h4 className="font-semibold text-gray-900 mb-2">{t('about.architecture.predictors.title')}</h4>
                <p className="text-sm text-gray-600">
                  {t('about.architecture.predictors.description')}
                </p>
              </div>
              <div className="p-5 border border-gray-200 rounded-lg">
                <h4 className="font-semibold text-gray-900 mb-2">{t('about.architecture.pooling.title')}</h4>
                <p className="text-sm text-gray-600">
                  {t('about.architecture.pooling.description')}
                </p>
              </div>
            </div>

            <h3 className="text-lg font-semibold text-gray-900 mb-4">{t('about.architecture.generationModes')}</h3>
            <div className="space-y-3">
              {generationModes.map((mode, index) => (
                <div key={index} className="p-4 bg-gray-50 rounded-lg">
                  <div className="flex items-center justify-between mb-2">
                    <h4 className="font-semibold text-gray-900">{t(mode.modeKey)}</h4>
                    <span className="text-xs bg-primary-100 text-primary-700 px-2 py-1 rounded-full">
                      {t(mode.useCaseKey)}
                    </span>
                  </div>
                  <p className="text-sm text-gray-600">{t(mode.descriptionKey)}</p>
                </div>
              ))}
            </div>
          </motion.div>
        </section>

        {/* Features Section */}
        <section id="features" className="mb-16 scroll-mt-32">
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true }}
            className="card p-8"
          >
            <h2 className="text-2xl font-bold text-gray-900 mb-6 flex items-center">
              <Bot className="w-6 h-6 mr-3 text-primary-500" />
              {t('about.nav.features')}
            </h2>
            
            <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-6">
              {features.map((feature, index) => (
                <motion.div
                  key={index}
                  initial={{ opacity: 0, y: 20 }}
                  whileInView={{ opacity: 1, y: 0 }}
                  viewport={{ once: true }}
                  transition={{ delay: index * 0.05 }}
                  className="p-5 border border-gray-200 rounded-lg hover:shadow-md transition-shadow"
                >
                  <div className="w-12 h-12 rounded-xl bg-gradient-to-br from-primary-100 to-purple-100 flex items-center justify-center mb-4">
                    <feature.icon className="w-6 h-6 text-primary-600" />
                  </div>
                  <h3 className="font-semibold text-gray-900 mb-2">{t(feature.titleKey)}</h3>
                  <p className="text-sm text-gray-600">{t(feature.descriptionKey)}</p>
                </motion.div>
              ))}
            </div>
          </motion.div>
        </section>

        {/* API Documentation Section */}
        <section id="api" className="mb-16 scroll-mt-32">
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true }}
            className="card p-8"
          >
            <h2 className="text-2xl font-bold text-gray-900 mb-6 flex items-center">
              <Server className="w-6 h-6 mr-3 text-primary-500" />
              {t('about.nav.api')}
            </h2>
            
            <div className="prose prose-lg max-w-none text-gray-600 mb-8">
              <p>
                {t('about.apiDoc.description')}
              </p>
            </div>

            <div className="space-y-6">
              {apiEndpoints.map((category, catIndex) => (
                <div key={catIndex}>
                  <h3 className="text-lg font-semibold text-gray-900 mb-3">{t(category.categoryKey)}</h3>
                  <div className="overflow-hidden border border-gray-200 rounded-lg">
                    <table className="w-full">
                      <thead className="bg-gray-50">
                        <tr>
                          <th className="text-left px-4 py-3 text-sm font-semibold text-gray-900 w-20">{t('about.apiDoc.method')}</th>
                          <th className="text-left px-4 py-3 text-sm font-semibold text-gray-900">{t('about.apiDoc.endpoint')}</th>
                          <th className="text-left px-4 py-3 text-sm font-semibold text-gray-900">{t('about.apiDoc.descriptionCol')}</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-gray-100">
                        {category.endpoints.map((endpoint, endIndex) => (
                          <tr key={endIndex} className="hover:bg-gray-50">
                            <td className="px-4 py-3">
                              <span className={cn(
                                "inline-flex items-center px-2 py-1 rounded text-xs font-medium",
                                endpoint.method === 'POST' ? "bg-green-100 text-green-700" : "bg-blue-100 text-blue-700"
                              )}>
                                {endpoint.method}
                              </span>
                            </td>
                            <td className="px-4 py-3">
                              <code className="text-sm text-primary-600 bg-gray-100 px-2 py-1 rounded">
                                {endpoint.path}
                              </code>
                            </td>
                            <td className="px-4 py-3 text-sm text-gray-600">{t(endpoint.descriptionKey)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              ))}
            </div>

            <div className="mt-8 p-4 bg-blue-50 rounded-lg border border-blue-200">
              <p className="text-sm text-blue-800">
                <strong>{t('about.apiDoc.interactiveTitle')}</strong> {t('about.apiDoc.interactiveDesc')}
              </p>
            </div>
          </motion.div>
        </section>

        {/* Input Requirements Section */}
        <section id="input" className="mb-16 scroll-mt-32">
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true }}
            className="card p-8"
          >
            <h2 className="text-2xl font-bold text-gray-900 mb-6 flex items-center">
              <Target className="w-6 h-6 mr-3 text-primary-500" />
              {t('about.nav.input')}
            </h2>
            
            <div className="grid md:grid-cols-2 gap-6">
              <div className="p-5 border border-gray-200 rounded-lg">
                <h3 className="font-semibold text-gray-900 mb-3">{t('about.input.smiles.title')}</h3>
                <ul className="space-y-2 text-sm text-gray-600">
                  <li className="flex items-start">
                    <CheckCircle className="w-4 h-4 text-green-500 mr-2 mt-0.5" />
                    {t('about.input.smiles.valid')}
                  </li>
                  <li className="flex items-start">
                    <CheckCircle className="w-4 h-4 text-green-500 mr-2 mt-0.5" />
                    {t('about.input.smiles.canonical')}
                  </li>
                  <li className="flex items-start">
                    <CheckCircle className="w-4 h-4 text-green-500 mr-2 mt-0.5" />
                    {t('about.input.smiles.stereo')}
                  </li>
                  <li className="flex items-start">
                    <CheckCircle className="w-4 h-4 text-green-500 mr-2 mt-0.5" />
                    {t('about.input.smiles.auto')}
                  </li>
                </ul>
              </div>

              <div className="p-5 border border-gray-200 rounded-lg">
                <h3 className="font-semibold text-gray-900 mb-3">{t('about.input.generation.title')}</h3>
                <ul className="space-y-2 text-sm text-gray-600">
                  <li className="flex items-start">
                    <ArrowRight className="w-4 h-4 text-primary-500 mr-2 mt-0.5" />
                    <span><strong>{t('about.input.generation.replica')}:</strong> 1-100 ({t('common.default')}: 10)</span>
                  </li>
                  <li className="flex items-start">
                    <ArrowRight className="w-4 h-4 text-primary-500 mr-2 mt-0.5" />
                    <span><strong>{t('about.input.generation.steps')}:</strong> 100-1200 ({t('common.default')}: 600)</span>
                  </li>
                  <li className="flex items-start">
                    <ArrowRight className="w-4 h-4 text-primary-500 mr-2 mt-0.5" />
                    <span><strong>{t('about.input.generation.temp')}:</strong> 0.1-1.0 ({t('common.default')}: 0.6)</span>
                  </li>
                  <li className="flex items-start">
                    <ArrowRight className="w-4 h-4 text-primary-500 mr-2 mt-0.5" />
                    <span><strong>{t('about.input.generation.noise')}:</strong> 0.1-0.8 ({t('common.default')}: 0.4)</span>
                  </li>
                  <li className="flex items-start">
                    <ArrowRight className="w-4 h-4 text-primary-500 mr-2 mt-0.5" />
                    <span><strong>{t('about.input.generation.lr')}:</strong> 1e-5 to 1e-4</span>
                  </li>
                </ul>
              </div>

              <div className="p-5 border border-gray-200 rounded-lg">
                <h3 className="font-semibold text-gray-900 mb-3">{t('about.input.similarity.title')}</h3>
                <ul className="space-y-2 text-sm text-gray-600">
                  <li className="flex items-start">
                    <CheckCircle className="w-4 h-4 text-green-500 mr-2 mt-0.5" />
                    {t('about.input.similarity.single')}
                  </li>
                  <li className="flex items-start">
                    <CheckCircle className="w-4 h-4 text-green-500 mr-2 mt-0.5" />
                    {t('about.input.similarity.method')}
                  </li>
                  <li className="flex items-start">
                    <CheckCircle className="w-4 h-4 text-green-500 mr-2 mt-0.5" />
                    {t('about.input.similarity.topk')}
                  </li>
                  <li className="flex items-start">
                    <CheckCircle className="w-4 h-4 text-green-500 mr-2 mt-0.5" />
                    {t('about.input.similarity.libraries')}
                  </li>
                </ul>
              </div>

              <div className="p-5 border border-gray-200 rounded-lg">
                <h3 className="font-semibold text-gray-900 mb-3">{t('about.input.prediction.title')}</h3>
                <ul className="space-y-2 text-sm text-gray-600">
                  <li className="flex items-start">
                    <CheckCircle className="w-4 h-4 text-green-500 mr-2 mt-0.5" />
                    {t('about.input.prediction.caco2')}
                  </li>
                  <li className="flex items-start">
                    <CheckCircle className="w-4 h-4 text-green-500 mr-2 mt-0.5" />
                    {t('about.input.prediction.solubility')}
                  </li>
                  <li className="flex items-start">
                    <CheckCircle className="w-4 h-4 text-green-500 mr-2 mt-0.5" />
                    {t('about.input.prediction.lipo')}
                  </li>
                  <li className="flex items-start">
                    <CheckCircle className="w-4 h-4 text-green-500 mr-2 mt-0.5" />
                    {t('about.input.prediction.batch')}
                  </li>
                </ul>
              </div>
            </div>
          </motion.div>
        </section>

        {/* Limitations Section */}
        <section id="limitations" className="mb-16 scroll-mt-32">
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true }}
            className="card p-8"
          >
            <h2 className="text-2xl font-bold text-gray-900 mb-6 flex items-center">
              <AlertCircle className="w-6 h-6 mr-3 text-orange-500" />
              {t('about.limitations.title')}
            </h2>
            
            <div className="grid md:grid-cols-2 gap-6">
              <div className="p-5 bg-orange-50 border border-orange-200 rounded-lg">
                <h3 className="font-semibold text-orange-900 mb-3">{t('about.limitations.current.title')}</h3>
                <ul className="space-y-2 text-sm text-orange-800">
                  <li>• {t('about.limitations.current.items.0')}</li>
                  <li>• {t('about.limitations.current.items.1')}</li>
                  <li>• {t('about.limitations.current.items.2')}</li>
                  <li>• {t('about.limitations.current.items.3')}</li>
                  <li>• {t('about.limitations.current.items.4')}</li>
                </ul>
              </div>

              <div className="p-5 bg-green-50 border border-green-200 rounded-lg">
                <h3 className="font-semibold text-green-900 mb-3">{t('about.limitations.bestPractices.title')}</h3>
                <ul className="space-y-2 text-sm text-green-800">
                  <li>• {t('about.limitations.bestPractices.items.0')}</li>
                  <li>• {t('about.limitations.bestPractices.items.1')}</li>
                  <li>• {t('about.limitations.bestPractices.items.2')}</li>
                  <li>• {t('about.limitations.bestPractices.items.3')}</li>
                  <li>• {t('about.limitations.bestPractices.items.4')}</li>
                </ul>
              </div>
            </div>
          </motion.div>
        </section>

        {/* Installation Section */}
        <section id="installation" className="mb-16 scroll-mt-32">
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true }}
            className="card p-8"
          >
            <h2 className="text-2xl font-bold text-gray-900 mb-6 flex items-center">
              <Terminal className="w-6 h-6 mr-3 text-primary-500" />
              {t('about.nav.installation')}
            </h2>
            
            <div className="prose prose-lg max-w-none text-gray-600 mb-6">
              <p>
                {t('about.installation.description')}
              </p>
            </div>

            <div className="space-y-6">
              <div>
                <h3 className="font-semibold text-gray-900 mb-3">{t('about.installation.requirements')}</h3>
                <div className="grid md:grid-cols-2 gap-4">
                  <div className="p-4 bg-gray-50 rounded-lg">
                    <h4 className="font-medium text-gray-900 mb-2">{t('about.installation.hardware.title')}</h4>
                    <ul className="text-sm text-gray-600 space-y-1">
                      <li>• RAM: 16 GB ({t('about.installation.hardware.min')} 8 GB)</li>
                      <li>• {t('about.installation.hardware.storage')}: 10 GB</li>
                      <li>• GPU: {t('about.installation.hardware.gpu')}</li>
                    </ul>
                  </div>
                  <div className="p-4 bg-gray-50 rounded-lg">
                    <h4 className="font-medium text-gray-900 mb-2">{t('about.installation.software.title')}</h4>
                    <ul className="text-sm text-gray-600 space-y-1">
                      <li>• Python: 3.9</li>
                      <li>• PyTorch: 2.2.1</li>
                      <li>• Node.js: &gt;= 24.14.1 ({t('about.installation.software.frontend')})</li>
                    </ul>
                  </div>
                </div>
              </div>

              <div>
                <h3 className="font-semibold text-gray-900 mb-3">{t('about.installation.quickStart')}</h3>
                <div className="bg-gray-900 rounded-lg p-4 overflow-x-auto">
                  <pre className="text-sm text-gray-100">
{`# After installing the dependencies listed in README.md
./drugminer init --example-library

# Configure your LLM API in config/.env, then start the backend
./drugminer api --host 127.0.0.1 --port 8001

# In a second terminal
./drugminer frontend --host 127.0.0.1 --port 3000`}
                  </pre>
                </div>
              </div>
            </div>
          </motion.div>
        </section>

        {/* Links Section */}
        <section className="mb-16">
          <div className="grid md:grid-cols-2 gap-6">
            <motion.a
              href="/tools"
              target="_blank"
              rel="noopener noreferrer"
              initial={{ opacity: 0, y: 20 }}
              whileInView={{ opacity: 1, y: 0 }}
              viewport={{ once: true }}
              className="card p-6 flex items-center space-x-4 hover:shadow-lg transition-shadow group"
            >
              <div className="w-14 h-14 rounded-xl bg-gray-900 flex items-center justify-center">
                <Github className="w-7 h-7 text-white" />
              </div>
              <div className="flex-1">
                <h3 className="font-semibold text-gray-900 group-hover:text-primary-600 transition-colors">
                  {t('about.links.github')}
                </h3>
                <p className="text-sm text-gray-500">{t('about.links.githubDesc')}</p>
              </div>
              <ExternalLink className="w-5 h-5 text-gray-400" />
            </motion.a>

            <motion.a
              href="/api/docs"
              target="_blank"
              rel="noopener noreferrer"
              initial={{ opacity: 0, y: 20 }}
              whileInView={{ opacity: 1, y: 0 }}
              viewport={{ once: true }}
              transition={{ delay: 0.1 }}
              className="card p-6 flex items-center space-x-4 hover:shadow-lg transition-shadow group"
            >
              <div className="w-14 h-14 rounded-xl bg-gradient-to-br from-primary-500 to-purple-500 flex items-center justify-center">
                <BookOpen className="w-7 h-7 text-white" />
              </div>
              <div className="flex-1">
                <h3 className="font-semibold text-gray-900 group-hover:text-primary-600 transition-colors">
                  {t('about.links.apiDocs')}
                </h3>
                <p className="text-sm text-gray-500">{t('about.links.apiDocsDesc')}</p>
              </div>
              <ExternalLink className="w-5 h-5 text-gray-400" />
            </motion.a>
          </div>
        </section>
      </div>
    </div>
  )
}
