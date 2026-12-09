import { Link } from 'react-router-dom'
import { motion } from 'framer-motion'
import { useTranslation } from 'react-i18next'
import { 
  Bot, 
  MessageCircle, 
  FlaskConical, 
  Search, 
  Activity, 
  Atom, 
  Filter,
  ArrowRight,
  Zap,
  Brain,
  Shield,
  Rocket
} from 'lucide-react'

export default function Home() {
  const { t } = useTranslation()

  const features = [
    {
      icon: FlaskConical,
      title: t('home.features.moleculeAnalysis.title'),
      description: t('home.features.moleculeAnalysis.description'),
      href: '/tools/validation',
      color: 'from-blue-500 to-cyan-500',
    },
    {
      icon: Search,
      title: t('home.features.similaritySearch.title'),
      description: t('home.features.similaritySearch.description'),
      href: '/tools/similarity',
      color: 'from-purple-500 to-pink-500',
    },
    {
      icon: Activity,
      title: t('home.features.propertyPrediction.title'),
      description: t('home.features.propertyPrediction.description'),
      href: '/tools/prediction',
      color: 'from-orange-500 to-red-500',
    },
    {
      icon: Atom,
      title: t('home.features.moleculeGeneration.title'),
      description: t('home.features.moleculeGeneration.description'),
      href: '/tools/generation',
      color: 'from-green-500 to-emerald-500',
    },
    {
      icon: Filter,
      title: t('home.features.virtualScreening.title'),
      description: t('home.features.virtualScreening.description'),
      href: '/tools/screening',
      color: 'from-indigo-500 to-purple-500',
    },
    {
      icon: MessageCircle,
      title: t('home.features.aiChat.title'),
      description: t('home.features.aiChat.description'),
      href: '/chat',
      color: 'from-primary-500 to-violet-500',
    },
  ]

  const highlights = [
    {
      icon: Brain,
      title: t('home.highlights.ouroborosModel.title'),
      description: t('home.highlights.ouroborosModel.description'),
    },
    {
      icon: Zap,
      title: t('home.highlights.fastPredictions.title'),
      description: t('home.highlights.fastPredictions.description'),
    },
    {
      icon: Shield,
      title: t('home.highlights.validatedModels.title'),
      description: t('home.highlights.validatedModels.description'),
    },
    {
      icon: Rocket,
      title: t('home.highlights.restfulApi.title'),
      description: t('home.highlights.restfulApi.description'),
    },
  ]
  
  return (
    <div className="bg-mesh">
      {/* Hero Section */}
      <section className="relative overflow-hidden">
        <div className="absolute inset-0 bg-gradient-to-b from-primary-50/50 to-transparent" />
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 pt-20 pb-24">
          <div className="text-center relative z-10">
            <motion.div
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.5 }}
              className="inline-flex items-center space-x-2 bg-white/80 backdrop-blur-sm rounded-full px-4 py-2 shadow-sm border border-gray-100 mb-8"
            >
              <Bot className="w-4 h-4 text-primary-500" />
              <span className="text-sm font-medium text-gray-600">{t('home.title')}</span>
            </motion.div>
            
            <motion.h1
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.5, delay: 0.1 }}
              className="text-5xl md:text-6xl lg:text-7xl font-heading font-bold tracking-tight text-gray-900 mb-6"
            >
              {t('home.heroTitle1')}
              <br />
              <span className="gradient-text">{t('home.heroTitle2')}</span>
            </motion.h1>
            
            <motion.p
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.5, delay: 0.2 }}
              className="text-xl text-gray-600 max-w-3xl mx-auto mb-10 leading-relaxed"
            >
              {t('home.subtitle')}
            </motion.p>
            
            <motion.div
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.5, delay: 0.3 }}
              className="flex flex-col sm:flex-row justify-center items-center space-y-4 sm:space-y-0 sm:space-x-4"
            >
              <Link to="/chat" className="btn-primary flex items-center space-x-2 text-lg px-8 py-4">
                <MessageCircle className="w-5 h-5" />
                <span>{t('home.getStarted')}</span>
              </Link>
              <Link to="/tools" className="btn-secondary flex items-center space-x-2 text-lg px-8 py-4">
                <span>{t('home.exploreTools')}</span>
                <ArrowRight className="w-5 h-5" />
              </Link>
            </motion.div>
            
            {/* Hero Image */}
            <motion.div
              initial={{ opacity: 0, scale: 0.95 }}
              animate={{ opacity: 1, scale: 1 }}
              transition={{ duration: 0.7, delay: 0.4 }}
              className="mt-12 flex justify-center"
            >
              <div className="relative">
                <img 
                  src="/images/ouroboros.jpg" 
                  alt="Ouroboros Drug Discovery Platform"
                  className="max-w-2xl w-full rounded-2xl shadow-2xl border border-gray-100"
                />
                {/* Decorative gradient overlay */}
                <div className="absolute inset-0 rounded-2xl bg-gradient-to-t from-white/20 to-transparent pointer-events-none" />
              </div>
            </motion.div>
            
            {/* Video Placeholder - Uncomment when video is ready */}
            {/* 
            <motion.div
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.5, delay: 0.5 }}
              className="mt-12 flex justify-center"
            >
              <div className="relative max-w-4xl w-full aspect-video bg-gray-900 rounded-2xl overflow-hidden shadow-2xl">
                <video 
                  src="/videos/demo.mp4" 
                  controls
                  poster="/images/video-poster.jpg"
                  className="w-full h-full object-cover"
                >
                  Your browser does not support the video tag.
                </video>
              </div>
            </motion.div>
            */}
          </div>

          {/* Floating decorative elements */}
          <div className="absolute top-1/4 left-10 w-72 h-72 bg-primary-200/30 rounded-full blur-3xl animate-float" />
          <div className="absolute bottom-1/4 right-10 w-96 h-96 bg-purple-200/30 rounded-full blur-3xl animate-float" style={{ animationDelay: '2s' }} />
        </div>
      </section>

      {/* Features Section */}
      <section className="py-20 relative">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="text-center mb-16">
            <h2 className="text-3xl md:text-4xl font-heading font-bold text-gray-900 mb-4">
              {t('home.powerfulTools')}
            </h2>
            <p className="text-lg text-gray-600 max-w-2xl mx-auto">
              {t('home.powerfulToolsDesc')}
            </p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-8">
            {features.map((feature, index) => (
              <motion.div
                key={feature.title}
                initial={{ opacity: 0, y: 20 }}
                whileInView={{ opacity: 1, y: 0 }}
                viewport={{ once: true }}
                transition={{ duration: 0.5, delay: index * 0.1 }}
              >
                <Link to={feature.href} className="card card-hover block p-6 h-full group">
                  <div className={`w-14 h-14 rounded-xl bg-gradient-to-br ${feature.color} flex items-center justify-center mb-5 shadow-lg group-hover:scale-110 transition-transform duration-300`}>
                    <feature.icon className="w-7 h-7 text-white" />
                  </div>
                  <h3 className="text-xl font-semibold text-gray-900 mb-3 group-hover:text-primary-600 transition-colors">
                    {feature.title}
                  </h3>
                  <p className="text-gray-600 leading-relaxed">
                    {feature.description}
                  </p>
                  <div className="mt-4 flex items-center text-primary-600 font-medium opacity-0 group-hover:opacity-100 transition-opacity">
                    <span>{t('home.getStarted')}</span>
                    <ArrowRight className="w-4 h-4 ml-1" />
                  </div>
                </Link>
              </motion.div>
            ))}
          </div>
        </div>
      </section>

      {/* Highlights Section */}
      <section className="py-20 bg-gray-900 text-white relative overflow-hidden">
        <div className="absolute inset-0 bg-[url('data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iNjAiIGhlaWdodD0iNjAiIHZpZXdCb3g9IjAgMCA2MCA2MCIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIj48ZyBmaWxsPSJub25lIiBmaWxsLXJ1bGU9ImV2ZW5vZGQiPjxnIGZpbGw9IiNmZmYiIGZpbGwtb3BhY2l0eT0iMC4wNSI+PGNpcmNsZSBjeD0iMzAiIGN5PSIzMCIgcj0iMiIvPjwvZz48L2c+PC9zdmc+')] opacity-50" />
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 relative z-10">
          <div className="text-center mb-16">
            <h2 className="text-3xl md:text-4xl font-heading font-bold mb-4">
              {t('home.whyChoose')}
            </h2>
            <p className="text-lg text-gray-400 max-w-2xl mx-auto">
              {t('home.whyChooseDesc')}
            </p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-8">
            {highlights.map((item, index) => (
              <motion.div
                key={item.title}
                initial={{ opacity: 0, y: 20 }}
                whileInView={{ opacity: 1, y: 0 }}
                viewport={{ once: true }}
                transition={{ duration: 0.5, delay: index * 0.1 }}
                className="text-center"
              >
                <div className="w-16 h-16 rounded-2xl bg-gradient-to-br from-primary-500 to-purple-600 flex items-center justify-center mx-auto mb-5">
                  <item.icon className="w-8 h-8 text-white" />
                </div>
                <h3 className="text-lg font-semibold mb-2">{item.title}</h3>
                <p className="text-gray-400">{item.description}</p>
              </motion.div>
            ))}
          </div>
        </div>
      </section>

      {/* CTA Section */}
      <section className="py-20">
        <div className="max-w-4xl mx-auto px-4 sm:px-6 lg:px-8 text-center">
          <motion.div
            initial={{ opacity: 0, scale: 0.95 }}
            whileInView={{ opacity: 1, scale: 1 }}
            viewport={{ once: true }}
            className="bg-gradient-to-r from-primary-600 via-purple-600 to-pink-600 rounded-3xl p-12 shadow-2xl"
          >
            <h2 className="text-3xl md:text-4xl font-heading font-bold text-white mb-4">
              {t('home.readyToStart')}
            </h2>
            <p className="text-lg text-white/80 mb-8 max-w-2xl mx-auto">
              {t('home.readyToStartDesc')}
            </p>
            <Link to="/chat" className="inline-flex items-center space-x-2 bg-white text-primary-600 px-8 py-4 rounded-lg font-semibold hover:bg-gray-100 transition-colors shadow-lg">
              <MessageCircle className="w-5 h-5" />
              <span>{t('common.startChat')}</span>
            </Link>
          </motion.div>
        </div>
      </section>
    </div>
  )
}
