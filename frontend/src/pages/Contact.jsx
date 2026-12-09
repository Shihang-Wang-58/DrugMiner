import { Link } from 'react-router-dom'
import { motion } from 'framer-motion'
import { useTranslation } from 'react-i18next'
import { BookOpen, FlaskConical, MessageCircle, ArrowRight, Code } from 'lucide-react'

export default function Contact() {
  const { t } = useTranslation()
  const resources = [
    { icon: BookOpen, title: t('contact.guideTitle'), description: t('contact.guideDescription'), href: '/about#userguide' },
    { icon: FlaskConical, title: t('contact.toolsTitle'), description: t('contact.toolsDescription'), href: '/tools' },
    { icon: MessageCircle, title: t('contact.agentTitle'), description: t('contact.agentDescription'), href: '/chat' },
  ]
  return (
    <div className="bg-mesh min-h-screen py-16">
      <div className="max-w-5xl mx-auto px-4 sm:px-6 lg:px-8">
        <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} className="text-center mb-12">
          <h1 className="text-4xl font-heading font-bold text-gray-900 mb-4">{t('contact.title')}</h1>
          <p className="text-lg text-gray-600 max-w-2xl mx-auto">{t('contact.subtitle')}</p>
        </motion.div>
        <div className="grid md:grid-cols-3 gap-6">
          {resources.map(({ icon: Icon, title, description, href }) => (
            <Link key={href} to={href} className="card p-6 hover:shadow-lg transition-shadow group">
              <Icon className="w-8 h-8 text-primary-600 mb-4" />
              <h2 className="text-lg font-semibold text-gray-900 mb-2">{title}</h2>
              <p className="text-gray-600 text-sm mb-5">{description}</p>
              <ArrowRight className="w-5 h-5 text-primary-600 group-hover:translate-x-1 transition-transform" />
            </Link>
          ))}
        </div>
        <a href="/api/docs" target="_blank" rel="noopener noreferrer" className="card p-6 mt-8 flex items-center gap-4 hover:shadow-lg transition-shadow">
          <Code className="w-8 h-8 text-primary-600" />
          <div>
            <h2 className="font-semibold text-gray-900">{t('contact.apiTitle')}</h2>
            <p className="text-sm text-gray-600">{t('contact.apiDescription')}</p>
          </div>
        </a>
      </div>
    </div>
  )
}
