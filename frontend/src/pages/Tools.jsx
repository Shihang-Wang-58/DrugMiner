import { Link } from 'react-router-dom'
import { motion } from 'framer-motion'
import { ArrowRight } from 'lucide-react'
import { useTranslation } from 'react-i18next'

import { cn } from '../lib/utils'
import { getToolGroups } from '../lib/toolCatalog'

export default function Tools() {
  const { t, i18n } = useTranslation()
  const isZh = i18n.language?.startsWith('zh')
  const toolGroups = getToolGroups(t, isZh)
  const toolCount = toolGroups.reduce((total, group) => total + group.tools.length, 0)

  return (
    <div className="min-h-screen bg-gray-50">
      <header className="border-b border-gray-200 bg-white">
        <div className="mx-auto max-w-7xl px-4 py-10 sm:px-6 lg:px-8">
          <div className="flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
            <div>
              <p className="mb-2 text-sm font-semibold text-primary-600">
                {isZh ? 'DrugMiner 工作台' : 'DrugMiner Workspace'}
              </p>
              <h1 className="text-3xl font-bold text-gray-900">{t('tools.pageTitle')}</h1>
              <p className="mt-3 max-w-3xl text-base leading-7 text-gray-600">
                {t('tools.pageDescription')}
              </p>
            </div>
            <div className="shrink-0 text-sm text-gray-500">
              {isZh ? toolGroups.length + ' 个阶段 · ' + toolCount + ' 个工具' : toolGroups.length + ' stages · ' + toolCount + ' tools'}
            </div>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl space-y-12 px-4 py-10 sm:px-6 lg:px-8">
        {toolGroups.map((group, groupIndex) => (
          <section key={group.id} aria-labelledby={'tool-group-' + group.id}>
            <div className="mb-5 flex flex-col gap-3 border-b border-gray-200 pb-4 sm:flex-row sm:items-end sm:justify-between">
              <div className="flex items-start gap-4">
                <span className="mt-0.5 font-mono text-sm font-semibold text-primary-600">{group.stage}</span>
                <div>
                  <h2 id={'tool-group-' + group.id} className="text-xl font-semibold text-gray-900">
                    {group.title}
                  </h2>
                  <p className="mt-1 text-sm text-gray-500">{group.summary}</p>
                </div>
              </div>
              <span className="pl-9 text-xs font-medium uppercase text-gray-400 sm:pl-0">
                {isZh ? group.tools.length + ' 个工具' : group.tools.length + ' tools'}
              </span>
            </div>

            <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
              {group.tools.map((tool, toolIndex) => {
                const Icon = tool.icon
                return (
                  <motion.article
                    key={tool.href}
                    initial={{ opacity: 0, y: 12 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ duration: 0.28, delay: groupIndex * 0.04 + toolIndex * 0.03 }}
                  >
                    <Link
                      to={tool.href}
                      className="group flex min-h-[218px] flex-col rounded-lg border border-gray-200 bg-white p-5 transition-colors hover:border-primary-300 hover:bg-primary-50/20 focus:outline-none focus:ring-2 focus:ring-primary-500 focus:ring-offset-2"
                    >
                      <div className="flex items-start justify-between gap-4">
                        <div className="flex min-w-0 items-center gap-3">
                          <span className={cn('flex h-11 w-11 shrink-0 items-center justify-center rounded-md border', tool.iconClass)}>
                            <Icon className="h-5 w-5" />
                          </span>
                          <h3 className="text-lg font-semibold text-gray-900 transition-colors group-hover:text-primary-700">
                            {tool.title}
                          </h3>
                        </div>
                        <ArrowRight className="mt-2 h-5 w-5 shrink-0 text-gray-400 transition-transform group-hover:translate-x-1 group-hover:text-primary-600" />
                      </div>

                      <p className="mt-4 line-clamp-3 text-sm leading-6 text-gray-600">{tool.description}</p>

                      <ul className="mt-auto grid grid-cols-1 gap-x-4 gap-y-1.5 border-t border-gray-100 pt-4 text-xs text-gray-500 sm:grid-cols-3">
                        {tool.features.map((feature) => (
                          <li key={feature} className="flex min-w-0 items-start gap-2">
                            <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-primary-400" />
                            <span>{feature}</span>
                          </li>
                        ))}
                      </ul>
                    </Link>
                  </motion.article>
                )
              })}
            </div>
          </section>
        ))}
      </main>
    </div>
  )
}
