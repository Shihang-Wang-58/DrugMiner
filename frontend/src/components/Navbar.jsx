import { useState } from 'react'
import { Link, NavLink } from 'react-router-dom'
import {
  ArrowRight,
  Bot,
  ChevronDown,
  LogOut,
  Menu,
  MessageCircle,
  User,
  X,
} from 'lucide-react'
import { AnimatePresence, motion } from 'framer-motion'
import { useTranslation } from 'react-i18next'

import LanguageSwitcher from './LanguageSwitcher'
import { useAuth } from '../context/AuthContext'
import { getToolGroups } from '../lib/toolCatalog'
import { cn } from '../lib/utils'

export default function Navbar() {
  const { t, i18n } = useTranslation()
  const isZh = i18n.language?.startsWith('zh')
  const { user, isAuthenticated, logout } = useAuth()
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false)
  const [toolsDropdownOpen, setToolsDropdownOpen] = useState(false)
  const [userMenuOpen, setUserMenuOpen] = useState(false)
  const toolGroups = getToolGroups(t, isZh)

  const primaryItems = [
    { name: t('nav.home'), path: '/' },
    { name: 'Agent', path: '/chat' },
    { name: isZh ? '研究任务' : 'Research', path: '/research' },
    { name: t('nav.jobs'), path: '/jobs' },
    { name: t('nav.about'), path: '/about' },
    { name: t('nav.contact'), path: '/contact' },
  ]

  const navLinkClass = ({ isActive }) => cn(
    'rounded-md px-3 py-2 text-sm font-medium transition-colors',
    isActive
      ? 'bg-primary-50 text-primary-700'
      : 'text-gray-600 hover:bg-gray-50 hover:text-gray-900',
  )

  return (
    <nav className="sticky top-0 z-50 border-b border-gray-200/80 bg-white/95 backdrop-blur">
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
        <div className="flex h-16 items-center justify-between">
          <Link to="/" className="flex items-center gap-3" onClick={() => setMobileMenuOpen(false)}>
            <span className="flex h-10 w-10 items-center justify-center rounded-lg bg-primary-600 shadow-sm">
              <Bot className="h-6 w-6 text-white" />
            </span>
            <span className="text-xl font-bold text-gray-900">DrugMiner</span>
          </Link>

          <div className="hidden items-center gap-0.5 xl:flex">
            <NavLink to={primaryItems[0].path} className={navLinkClass}>
              {primaryItems[0].name}
            </NavLink>

            <div
              className="relative"
              onMouseEnter={() => setToolsDropdownOpen(true)}
              onMouseLeave={() => setToolsDropdownOpen(false)}
            >
              <NavLink
                to="/tools"
                onFocus={() => setToolsDropdownOpen(true)}
                onClick={() => setToolsDropdownOpen(false)}
                className={({ isActive }) => cn(
                  'flex items-center rounded-md px-3 py-2 text-sm font-medium transition-colors',
                  isActive
                    ? 'bg-primary-50 text-primary-700'
                    : 'text-gray-600 hover:bg-gray-50 hover:text-gray-900',
                )}
              >
                {t('nav.tools')}
                <ChevronDown className={cn('ml-1 h-4 w-4 transition-transform', toolsDropdownOpen && 'rotate-180')} />
              </NavLink>

              <AnimatePresence>
                {toolsDropdownOpen && (
                  <div className="fixed inset-x-4 top-16 pt-2">
                    <motion.div
                      initial={{ opacity: 0, y: 8 }}
                      animate={{ opacity: 1, y: 0 }}
                      exit={{ opacity: 0, y: 8 }}
                      transition={{ duration: 0.15 }}
                      className="mx-auto max-w-4xl rounded-lg border border-gray-200 bg-white shadow-xl"
                    >
                      <div className="flex items-center justify-between border-b border-gray-100 px-4 py-3">
                        <div>
                          <p className="text-sm font-semibold text-gray-900">{t('tools.pageTitle')}</p>
                          <p className="mt-0.5 text-xs text-gray-500">
                            {isZh ? '按药物发现工作流排列' : 'Ordered by discovery workflow'}
                          </p>
                        </div>
                        <NavLink
                          to="/tools"
                          onClick={() => setToolsDropdownOpen(false)}
                          className="flex items-center gap-1 text-sm font-medium text-primary-700 hover:text-primary-800"
                        >
                          {isZh ? '查看全部' : 'View all'}
                          <ArrowRight className="h-4 w-4" />
                        </NavLink>
                      </div>

                      <div className="grid grid-cols-3 gap-2 p-3">
                        {toolGroups.map((group) => (
                          <div key={group.id} className="min-w-0 px-1">
                            <div className="mb-2 flex items-center gap-2 px-2">
                              <span className="font-mono text-xs font-semibold text-primary-600">{group.stage}</span>
                              <p className="truncate text-xs font-semibold uppercase text-gray-500">{group.title}</p>
                            </div>
                            <div className="space-y-1">
                              {group.tools.map((tool) => {
                                const Icon = tool.icon
                                return (
                                  <NavLink
                                    key={tool.href}
                                    to={tool.href}
                                    onClick={() => setToolsDropdownOpen(false)}
                                    className={({ isActive }) => cn(
                                      'flex min-h-10 items-center gap-2 rounded-md px-2 py-2 text-sm transition-colors',
                                      isActive
                                        ? 'bg-primary-50 font-medium text-primary-700'
                                        : 'text-gray-600 hover:bg-gray-50 hover:text-gray-900',
                                    )}
                                  >
                                    <span className={cn('flex h-7 w-7 shrink-0 items-center justify-center rounded-md border', tool.iconClass)}>
                                      <Icon className="h-3.5 w-3.5" />
                                    </span>
                                    <span className="min-w-0 leading-5">{tool.title}</span>
                                  </NavLink>
                                )
                              })}
                            </div>
                          </div>
                        ))}
                      </div>
                    </motion.div>
                  </div>
                )}
              </AnimatePresence>
            </div>

            {primaryItems.slice(1).map((item) => (
              <NavLink key={item.path} to={item.path} className={navLinkClass}>
                {item.name}
              </NavLink>
            ))}

            {isAuthenticated ? (
              <>
                <Link to="/chat" className="btn-primary ml-2 flex items-center gap-2 px-4 py-2 text-sm">
                  <MessageCircle className="h-4 w-4" />
                  <span>{t('common.startChat')}</span>
                </Link>
                <div className="relative ml-1">
                  <button
                    type="button"
                    onClick={() => setUserMenuOpen((open) => !open)}
                    className="flex max-w-[170px] items-center gap-2 rounded-md px-3 py-2 text-sm text-gray-600 hover:bg-gray-50"
                    title={user?.email}
                    aria-expanded={userMenuOpen}
                  >
                    <User className="h-4 w-4 shrink-0" />
                    <span className="truncate">{user?.name || user?.email}</span>
                    <ChevronDown className="h-4 w-4 shrink-0" />
                  </button>
                  <AnimatePresence>
                    {userMenuOpen && (
                      <motion.div
                        initial={{ opacity: 0, y: 8 }}
                        animate={{ opacity: 1, y: 0 }}
                        exit={{ opacity: 0, y: 8 }}
                        transition={{ duration: 0.15 }}
                        className="absolute right-0 top-full z-50 mt-2 w-72 rounded-lg border border-gray-200 bg-white py-2 shadow-xl"
                      >
                        <div className="border-b border-gray-100 px-4 py-3">
                          <div className="truncate text-sm font-medium text-gray-900">{user?.name || 'DrugMiner user'}</div>
                          <div className="truncate text-xs text-gray-500">{user?.email}</div>
                          <div className="mt-1 text-xs text-gray-400">Role: {user?.role}</div>
                        </div>
                        {user?.role === 'admin' && (
                          <Link
                            to="/admin"
                            onClick={() => setUserMenuOpen(false)}
                            className="block px-4 py-2 text-sm text-gray-700 hover:bg-gray-50"
                          >
                            Admin Console
                          </Link>
                        )}
                        <button
                          type="button"
                          onClick={() => {
                            setUserMenuOpen(false)
                            logout()
                          }}
                          className="flex w-full items-center gap-2 px-4 py-2 text-left text-sm text-red-600 hover:bg-red-50"
                        >
                          <LogOut className="h-4 w-4" />
                          Sign out
                        </button>
                      </motion.div>
                    )}
                  </AnimatePresence>
                </div>
              </>
            ) : (
              <div className="ml-2 flex items-center gap-2">
                <Link to="/login" className="rounded-md px-3 py-2 text-sm font-medium text-gray-600 hover:bg-gray-50">
                  Sign in
                </Link>
                <Link to="/register" className="btn-primary px-4 py-2 text-sm">Register</Link>
              </div>
            )}
            <LanguageSwitcher className="ml-1" />
          </div>

          <div className="flex items-center xl:hidden">
            <button
              type="button"
              onClick={() => setMobileMenuOpen((open) => !open)}
              className="btn-icon"
              aria-label={mobileMenuOpen ? 'Close navigation' : 'Open navigation'}
              aria-expanded={mobileMenuOpen}
            >
              {mobileMenuOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
            </button>
          </div>
        </div>
      </div>

      <AnimatePresence>
        {mobileMenuOpen && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            className="border-t border-gray-100 bg-white xl:hidden"
          >
            <div className="max-h-[calc(100dvh-4rem)] space-y-2 overflow-y-auto px-4 py-4">
              <NavLink to={primaryItems[0].path} onClick={() => setMobileMenuOpen(false)} className={navLinkClass}>
                {primaryItems[0].name}
              </NavLink>

              <div className="border-y border-gray-100 py-2">
                <NavLink
                  to="/tools"
                  onClick={() => setMobileMenuOpen(false)}
                  className="flex items-center justify-between rounded-md px-3 py-2 font-medium text-gray-900 hover:bg-gray-50"
                >
                  {t('nav.tools')}
                  <ArrowRight className="h-4 w-4 text-gray-400" />
                </NavLink>
                {toolGroups.map((group) => (
                  <div key={group.id} className="mt-3">
                    <div className="mb-1 flex items-center gap-2 px-3">
                      <span className="font-mono text-xs font-semibold text-primary-600">{group.stage}</span>
                      <span className="text-xs font-semibold uppercase text-gray-500">{group.title}</span>
                    </div>
                    <div className="space-y-1">
                      {group.tools.map((tool) => {
                        const Icon = tool.icon
                        return (
                          <NavLink
                            key={tool.href}
                            to={tool.href}
                            onClick={() => setMobileMenuOpen(false)}
                            className={({ isActive }) => cn(
                              'flex items-center gap-2 rounded-md px-5 py-2 text-sm',
                              isActive
                                ? 'bg-primary-50 font-medium text-primary-700'
                                : 'text-gray-600 hover:bg-gray-50',
                            )}
                          >
                            <Icon className="h-4 w-4 shrink-0" />
                            <span>{tool.title}</span>
                          </NavLink>
                        )
                      })}
                    </div>
                  </div>
                ))}
              </div>

              {primaryItems.slice(1).map((item) => (
                <NavLink key={item.path} to={item.path} onClick={() => setMobileMenuOpen(false)} className={navLinkClass}>
                  {item.name}
                </NavLink>
              ))}

              {isAuthenticated ? (
                <>
                  <Link
                    to="/chat"
                    onClick={() => setMobileMenuOpen(false)}
                    className="btn-primary mt-4 block w-full text-center"
                  >
                    {t('common.startChat')}
                  </Link>
                  <div className="rounded-lg bg-gray-50 px-4 py-3 text-center text-sm text-gray-600">
                    <div className="truncate font-medium text-gray-900">{user?.name || user?.email}</div>
                    <div className="truncate">{user?.email}</div>
                  </div>
                  {user?.role === 'admin' && (
                    <Link
                      to="/admin"
                      onClick={() => setMobileMenuOpen(false)}
                      className="block rounded-md px-4 py-2 text-center text-gray-700 hover:bg-gray-50"
                    >
                      Admin Console
                    </Link>
                  )}
                  <button
                    type="button"
                    onClick={() => {
                      logout()
                      setMobileMenuOpen(false)
                    }}
                    className="flex w-full items-center justify-center gap-2 rounded-md px-4 py-2 text-gray-600 hover:bg-gray-50"
                  >
                    <LogOut className="h-4 w-4" />
                    Sign out
                  </button>
                </>
              ) : (
                <div className="mt-4 grid grid-cols-2 gap-2">
                  <Link to="/login" onClick={() => setMobileMenuOpen(false)} className="btn-secondary text-center">
                    Sign in
                  </Link>
                  <Link to="/register" onClick={() => setMobileMenuOpen(false)} className="btn-primary text-center">
                    Register
                  </Link>
                </div>
              )}
              <LanguageSwitcher className="flex justify-center border-t border-gray-100 pt-2" />
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </nav>
  )
}
