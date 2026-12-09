import { Link } from 'react-router-dom'
import { ExternalLink, Bot } from 'lucide-react'

const footerLinks = {
  Tools: [
    { name: 'Literature Search', href: '/tools/literature' },
    { name: 'Molecule Editor', href: '/tools/draw' },
    { name: 'Property Prediction', href: '/tools/prediction' },
    { name: 'Molecular Docking', href: '/tools/docking' },
    { name: 'Virtual Screening', href: '/tools/screening' },
    { name: 'View All Tools', href: '/tools' },
  ],
  Resources: [
    { name: 'Documentation', href: '/about' },
    { name: 'API Reference', href: '/about#api' },
    { name: 'Help & Resources', href: '/contact' },
  ],
  About: [
    { name: 'About DrugMiner', href: '/about' },
    { name: 'Agent', href: '/chat' },
  ],
}

export default function Footer() {
  return (
    <footer className="bg-gray-900 text-gray-300">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-12">
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-8">
          {/* Brand */}
          <div className="lg:col-span-1">
            <Link to="/" className="flex items-center space-x-3">
              <div className="w-10 h-10 bg-gradient-to-br from-primary-500 via-purple-500 to-pink-500 rounded-xl flex items-center justify-center">
                <Bot className="w-6 h-6 text-white" />
              </div>
              <span className="text-xl font-heading font-bold text-white">DrugMiner</span>
            </Link>
            <p className="mt-4 text-sm text-gray-400 leading-relaxed">
              AI-powered drug discovery assistant with advanced molecular generation, 
              property prediction, and virtual screening capabilities.
            </p>
          </div>

          {/* Links */}
          {Object.entries(footerLinks).map(([title, links]) => (
            <div key={title}>
              <h3 className="text-sm font-semibold text-white uppercase tracking-wider mb-4">
                {title}
              </h3>
              <ul className="space-y-3">
                {links.map((link) => (
                  <li key={link.name}>
                    {link.external ? (
                      <a
                        href={link.href}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="text-sm text-gray-400 hover:text-white transition-colors flex items-center"
                      >
                        {link.name}
                        <ExternalLink className="w-3 h-3 ml-1" />
                      </a>
                    ) : (
                      <Link
                        to={link.href}
                        className="text-sm text-gray-400 hover:text-white transition-colors"
                      >
                        {link.name}
                      </Link>
                    )}
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </div>

        <div className="mt-12 pt-8 border-t border-gray-800">
          <div className="flex flex-col lg:flex-row justify-between items-center gap-4">
            <p className="text-sm text-gray-400 text-center lg:text-left">
              DrugMiner · Tools for exploring molecules and scientific evidence.
            </p>
            <div className="flex items-center space-x-2 text-sm text-gray-400 whitespace-nowrap">
              <span>Powered by</span>
              <a href="https://github.com/Wang-Lin-boop/Ouroboros" target="_blank" rel="noopener noreferrer" className="text-primary-400 font-medium hover:text-primary-300 transition-colors">Ouroboros</a>
              <span>&</span>
              <a href="https://fastapi.tiangolo.com/" target="_blank" rel="noopener noreferrer" className="text-accent-400 font-medium hover:text-accent-300 transition-colors">FastAPI</a>
            </div>
          </div>
        </div>
      </div>
    </footer>
  )
}
