import { lazy, Suspense } from 'react'
import { Route, Routes } from 'react-router-dom'
import Layout from './components/Layout'
import ProtectedRoute from './components/ProtectedRoute'

const Home = lazy(() => import('./pages/Home'))
const Chat = lazy(() => import('./pages/Chat'))
const Tools = lazy(() => import('./pages/Tools'))
const MoleculeValidation = lazy(() => import('./pages/tools/MoleculeValidation'))
const SimilaritySearch = lazy(() => import('./pages/tools/SimilaritySearch'))
const OuroborosSimilarity = lazy(() => import('./pages/tools/OuroborosSimilarity'))
const PropertyPrediction = lazy(() => import('./pages/tools/PropertyPrediction'))
const QSARModeling = lazy(() => import('./pages/tools/QSARModeling'))
const MoleculeGeneration = lazy(() => import('./pages/tools/MoleculeGeneration'))
const VirtualScreening = lazy(() => import('./pages/tools/VirtualScreening'))
const LiteratureSearch = lazy(() => import('./pages/tools/LiteratureSearch'))
const MoleculeEditor = lazy(() => import('./pages/tools/MoleculeEditor'))
const StructureViewer = lazy(() => import('./pages/tools/StructureViewer'))
const MolecularDocking = lazy(() => import('./pages/tools/MolecularDocking'))
const About = lazy(() => import('./pages/About'))
const Contact = lazy(() => import('./pages/Contact'))
const JobStatus = lazy(() => import('./pages/JobStatus'))
const Login = lazy(() => import('./pages/Login'))
const Register = lazy(() => import('./pages/Register'))
const VerifyEmail = lazy(() => import('./pages/VerifyEmail'))
const ForgotPassword = lazy(() => import('./pages/ForgotPassword'))
const ResetPassword = lazy(() => import('./pages/ResetPassword'))
const Admin = lazy(() => import('./pages/Admin'))
const ResearchCampaigns = lazy(() => import('./pages/ResearchCampaigns'))

function RouteFallback() {
  return (
    <div className="min-h-[55vh] flex items-center justify-center" role="status" aria-label="Loading">
      <div className="w-8 h-8 rounded-full border-2 border-gray-200 border-t-primary-600 animate-spin" />
    </div>
  )
}

function PrivatePage({ children }) {
  return <ProtectedRoute>{children}</ProtectedRoute>
}

function App() {
  return (
    <Suspense fallback={<RouteFallback />}>
      <Routes>
        <Route path="/" element={<Layout />}>
          <Route index element={<Home />} />
          <Route path="chat" element={<PrivatePage><Chat /></PrivatePage>} />
          <Route path="research" element={<PrivatePage><ResearchCampaigns /></PrivatePage>} />
          <Route path="research/:campaignId" element={<PrivatePage><ResearchCampaigns /></PrivatePage>} />
          <Route path="tools" element={<PrivatePage><Tools /></PrivatePage>} />
          <Route path="tools/validation" element={<PrivatePage><MoleculeValidation /></PrivatePage>} />
          <Route path="tools/similarity" element={<PrivatePage><SimilaritySearch /></PrivatePage>} />
          <Route path="tools/ouroboros-similarity" element={<PrivatePage><OuroborosSimilarity /></PrivatePage>} />
          <Route path="tools/prediction" element={<PrivatePage><PropertyPrediction /></PrivatePage>} />
          <Route path="tools/qsar" element={<PrivatePage><QSARModeling /></PrivatePage>} />
          <Route path="tools/generation" element={<PrivatePage><MoleculeGeneration /></PrivatePage>} />
          <Route path="tools/literature" element={<PrivatePage><LiteratureSearch /></PrivatePage>} />
          <Route path="tools/draw" element={<PrivatePage><MoleculeEditor /></PrivatePage>} />
          <Route path="tools/structure-viewer" element={<PrivatePage><StructureViewer /></PrivatePage>} />
          <Route path="tools/screening" element={<PrivatePage><VirtualScreening /></PrivatePage>} />
          <Route path="tools/docking" element={<PrivatePage><MolecularDocking /></PrivatePage>} />
          <Route path="about" element={<About />} />
          <Route path="contact" element={<Contact />} />
          <Route path="login" element={<Login />} />
          <Route path="register" element={<Register />} />
          <Route path="verify-email" element={<VerifyEmail />} />
          <Route path="forgot-password" element={<ForgotPassword />} />
          <Route path="reset-password" element={<ResetPassword />} />
          <Route path="admin" element={<PrivatePage><Admin /></PrivatePage>} />
          <Route path="jobs" element={<PrivatePage><JobStatus /></PrivatePage>} />
        </Route>
      </Routes>
    </Suspense>
  )
}

export default App
