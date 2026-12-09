import { useEffect, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { verifyEmail } from '../lib/api'

export default function VerifyEmail() {
  const [params] = useSearchParams()
  const [status, setStatus] = useState('Verifying email...')
  const [error, setError] = useState('')

  useEffect(() => {
    const token = params.get('token')
    if (!token) {
      setError('Missing verification token')
      setStatus('')
      return
    }
    verifyEmail(token)
      .then(() => setStatus('Email verified. You can now sign in.'))
      .catch((err) => {
        setError(err.response?.data?.detail || 'Verification failed')
        setStatus('')
      })
  }, [params])

  return (
    <div className="min-h-[70vh] flex items-center justify-center px-4 py-12">
      <div className="w-full max-w-md bg-white border border-gray-100 rounded-lg shadow-sm p-8 text-center">
        <h1 className="text-2xl font-bold text-gray-900 mb-3">Email verification</h1>
        {status && <p className="text-green-700 bg-green-50 rounded-lg px-4 py-3">{status}</p>}
        {error && <p className="text-red-700 bg-red-50 rounded-lg px-4 py-3">{error}</p>}
        <Link to="/login" className="btn-primary inline-block mt-6">Go to sign in</Link>
      </div>
    </div>
  )
}
