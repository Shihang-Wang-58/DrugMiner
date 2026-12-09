import { createContext, useContext, useEffect, useMemo, useState } from 'react'
import { getCurrentUser, login as loginRequest, register as registerRequest, setAuthToken } from '../lib/api'

const AuthContext = createContext(null)
const TOKEN_KEY = 'drugminer_access_token'

export function AuthProvider({ children }) {
  const [token, setToken] = useState(() => localStorage.getItem(TOKEN_KEY))
  const [user, setUser] = useState(null)
  const [loading, setLoading] = useState(Boolean(token))

  useEffect(() => {
    setAuthToken(token)
    if (!token) {
      setUser(null)
      setLoading(false)
      return
    }
    let cancelled = false
    setLoading(true)
    getCurrentUser()
      .then((res) => {
        if (!cancelled) setUser(res.data)
      })
      .catch(() => {
        localStorage.removeItem(TOKEN_KEY)
        setAuthToken(null)
        if (!cancelled) {
          setToken(null)
          setUser(null)
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false)
      })
    return () => { cancelled = true }
  }, [token])

  const login = async (email, password) => {
    const res = await loginRequest(email, password)
    const nextToken = res.data.access_token
    localStorage.setItem(TOKEN_KEY, nextToken)
    setAuthToken(nextToken)
    setToken(nextToken)
    setUser(res.data.user)
    return res.data.user
  }

  const register = async (payload) => registerRequest(payload)

  const logout = () => {
    localStorage.removeItem(TOKEN_KEY)
    setAuthToken(null)
    setToken(null)
    setUser(null)
  }

  const value = useMemo(() => ({
    token,
    user,
    loading,
    isAuthenticated: Boolean(token && user),
    login,
    register,
    logout,
  }), [token, user, loading])

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>
}

export function useAuth() {
  const ctx = useContext(AuthContext)
  if (!ctx) throw new Error('useAuth must be used inside AuthProvider')
  return ctx
}
