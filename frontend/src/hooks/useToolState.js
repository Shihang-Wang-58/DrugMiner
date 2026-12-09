/**
 * useToolState - Hook for persisting tool state across page navigation
 * 
 * Saves results and task status to localStorage so users can navigate away
 * and return to see their results.
 */

import { useState, useEffect, useCallback } from 'react'

const STORAGE_KEY_PREFIX = 'drugminer_tool_'
const EXPIRY_HOURS = 24  // Keep state for 24 hours

/**
 * Hook to persist tool state
 * @param {string} toolId - Unique identifier for the tool (e.g., 'molecule_generation')
 * @param {object} initialState - Default state values
 * @returns {object} State and handlers
 */
export function useToolState(toolId, initialState = {}) {
  const storageKey = `${STORAGE_KEY_PREFIX}${toolId}`
  
  // Initialize state from localStorage or defaults
  const [state, setState] = useState(() => {
    try {
      const saved = localStorage.getItem(storageKey)
      if (saved) {
        const parsed = JSON.parse(saved)
        // Check if expired
        if (parsed._timestamp && Date.now() - parsed._timestamp < EXPIRY_HOURS * 3600 * 1000) {
          console.log(`📦 Restored state for ${toolId}`)
          return { ...initialState, ...parsed }
        }
      }
    } catch (e) {
      console.warn('Failed to load tool state:', e)
    }
    return initialState
  })
  
  // Save state to localStorage whenever it changes
  useEffect(() => {
    try {
      const toSave = { ...state, _timestamp: Date.now() }
      localStorage.setItem(storageKey, JSON.stringify(toSave))
    } catch (e) {
      console.warn('Failed to save tool state:', e)
    }
  }, [state, storageKey])
  
  // Update specific fields
  const updateState = useCallback((updates) => {
    setState(prev => ({ ...prev, ...updates }))
  }, [])
  
  // Clear state
  const clearState = useCallback(() => {
    localStorage.removeItem(storageKey)
    setState(initialState)
  }, [storageKey, initialState])
  
  // Check if we have pending results
  const hasPendingResults = state.results !== null && state.results !== undefined
  
  return {
    ...state,
    setState,
    updateState,
    clearState,
    hasPendingResults
  }
}

/**
 * Hook specifically for tracking running tasks
 * Polls for task completion and restores results
 */
export function useTaskRecovery(toolId, taskId, onComplete) {
  const [isRecovering, setIsRecovering] = useState(false)
  
  useEffect(() => {
    if (!taskId) return
    
    const checkTask = async () => {
      try {
        const response = await fetch(`/api/jobs/${taskId}`)
        if (response.ok) {
          const job = await response.json()
          if (job.status === 'completed' && job.result) {
            onComplete(job.result)
          } else if (job.status === 'failed') {
            onComplete(null, job.error)
          }
        }
      } catch (e) {
        console.warn('Failed to check task:', e)
      } finally {
        setIsRecovering(false)
      }
    }
    
    setIsRecovering(true)
    checkTask()
  }, [taskId, onComplete])
  
  return isRecovering
}

export default useToolState
