import React, { useState, useEffect, useRef } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { Loader2, CheckCircle, XCircle, Clock, Zap, Settings, Beaker, Package } from 'lucide-react';
import { useTranslation } from 'react-i18next';

/**
 * Progress indicator component for long-running tasks
 * Uses SSE (Server-Sent Events) to receive real-time progress updates
 */
export default function ProgressIndicator({ 
  taskId, 
  onComplete, 
  onError,
  showDetails = true,
  autoClose = false,
  autoCloseDelay = 3000
}) {
  const { t } = useTranslation();
  const [progress, setProgress] = useState(null);
  const [isConnected, setIsConnected] = useState(false);
  const eventSourceRef = useRef(null);
  const autoCloseTimerRef = useRef(null);

  // Stage icons mapping
  const stageIcons = {
    pending: Clock,
    loading_model: Settings,
    preprocessing: Package,
    generating: Beaker,
    post_processing: Zap,
    completed: CheckCircle,
    failed: XCircle
  };

  // Stage colors mapping
  const stageColors = {
    pending: 'text-gray-400',
    loading_model: 'text-blue-500',
    preprocessing: 'text-purple-500',
    generating: 'text-amber-500',
    post_processing: 'text-cyan-500',
    completed: 'text-green-500',
    failed: 'text-red-500'
  };

  useEffect(() => {
    if (!taskId) return;

    const apiBase = import.meta.env.VITE_API_URL || 'http://localhost:8000';
    const eventSource = new EventSource(`${apiBase}/progress/stream/${taskId}`);
    eventSourceRef.current = eventSource;

    eventSource.onopen = () => {
      setIsConnected(true);
    };

    eventSource.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        setProgress(data);

        // Handle completion
        if (data.stage === 'completed') {
          eventSource.close();
          setIsConnected(false);
          if (onComplete) onComplete(data);
          
          // Auto close if enabled
          if (autoClose) {
            autoCloseTimerRef.current = setTimeout(() => {
              // Trigger close animation or callback
            }, autoCloseDelay);
          }
        }

        // Handle failure
        if (data.stage === 'failed') {
          eventSource.close();
          setIsConnected(false);
          if (onError) onError(data.error || 'Task failed');
        }
      } catch (e) {
        console.error('Error parsing SSE data:', e);
      }
    };

    eventSource.onerror = (error) => {
      console.error('SSE connection error:', error);
      setIsConnected(false);
      eventSource.close();
    };

    return () => {
      if (eventSourceRef.current) {
        eventSourceRef.current.close();
      }
      if (autoCloseTimerRef.current) {
        clearTimeout(autoCloseTimerRef.current);
      }
    };
  }, [taskId, onComplete, onError, autoClose, autoCloseDelay]);

  if (!taskId || !progress) {
    return null;
  }

  const StageIcon = stageIcons[progress.stage] || Clock;
  const stageColor = stageColors[progress.stage] || 'text-gray-400';
  const progressPercent = progress.total_steps > 0 
    ? Math.round((progress.current_step / progress.total_steps) * 100) 
    : 0;

  return (
    <AnimatePresence>
      <motion.div
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        exit={{ opacity: 0, y: -20 }}
        className="bg-white dark:bg-gray-800 rounded-lg shadow-lg border border-gray-200 dark:border-gray-700 p-4"
      >
        {/* Header */}
        <div className="flex items-center gap-3 mb-3">
          <motion.div
            animate={progress.stage !== 'completed' && progress.stage !== 'failed' ? { rotate: 360 } : {}}
            transition={{ duration: 2, repeat: Infinity, ease: 'linear' }}
            className={stageColor}
          >
            {progress.stage !== 'completed' && progress.stage !== 'failed' ? (
              <Loader2 className="w-5 h-5" />
            ) : (
              <StageIcon className="w-5 h-5" />
            )}
          </motion.div>
          <div className="flex-1">
            <h4 className="font-medium text-gray-900 dark:text-white text-sm">
              {progress.description || t('progress.running')}
            </h4>
            {showDetails && (
              <p className="text-xs text-gray-500 dark:text-gray-400">
                {progress.message || t(`progress.stage.${progress.stage}`)}
              </p>
            )}
          </div>
          {progress.stage === 'completed' && (
            <CheckCircle className="w-5 h-5 text-green-500" />
          )}
          {progress.stage === 'failed' && (
            <XCircle className="w-5 h-5 text-red-500" />
          )}
        </div>

        {/* Progress bar */}
        <div className="mb-2">
          <div className="h-2 bg-gray-200 dark:bg-gray-700 rounded-full overflow-hidden">
            <motion.div
              className={`h-full ${
                progress.stage === 'completed' 
                  ? 'bg-green-500' 
                  : progress.stage === 'failed'
                  ? 'bg-red-500'
                  : 'bg-blue-500'
              }`}
              initial={{ width: 0 }}
              animate={{ width: `${progressPercent}%` }}
              transition={{ duration: 0.3, ease: 'easeOut' }}
            />
          </div>
        </div>

        {/* Footer */}
        <div className="flex justify-between text-xs text-gray-500 dark:text-gray-400">
          <span>
            {progress.current_step} / {progress.total_steps} {t('progress.steps')}
          </span>
          <span>{progressPercent}%</span>
        </div>

        {/* Stage indicators */}
        {showDetails && (
          <div className="mt-3 flex items-center justify-between gap-1">
            {['loading_model', 'preprocessing', 'generating', 'post_processing', 'completed'].map((stage, index) => {
              const isActive = progress.stage === stage;
              const isPast = ['loading_model', 'preprocessing', 'generating', 'post_processing', 'completed'].indexOf(progress.stage) > index;
              
              return (
                <React.Fragment key={stage}>
                  <div className="flex flex-col items-center">
                    <div
                      className={`w-2 h-2 rounded-full ${
                        isActive 
                          ? 'bg-blue-500 ring-2 ring-blue-200' 
                          : isPast 
                          ? 'bg-green-500' 
                          : 'bg-gray-300 dark:bg-gray-600'
                      }`}
                    />
                    <span className={`text-[10px] mt-1 ${
                      isActive ? 'text-blue-500 font-medium' : 'text-gray-400'
                    }`}>
                      {t(`progress.stage.${stage}`, stage)}
                    </span>
                  </div>
                  {index < 4 && (
                    <div className={`flex-1 h-px ${
                      isPast ? 'bg-green-500' : 'bg-gray-300 dark:bg-gray-600'
                    }`} />
                  )}
                </React.Fragment>
              );
            })}
          </div>
        )}

        {/* Error message */}
        {progress.error && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            className="mt-3 p-2 bg-red-50 dark:bg-red-900/20 rounded text-xs text-red-600 dark:text-red-400"
          >
            {progress.error}
          </motion.div>
        )}
      </motion.div>
    </AnimatePresence>
  );
}

/**
 * Inline progress indicator for embedding in other components
 */
export function InlineProgress({ taskId, className = '' }) {
  const { t } = useTranslation();
  const [progress, setProgress] = useState(null);

  useEffect(() => {
    if (!taskId) return;

    const apiBase = import.meta.env.VITE_API_URL || 'http://localhost:8000';
    const eventSource = new EventSource(`${apiBase}/progress/stream/${taskId}`);

    eventSource.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        setProgress(data);

        if (data.stage === 'completed' || data.stage === 'failed') {
          eventSource.close();
        }
      } catch (e) {
        console.error('Error parsing SSE data:', e);
      }
    };

    eventSource.onerror = () => {
      eventSource.close();
    };

    return () => eventSource.close();
  }, [taskId]);

  if (!progress) {
    return (
      <div className={`flex items-center gap-2 ${className}`}>
        <Loader2 className="w-4 h-4 animate-spin text-gray-400" />
        <span className="text-sm text-gray-500">{t('progress.initializing')}</span>
      </div>
    );
  }

  const progressPercent = progress.total_steps > 0 
    ? Math.round((progress.current_step / progress.total_steps) * 100) 
    : 0;

  return (
    <div className={`flex items-center gap-2 ${className}`}>
      {progress.stage !== 'completed' && progress.stage !== 'failed' && (
        <Loader2 className="w-4 h-4 animate-spin text-blue-500" />
      )}
      {progress.stage === 'completed' && (
        <CheckCircle className="w-4 h-4 text-green-500" />
      )}
      {progress.stage === 'failed' && (
        <XCircle className="w-4 h-4 text-red-500" />
      )}
      <div className="flex-1 min-w-[100px]">
        <div className="h-1.5 bg-gray-200 dark:bg-gray-700 rounded-full overflow-hidden">
          <motion.div
            className={`h-full ${
              progress.stage === 'completed' 
                ? 'bg-green-500' 
                : progress.stage === 'failed'
                ? 'bg-red-500'
                : 'bg-blue-500'
            }`}
            animate={{ width: `${progressPercent}%` }}
            transition={{ duration: 0.3 }}
          />
        </div>
      </div>
      <span className="text-xs text-gray-500 min-w-[40px] text-right">
        {progressPercent}%
      </span>
    </div>
  );
}

/**
 * Hook for managing task progress
 */
export function useTaskProgress(taskId) {
  const [progress, setProgress] = useState(null);
  const [isComplete, setIsComplete] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    if (!taskId) return;

    const apiBase = import.meta.env.VITE_API_URL || 'http://localhost:8000';
    const eventSource = new EventSource(`${apiBase}/progress/stream/${taskId}`);

    eventSource.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        setProgress(data);

        if (data.stage === 'completed') {
          setIsComplete(true);
          eventSource.close();
        }

        if (data.stage === 'failed') {
          setError(data.error || 'Task failed');
          eventSource.close();
        }
      } catch (e) {
        console.error('Error parsing SSE data:', e);
      }
    };

    eventSource.onerror = () => {
      eventSource.close();
    };

    return () => eventSource.close();
  }, [taskId]);

  return { progress, isComplete, error };
}
