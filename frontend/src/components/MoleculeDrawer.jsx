import {
  forwardRef,
  useCallback,
  useEffect,
  useImperativeHandle,
  useMemo,
  useRef,
  useState,
} from 'react'
import {
  Check,
  Clipboard,
  Copy,
  Eraser,
  Expand,
  Loader2,
  Minimize2,
  Pencil,
  RefreshCw,
  X,
} from 'lucide-react'

import { validateSmiles } from '../lib/api'
import { cn } from '../lib/utils'

let ketcherModulePromise = null

const loadKetcherModules = () => {
  if (!ketcherModulePromise) {
    ketcherModulePromise = Promise.all([
      import('ketcher-react'),
      import('ketcher-standalone/dist/binaryWasm'),
      import('ketcher-react/dist/index.css'),
    ]).then(([reactModule, standaloneModule]) => ({
      Editor: reactModule.Editor,
      StandaloneStructServiceProvider: standaloneModule.StandaloneStructServiceProvider,
    }))
  }
  return ketcherModulePromise
}

const MoleculeDrawer = forwardRef(({
  initialSmiles = '',
  onSmilesChange,
  onClose,
  showModal = false,
  className,
  height = 680,
  title = 'Molecule Editor',
}, ref) => {
  const [ketcherModules, setKetcherModules] = useState(null)
  const provider = useMemo(
    () => ketcherModules ? new ketcherModules.StandaloneStructServiceProvider() : null,
    [ketcherModules],
  )
  const EditorComponent = ketcherModules?.Editor
  const ketcherRef = useRef(null)
  const subscriptionRef = useRef(null)
  const updateTimerRef = useRef(null)
  const [currentSmiles, setCurrentSmiles] = useState(initialSmiles)
  const [draftSmiles, setDraftSmiles] = useState(initialSmiles)
  const [loading, setLoading] = useState(true)
  const [validating, setValidating] = useState(false)
  const [error, setError] = useState('')
  const [copied, setCopied] = useState(false)
  const [isFullscreen, setIsFullscreen] = useState(false)
  useEffect(() => {
    let active = true
    loadKetcherModules()
      .then((modules) => {
        if (active) setKetcherModules(modules)
      })
      .catch((moduleError) => {
        if (active) setError(moduleError?.message || 'Ketcher could not be loaded')
        if (active) setLoading(false)
      })
    return () => { active = false }
  }, [])

  const readSmiles = useCallback(async () => {
    if (!ketcherRef.current) return currentSmiles
    try {
      const smiles = await ketcherRef.current.getSmiles()
      setCurrentSmiles(smiles)
      setDraftSmiles(smiles)
      setError('')
      return smiles
    } catch (err) {
      setError(err?.message || 'Unable to export the current structure')
      return ''
    }
  }, [currentSmiles])

  const loadStructure = useCallback(async (value) => {
    if (!ketcherRef.current) return
    try {
      setError('')
      await ketcherRef.current.setMolecule(value || '')
      const smiles = value ? await ketcherRef.current.getSmiles() : ''
      setCurrentSmiles(smiles)
      setDraftSmiles(smiles)
    } catch (err) {
      setError(err?.message || 'Unable to load this structure')
    }
  }, [])

  const clearStructure = useCallback(async () => {
    await loadStructure('')
  }, [loadStructure])

  useImperativeHandle(ref, () => ({
    getSmiles: readSmiles,
    setSmiles: loadStructure,
    clear: clearStructure,
  }), [clearStructure, loadStructure, readSmiles])

  useEffect(() => {
    if (ketcherRef.current) {
      loadStructure(initialSmiles)
    } else {
      setCurrentSmiles(initialSmiles)
      setDraftSmiles(initialSmiles)
    }
  }, [initialSmiles, showModal, loadStructure])

  useEffect(() => () => {
    if (updateTimerRef.current) clearTimeout(updateTimerRef.current)
    if (subscriptionRef.current && ketcherRef.current?.editor?.unsubscribe) {
      try {
        ketcherRef.current.editor.unsubscribe('change', subscriptionRef.current)
      } catch {
        // Ketcher may already be disposed while the modal is closing.
      }
    }
  }, [])

  const handleInit = useCallback(async (ketcher) => {
    ketcherRef.current = ketcher
    setLoading(false)
    if (initialSmiles) await loadStructure(initialSmiles)
    if (ketcher.editor?.subscribe) {
      subscriptionRef.current = ketcher.editor.subscribe('change', () => {
        if (updateTimerRef.current) clearTimeout(updateTimerRef.current)
        updateTimerRef.current = setTimeout(() => {
          readSmiles()
        }, 250)
      })
    }
  }, [initialSmiles, loadStructure, readSmiles])

  const handleApplyText = useCallback(async () => {
    await loadStructure(draftSmiles.trim())
  }, [draftSmiles, loadStructure])

  const handleCopy = useCallback(async () => {
    const smiles = await readSmiles()
    if (!smiles) return
    await navigator.clipboard.writeText(smiles)
    setCopied(true)
    setTimeout(() => setCopied(false), 1500)
  }, [readSmiles])

  const handleConfirm = useCallback(async () => {
    const exported = await readSmiles()
    if (!exported) {
      setError('Draw or enter a molecule before applying it')
      return
    }
    setValidating(true)
    try {
      const response = await validateSmiles(exported)
      if (!response.data?.valid) {
        throw new Error(response.data?.error || 'RDKit rejected this structure')
      }
      const smiles = response.data.canonical_smiles || exported
      setCurrentSmiles(smiles)
      setDraftSmiles(smiles)
      onSmilesChange?.(smiles)
      onClose?.(smiles)
    } catch (err) {
      setError(err.response?.data?.detail || err.message || 'Structure validation failed')
    } finally {
      setValidating(false)
    }
  }, [onClose, onSmilesChange, readSmiles])

  const editor = (
    <div
      className={cn(
        'flex min-h-0 flex-col overflow-hidden bg-white',
        showModal && 'border border-gray-200 shadow-xl',
        isFullscreen && 'fixed inset-0 z-[80]',
        !isFullscreen && showModal && 'w-[min(1200px,94vw)]',
        className,
      )}
      style={{ height: isFullscreen ? '100dvh' : 'min(' + height + 'px, 86dvh)' }}
      role={showModal ? 'dialog' : undefined}
      aria-modal={showModal || undefined}
      aria-label={title}
    >
      <div className="flex h-12 shrink-0 items-center justify-between border-b border-gray-200 bg-white px-3">
        <div className="flex min-w-0 items-center gap-2">
          <Pencil className="h-4 w-4 shrink-0 text-primary-600" />
          <h2 className="truncate text-sm font-semibold text-gray-900">{title}</h2>
        </div>
        <div className="flex items-center gap-1">
          <button type="button" className="btn-icon" onClick={clearStructure} title="Clear structure">
            <Eraser className="h-4 w-4" />
          </button>
          <button type="button" className="btn-icon" onClick={handleCopy} title="Copy SMILES">
            {copied ? <Clipboard className="h-4 w-4 text-green-600" /> : <Copy className="h-4 w-4" />}
          </button>
          <button
            type="button"
            className="btn-icon"
            onClick={() => setIsFullscreen((value) => !value)}
            title={isFullscreen ? 'Exit fullscreen' : 'Fullscreen'}
          >
            {isFullscreen ? <Minimize2 className="h-4 w-4" /> : <Expand className="h-4 w-4" />}
          </button>
          {onClose && (
            <button type="button" className="btn-icon" onClick={() => onClose(null)} title="Close">
              <X className="h-4 w-4" />
            </button>
          )}
        </div>
      </div>

      <div className="relative min-h-0 flex-1 bg-white">
        {loading && (
          <div className="absolute inset-0 z-10 flex items-center justify-center bg-white">
            <Loader2 className="h-6 w-6 animate-spin text-primary-600" />
          </div>
        )}
        {EditorComponent && provider && (
        <EditorComponent
          staticResourcesUrl={import.meta.env.BASE_URL}
          structServiceProvider={provider}
          onInit={handleInit}
          errorHandler={(message) => setError(String(message))}
          disableMacromoleculesEditor
          buttons={{
            miew: { hidden: true },
            recognize: { hidden: true },
            help: { hidden: true },
            about: { hidden: true },
          }}
        />
        )}
      </div>

      <div className="shrink-0 border-t border-gray-200 bg-gray-50 p-3">
        <div className="flex flex-col gap-2 lg:flex-row lg:items-center">
          <div className="flex min-w-0 flex-1 items-center gap-1">
            <input
              value={draftSmiles}
              onChange={(event) => setDraftSmiles(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === 'Enter') {
                  event.preventDefault()
                  handleApplyText()
                }
              }}
              className="input-field min-w-0 flex-1 font-mono text-xs"
              aria-label="SMILES"
              placeholder="SMILES"
            />
            <button type="button" onClick={handleApplyText} className="btn-icon shrink-0" title="Load SMILES">
              <RefreshCw className="h-4 w-4" />
            </button>
          </div>
          <div className="flex shrink-0 justify-end gap-2">
            {onClose && (
              <button type="button" onClick={() => onClose(null)} className="btn-secondary">
                Cancel
              </button>
            )}
            <button
              type="button"
              onClick={handleConfirm}
              disabled={validating || loading}
              className="btn-primary inline-flex min-w-[112px] items-center justify-center gap-2"
            >
              {validating ? <Loader2 className="h-4 w-4 animate-spin" /> : <Check className="h-4 w-4" />}
              Use structure
            </button>
          </div>
        </div>
        {error && <p className="mt-2 text-sm text-red-600" role="alert">{error}</p>}
      </div>
    </div>
  )

  if (!showModal) return editor

  return (
    <div className="fixed inset-0 z-[70] flex items-center justify-center bg-black/55 p-2 sm:p-5">
      {editor}
    </div>
  )
})

MoleculeDrawer.displayName = 'MoleculeDrawer'

export default MoleculeDrawer

export function useMoleculeDrawer() {
  const [isOpen, setIsOpen] = useState(false)
  const [smiles, setSmiles] = useState('')
  const resolveRef = useRef(null)

  const openDrawer = useCallback((value = '') => {
    setSmiles(value)
    setIsOpen(true)
    return new Promise((resolve) => {
      resolveRef.current = resolve
    })
  }, [])

  const handleClose = useCallback((result) => {
    setIsOpen(false)
    resolveRef.current?.(result)
    resolveRef.current = null
  }, [])

  const DrawerModal = useCallback(() => {
    if (!isOpen) return null
    return (
      <MoleculeDrawer
        showModal
        initialSmiles={smiles}
        onClose={handleClose}
        onSmilesChange={setSmiles}
      />
    )
  }, [handleClose, isOpen, smiles])

  return {
    openDrawer,
    closeDrawer: () => handleClose(null),
    isOpen,
    currentSmiles: smiles,
    DrawerModal,
  }
}

export function DrawMoleculeButton({
  onSmilesSelected,
  initialSmiles = '',
  className,
  children,
}) {
  const { openDrawer, DrawerModal } = useMoleculeDrawer()

  const handleClick = async () => {
    const result = await openDrawer(initialSmiles)
    if (result && onSmilesSelected) onSmilesSelected(result)
  }

  return (
    <>
      <button
        type="button"
        onClick={handleClick}
        className={cn(
          'inline-flex items-center gap-2 rounded-md bg-primary-50 px-3 py-2 text-sm font-medium text-primary-700 transition-colors hover:bg-primary-100',
          className,
        )}
      >
        <Pencil className="h-4 w-4" />
        <span>{children || 'Draw Molecule'}</span>
      </button>
      <DrawerModal />
    </>
  )
}

