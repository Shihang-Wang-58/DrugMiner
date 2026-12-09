import { useCallback, useEffect, useRef, useState } from 'react'
import {
  Camera,
  Maximize2,
  Minimize2,
  PanelRight,
  RotateCcw,
  RefreshCw,
  AlertCircle,
  Loader2,
} from 'lucide-react'
import { cn } from '../lib/utils'

let viewerModulePromise = null

const loadViewerModule = () => {
  if (!viewerModulePromise) {
    viewerModulePromise = Promise.all([
      import('molstar/lib/apps/viewer/app'),
      import('molstar/build/viewer/molstar.css'),
    ]).then(([viewerModule]) => viewerModule)
  }
  return viewerModulePromise
}

const inferFormat = (value = '', fallback = 'pdb') => {
  const clean = String(value).toLowerCase().split('?')[0]
  if (clean.endsWith('.bcif')) return 'mmcif'
  if (clean.endsWith('.cif') || clean.endsWith('.mmcif')) return 'mmcif'
  if (clean.endsWith('.pdbqt')) return 'pdbqt'
  if (clean.endsWith('.sdf') || clean.endsWith('.sd')) return 'sdf'
  if (clean.endsWith('.mol2')) return 'mol2'
  if (clean.endsWith('.mol')) return 'mol'
  if (clean.endsWith('.xyz')) return 'xyz'
  return fallback
}

const normalizeFormat = (format, value) => {
  const candidate = String(format || inferFormat(value)).toLowerCase()
  if (candidate === 'cif') return 'mmcif'

  return candidate
}

const EMPTY_STRUCTURES = Object.freeze([])

const extraStructureData = (ligands, dockingResult) => {
  const values = [...(Array.isArray(ligands) ? ligands : []), ...(dockingResult?.poses || [])]
  return values
    .map((item) => {
      if (typeof item === 'string' && (item.includes('$$$$') || item.includes('V2000') || item.includes('V3000'))) {
        return { data: item, format: 'sdf', label: 'Ligand' }
      }
      if (!item || typeof item !== 'object') return null
      const data = item.sdf || item.data || item.structure_data
      if (!data) return null
      return {
        data,
        format: normalizeFormat(item.format || (item.sdf ? 'sdf' : ''), item.name || ''),
        label: item.name || item.ligand_id || 'Ligand',
      }
    })
    .filter(Boolean)
}

export default function MolStarViewer({
  pdbId,
  pdbData,
  structureData,
  structureFormat,
  structureUrl,
  ligands = EMPTY_STRUCTURES,
  dockingResult,
  className,
  showControls = true,
  height = 560,
  onStructureLoad,
  onError,
}) {
  const shellRef = useRef(null)
  const containerRef = useRef(null)
  const viewerRef = useRef(null)
  const loadSequenceRef = useRef(0)
  const [ready, setReady] = useState(false)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [isFullscreen, setIsFullscreen] = useState(false)
  const [panelsVisible, setPanelsVisible] = useState(false)

  useEffect(() => {
    let disposed = false

    const initialize = async () => {
      try {
        const { Viewer } = await loadViewerModule()
        const viewer = await Viewer.create(containerRef.current, {
          layoutIsExpanded: false,
          layoutShowControls: false,
          layoutShowRemoteState: false,
          layoutShowSequence: true,
          layoutShowLog: false,
          layoutShowLeftPanel: false,
          collapseRightPanel: false,
          viewportShowExpand: false,
          viewportShowControls: true,
          viewportShowSettings: true,
          viewportShowSelectionMode: true,
          viewportShowAnimation: true,
          viewportShowTrajectoryControls: true,
          pdbProvider: 'rcsb',
          emdbProvider: 'rcsb',
        })
        if (disposed) {
          viewer.dispose()
          return
        }
        viewerRef.current = viewer
        setReady(true)
      } catch (viewerError) {
        if (disposed) return
        const message = viewerError?.message || 'Mol* initialization failed'
        setError(message)
        setLoading(false)
        onError?.(viewerError)
      }
    }

    initialize()
    return () => {
      disposed = true
      loadSequenceRef.current += 1
      viewerRef.current?.dispose()
      viewerRef.current = null
    }
  }, [])

  useEffect(() => {
    if (!ready || !viewerRef.current) return
    const sequence = ++loadSequenceRef.current
    const viewer = viewerRef.current

    const load = async () => {
      setLoading(true)
      setError('')
      try {
        await viewer.plugin.clear()
        let loaded = false
        const rawData = structureData || pdbData
        if (pdbId) {
          const normalizedId = String(pdbId).trim()
          if (!/^[a-z0-9]{4}$/i.test(normalizedId)) throw new Error('PDB ID must contain four letters or numbers')
          await viewer.loadPdb(normalizedId.toLowerCase())
          loaded = true
        } else if (rawData) {
          await viewer.loadStructureFromData(
            rawData,
            normalizeFormat(structureFormat, ''),
            { dataLabel: 'Uploaded structure' },
          )
          loaded = true
        } else if (structureUrl) {
          await viewer.loadStructureFromUrl(
            structureUrl,
            normalizeFormat(structureFormat, structureUrl),
            structureUrl.toLowerCase().split('?')[0].endsWith('.bcif'),
            { label: 'Structure' },
          )
          loaded = true
        }

        for (const item of extraStructureData(ligands, dockingResult)) {
          await viewer.loadStructureFromData(item.data, item.format, { dataLabel: item.label })
          loaded = true
        }

        if (!loaded) throw new Error('No structure was provided')
        viewer.plugin.canvas3d?.requestCameraReset()
        if (sequence !== loadSequenceRef.current) return
        setLoading(false)
        onStructureLoad?.()
      } catch (loadError) {
        if (sequence !== loadSequenceRef.current) return
        const message = loadError?.message || 'Structure loading failed'
        setError(message)
        setLoading(false)
        onError?.(loadError)
      }
    }

    load()
  }, [ready, pdbId, pdbData, structureData, structureFormat, structureUrl, ligands, dockingResult])

  useEffect(() => {
    const onFullscreen = () => setIsFullscreen(document.fullscreenElement === shellRef.current)
    document.addEventListener('fullscreenchange', onFullscreen)
    return () => document.removeEventListener('fullscreenchange', onFullscreen)
  }, [])

  const togglePanels = useCallback(() => {
    const next = !panelsVisible
    viewerRef.current?.plugin.layout.setProps({ showControls: next })
    setPanelsVisible(next)
  }, [panelsVisible])

  const rotateView = useCallback(() => {
    const camera = viewerRef.current?.plugin.canvas3d?.camera
    if (!camera) return
    const snapshot = camera.getSnapshot()
    const [px, py, pz] = snapshot.position
    const [tx, , tz] = snapshot.target
    const dx = px - tx
    const dz = pz - tz
    const angle = Math.PI / 6
    snapshot.position = [
      tx + dx * Math.cos(angle) - dz * Math.sin(angle),
      py,
      tz + dx * Math.sin(angle) + dz * Math.cos(angle),
    ]
    camera.setState(snapshot, 250)
  }, [])

  const resetView = useCallback(() => {
    viewerRef.current?.plugin.canvas3d?.requestCameraReset()
  }, [])

  const takeScreenshot = useCallback(async () => {
    const screenshot = viewerRef.current?.plugin.helpers.viewportScreenshot
    if (screenshot) {
      await screenshot.download('drugminer-structure.png')
      return
    }
    const canvas = containerRef.current?.querySelector('canvas')
    if (!canvas) return
    const anchor = document.createElement('a')
    anchor.download = 'drugminer-structure.png'
    anchor.href = canvas.toDataURL('image/png')
    anchor.click()
  }, [])

  const toggleFullscreen = useCallback(async () => {
    if (!shellRef.current) return
    if (document.fullscreenElement === shellRef.current) await document.exitFullscreen()
    else await shellRef.current.requestFullscreen()
  }, [])

  return (
    <div ref={shellRef} className={cn('relative flex min-h-0 flex-col overflow-hidden border border-gray-300 bg-gray-950', className)}>
      {showControls && (
        <div className="flex h-11 shrink-0 items-center justify-between border-b border-gray-700 bg-gray-900 px-2">
          <div className="flex items-center gap-1">
            <button type="button" onClick={togglePanels} className={cn('viewer-tool-button', panelsVisible && 'bg-cyan-700 text-white')} title={panelsVisible ? 'Hide Mol* panels' : 'Show Mol* panels'}>
              <PanelRight className="h-4 w-4" />
            </button>
            <button type="button" onClick={rotateView} className="viewer-tool-button" title="Rotate view">
              <RefreshCw className="h-4 w-4" />
            </button>
            <button type="button" onClick={resetView} className="viewer-tool-button" title="Reset camera">
              <RotateCcw className="h-4 w-4" />
            </button>
          </div>
          <div className="min-w-0 px-3 text-center text-xs text-gray-400">
            {pdbId ? 'PDB ' + String(pdbId).toUpperCase() : normalizeFormat(structureFormat, structureUrl || '')?.toUpperCase()}
          </div>
          <div className="flex items-center gap-1">
            <button type="button" onClick={takeScreenshot} className="viewer-tool-button" title="Download screenshot">
              <Camera className="h-4 w-4" />
            </button>
            <button type="button" onClick={toggleFullscreen} className="viewer-tool-button" title={isFullscreen ? 'Exit fullscreen' : 'Fullscreen'}>
              {isFullscreen ? <Minimize2 className="h-4 w-4" /> : <Maximize2 className="h-4 w-4" />}
            </button>
          </div>
        </div>
      )}

      <div className="relative min-h-0 flex-1">
        <div
          ref={containerRef}
          style={{ height: isFullscreen ? 'calc(100vh - 44px)' : height }}
          className="molstar-host w-full"
        />
        {loading && (
          <div className="absolute inset-0 z-20 flex items-center justify-center bg-gray-950">
            <div className="text-center text-sm text-gray-300">
              <Loader2 className="mx-auto mb-3 h-7 w-7 animate-spin text-cyan-400" />
              Loading structure...
            </div>
          </div>
        )}
        {error && !loading && (
          <div className="absolute inset-0 z-20 flex items-center justify-center bg-gray-950 p-6">
            <div className="max-w-md text-center">
              <AlertCircle className="mx-auto mb-3 h-8 w-8 text-red-400" />
              <p className="font-medium text-red-300">Could not display this structure</p>
              <p className="mt-2 break-words text-sm text-gray-400">{error}</p>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}

export function MolStarMini({ pdbId, className, size = 180 }) {
  return <MolStarViewer pdbId={pdbId} className={className} height={size} showControls={false} />
}
