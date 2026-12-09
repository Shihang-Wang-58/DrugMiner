import { useState } from 'react'
import { Link } from 'react-router-dom'
import {
  ArrowLeft,
  BookOpen,
  Calendar,
  Download,
  ExternalLink,
  FileText,
  Loader2,
  Search,
  X,
} from 'lucide-react'
import { useTranslation } from 'react-i18next'
import {
  exportLiterature,
  getLiteratureArticle,
  getRelatedLiterature,
  getResultBlob,
  searchLiterature,
} from '../../lib/api'

const identifierFor = (record) => (
  record?.citation_id || record?.pmid || record?.pmcid || record?.doi || record?.source_id
)

export default function LiteratureSearch() {
  const { i18n } = useTranslation()
  const isZh = i18n.language === 'zh'
  const [query, setQuery] = useState('')
  const [fromYear, setFromYear] = useState('')
  const [toYear, setToYear] = useState('')
  const [sort, setSort] = useState('relevance')
  const [openAccess, setOpenAccess] = useState(false)
  const [articleType, setArticleType] = useState('')
  const [result, setResult] = useState(null)
  const [selected, setSelected] = useState(null)
  const [related, setRelated] = useState([])
  const [relatedLabel, setRelatedLabel] = useState('')
  const [loading, setLoading] = useState(false)
  const [detailLoading, setDetailLoading] = useState(false)
  const [exporting, setExporting] = useState('')
  const [error, setError] = useState('')

  const text = {
    back: isZh ? '返回工具' : 'Back to tools',
    title: isZh ? '生物医学文献检索' : 'Biomedical Literature',
    subtitle: isZh ? '检索 Europe PMC，查看摘要、引用关系并导出标准引文。' : 'Search Europe PMC, inspect evidence relationships, and export citations.',
    query: isZh ? '疾病、靶点、通路、化合物或 DOI' : 'Disease, target, pathway, compound, or DOI',
    search: isZh ? '检索文献' : 'Search literature',
    from: isZh ? '起始年份' : 'From year',
    to: isZh ? '结束年份' : 'To year',
    oa: isZh ? '仅开放获取' : 'Open access only',
    allTypes: isZh ? '全部文章类型' : 'All article types',
    review: isZh ? '综述' : 'Review',
    research: isZh ? '研究论文' : 'Research Article',
    results: isZh ? '检索结果' : 'Results',
    noResults: isZh ? '输入检索词开始查询。' : 'Enter a query to search the literature.',
    citations: isZh ? '引用本文' : 'Cited by',
    references: isZh ? '参考文献' : 'References',
    abstract: isZh ? '摘要' : 'Abstract',
    related: isZh ? '关联文献' : 'Related records',
    export: isZh ? '导出' : 'Export',
  }

  const submit = async (event) => {
    event.preventDefault()
    if (!query.trim()) return
    setLoading(true)
    setError('')
    setSelected(null)
    setRelated([])
    try {
      const response = await searchLiterature({
        query: query.trim(),
        from_year: fromYear ? Number(fromYear) : null,
        to_year: toYear ? Number(toYear) : null,
        sort,
        open_access: openAccess,
        article_type: articleType || null,
        limit: 20,
      })
      setResult(response.data)
    } catch (requestError) {
      setError(requestError.response?.data?.detail || requestError.message || 'Literature search failed')
    } finally {
      setLoading(false)
    }
  }

  const openRecord = async (record) => {
    setSelected(record)
    setRelated([])
    setRelatedLabel('')
    const identifier = identifierFor(record)
    if (!identifier) return
    setDetailLoading(true)
    try {
      const response = await getLiteratureArticle(identifier)
      setSelected(response.data.record || record)
    } catch {
      setSelected(record)
    } finally {
      setDetailLoading(false)
    }
  }

  const loadRelated = async (relation) => {
    if (!selected) return
    setDetailLoading(true)
    setError('')
    try {
      const response = await getRelatedLiterature(identifierFor(selected), relation, 12)
      setRelated(response.data.records || [])
      setRelatedLabel(relation)
    } catch (requestError) {
      setError(requestError.response?.data?.detail || 'Could not load related literature')
    } finally {
      setDetailLoading(false)
    }
  }

  const exportRecords = async (format) => {
    const records = result?.records || []
    if (!records.length) return
    setExporting(format)
    try {
      const response = await exportLiterature(records, format)
      const artifact = response.data.artifact
      const download = await getResultBlob(artifact.download_url)
      const blobUrl = URL.createObjectURL(download.data)
      const anchor = document.createElement('a')
      anchor.href = blobUrl
      anchor.download = artifact.name
      document.body.appendChild(anchor)
      anchor.click()
      document.body.removeChild(anchor)
      URL.revokeObjectURL(blobUrl)
    } catch (requestError) {
      setError(requestError.response?.data?.detail || 'Citation export failed')
    } finally {
      setExporting('')
    }
  }

  return (
    <div className="min-h-screen bg-gray-50 py-10">
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
        <Link to="/tools" className="mb-5 inline-flex items-center text-sm text-gray-600 hover:text-gray-900">
          <ArrowLeft className="mr-2 h-4 w-4" />{text.back}
        </Link>

        <header className="mb-7 border-b border-gray-200 pb-6">
          <div className="flex items-start gap-4">
            <div className="flex h-12 w-12 shrink-0 items-center justify-center rounded-lg bg-emerald-600">
              <BookOpen className="h-6 w-6 text-white" />
            </div>
            <div>
              <h1 className="text-3xl font-bold text-gray-900">{text.title}</h1>
              <p className="mt-2 text-gray-600">{text.subtitle}</p>
            </div>
          </div>
        </header>

        <form onSubmit={submit} className="mb-7 border-y border-gray-200 bg-white p-5">
          <div className="flex flex-col gap-3 lg:flex-row">
            <div className="relative flex-1">
              <Search className="absolute left-3 top-3.5 h-5 w-5 text-gray-400" />
              <input
                value={query}
                onChange={(event) => setQuery(event.target.value)}
                className="input-field pl-10"
                placeholder={text.query}
                maxLength={500}
              />
            </div>
            <button type="submit" disabled={loading || !query.trim()} className="btn-primary min-w-40 disabled:opacity-50">
              {loading ? <Loader2 className="mr-2 h-4 w-4 animate-spin" /> : <Search className="mr-2 h-4 w-4" />}
              {text.search}
            </button>
          </div>
          <div className="mt-4 grid grid-cols-2 gap-3 md:grid-cols-5">
            <input type="number" min="1800" max="2200" value={fromYear} onChange={(event) => setFromYear(event.target.value)} className="input-field py-2" placeholder={text.from} />
            <input type="number" min="1800" max="2200" value={toYear} onChange={(event) => setToYear(event.target.value)} className="input-field py-2" placeholder={text.to} />
            <select value={sort} onChange={(event) => setSort(event.target.value)} className="input-field py-2">
              <option value="relevance">{isZh ? '相关性排序' : 'Relevance'}</option>
              <option value="date">{isZh ? '最新发表' : 'Newest'}</option>
              <option value="citations">{isZh ? '被引次数' : 'Most cited'}</option>
            </select>
            <select value={articleType} onChange={(event) => setArticleType(event.target.value)} className="input-field py-2">
              <option value="">{text.allTypes}</option>
              <option value="Review">{text.review}</option>
              <option value="research-article">{text.research}</option>
            </select>
            <label className="flex min-h-11 items-center gap-2 rounded-lg border border-gray-300 px-3 text-sm text-gray-700">
              <input type="checkbox" checked={openAccess} onChange={(event) => setOpenAccess(event.target.checked)} className="h-4 w-4" />
              {text.oa}
            </label>
          </div>
        </form>

        {error && (
          <div className="mb-5 flex items-start justify-between rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-700">
            <span>{error}</span><button type="button" onClick={() => setError('')}><X className="h-4 w-4" /></button>
          </div>
        )}

        <div className="grid min-h-[560px] gap-6 lg:grid-cols-[minmax(0,1.35fr)_minmax(340px,0.65fr)]">
          <section>
            <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
              <h2 className="text-lg font-semibold text-gray-900">
                {text.results}{result ? ' (' + result.hit_count.toLocaleString() + ')' : ''}
              </h2>
              {result?.records?.length > 0 && (
                <div className="flex gap-2">
                  {['csv', 'ris', 'bibtex'].map((format) => (
                    <button key={format} type="button" onClick={() => exportRecords(format)} disabled={Boolean(exporting)} className="btn-secondary px-3 py-2 text-xs">
                      {exporting === format ? <Loader2 className="mr-1 h-3.5 w-3.5 animate-spin" /> : <Download className="mr-1 h-3.5 w-3.5" />}
                      {format.toUpperCase()}
                    </button>
                  ))}
                </div>
              )}
            </div>
            <div className="space-y-3">
              {!result && <div className="border border-dashed border-gray-300 bg-white p-10 text-center text-gray-500">{text.noResults}</div>}
              {result?.records?.map((record) => (
                <button
                  key={record.citation_id}
                  type="button"
                  onClick={() => openRecord(record)}
                  className={'w-full rounded-lg border bg-white p-4 text-left transition-colors ' + (selected?.citation_id === record.citation_id ? 'border-emerald-500' : 'border-gray-200 hover:border-emerald-300')}
                >
                  <div className="mb-2 flex flex-wrap items-center gap-2 text-xs text-gray-500">
                    <span className="font-mono font-semibold text-emerald-700">{record.citation_id}</span>
                    {record.year && <span><Calendar className="mr-1 inline h-3.5 w-3.5" />{record.year}</span>}
                    {record.open_access && <span className="rounded bg-emerald-50 px-2 py-0.5 text-emerald-700">Open access</span>}
                    <span>{record.cited_by_count || 0} {isZh ? '次引用' : 'citations'}</span>
                  </div>
                  <h3 className="font-semibold leading-snug text-gray-900">{record.title || record.citation_id}</h3>
                  <p className="mt-2 line-clamp-1 text-sm text-gray-600">{record.authors || record.journal}</p>
                  {record.abstract && <p className="mt-2 line-clamp-2 text-sm leading-relaxed text-gray-500">{record.abstract}</p>}
                </button>
              ))}
            </div>
          </section>

          <aside className="relative border-l border-gray-200 pl-0 lg:pl-6">
            {!selected ? (
              <div className="sticky top-24 border border-gray-200 bg-white p-8 text-center text-gray-500">
                <FileText className="mx-auto mb-3 h-8 w-8 text-gray-300" />
                {isZh ? '选择一篇文献查看证据详情。' : 'Select a record to inspect its evidence details.'}
              </div>
            ) : (
              <div className="sticky top-24 max-h-[calc(100vh-7rem)] overflow-y-auto border border-gray-200 bg-white p-5">
                <div className="mb-3 flex items-start justify-between gap-3">
                  <span className="font-mono text-xs font-semibold text-emerald-700">{selected.citation_id}</span>
                  <a href={selected.url} target="_blank" rel="noreferrer" className="text-gray-500 hover:text-emerald-700" title="Open source">
                    <ExternalLink className="h-4 w-4" />
                  </a>
                </div>
                <h2 className="text-lg font-semibold leading-snug text-gray-900">{selected.title}</h2>
                <p className="mt-3 text-sm text-gray-600">{selected.authors}</p>
                <p className="mt-1 text-sm text-gray-500">{[selected.journal, selected.year].filter(Boolean).join(' · ')}</p>

                <div className="mt-5 border-t border-gray-100 pt-4">
                  <h3 className="mb-2 text-sm font-semibold text-gray-900">{text.abstract}</h3>
                  <p className="text-sm leading-6 text-gray-600">{selected.abstract || (isZh ? '暂无摘要。' : 'No abstract available.')}</p>
                </div>

                <div className="mt-5 grid grid-cols-2 gap-2">
                  <button type="button" onClick={() => loadRelated('citations')} className="btn-secondary px-3 py-2 text-sm">{text.citations}</button>
                  <button type="button" onClick={() => loadRelated('references')} className="btn-secondary px-3 py-2 text-sm">{text.references}</button>
                </div>

                {(detailLoading || related.length > 0) && (
                  <div className="mt-5 border-t border-gray-100 pt-4">
                    <h3 className="mb-3 text-sm font-semibold text-gray-900">{text.related}: {relatedLabel || '-'}</h3>
                    {detailLoading && <Loader2 className="h-5 w-5 animate-spin text-emerald-600" />}
                    <div className="space-y-3">
                      {related.map((record) => (
                        <button key={record.citation_id} type="button" onClick={() => openRecord(record)} className="block w-full border-l-2 border-gray-200 pl-3 text-left hover:border-emerald-400">
                          <span className="text-xs font-mono text-emerald-700">{record.citation_id}</span>
                          <span className="mt-1 block text-sm font-medium leading-snug text-gray-800">{record.title}</span>
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}
          </aside>
        </div>
      </div>
    </div>
  )
}
