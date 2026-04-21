import { useMemo, useState } from 'react'
import './App.css'

const WIKI_BASE_URL = import.meta.env.DEV ? '/wiki' : 'https://en.wikipedia.org'
const wikiCache = new Map()
const CACHE_TTL_MS = 5 * 60 * 1000

const STOP_WORDS = new Set([
  'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from', 'has', 'he', 'in', 'is', 'it',
  'its', 'of', 'on', 'that', 'the', 'to', 'was', 'were', 'will', 'with', 'this', 'these', 'those',
  'or', 'if', 'into', 'about', 'than', 'then', 'them', 'they', 'their', 'there', 'have', 'had',
  'we', 'our', 'you', 'your', 'i', 'my', 'me', 'not', 'no', 'yes', 'can', 'could', 'should',
])

function tokenize(text) {
  return (text.toLowerCase().match(/[a-z0-9]+/g) ?? []).filter((t) => t.length > 1)
}

function formatScore(value, places = 4) {
  return Number(value.toFixed(places))
}

function buildIndex(documents) {
  const postings = new Map()
  const docStats = new Map()
  const idf = new Map()
  let totalLength = 0

  for (const doc of documents) {
    const tokens = tokenize(`${doc.title} ${doc.text}`)
    const tf = new Map()

    for (const token of tokens) {
      tf.set(token, (tf.get(token) ?? 0) + 1)
    }

    const length = tokens.length
    totalLength += length

    docStats.set(doc.id, {
      id: doc.id,
      tf,
      length,
      title: doc.title,
      text: doc.text,
      url: doc.url,
    })

    for (const [term, freq] of tf) {
      const list = postings.get(term) ?? []
      list.push({ docId: doc.id, tf: freq })
      postings.set(term, list)
    }
  }

  const N = documents.length || 1
  const avgLength = totalLength / N

  for (const [term, list] of postings) {
    const df = list.length
    idf.set(term, Math.log(1 + (N - df + 0.5) / (df + 0.5)))
  }

  return { postings, docStats, idf, avgLength, totalDocs: documents.length }
}

function bm25TermScore(tf, idf, dl, avgdl, k1 = 1.2, b = 0.75) {
  const denom = tf + k1 * (1 - b + b * (dl / (avgdl || 1)))
  return idf * ((tf * (k1 + 1)) / denom)
}

function cosineSimilaritySparse(queryVector, docVector) {
  let dot = 0
  let queryNormSq = 0
  let docNormSq = 0

  for (const [term, qWeight] of queryVector) {
    queryNormSq += qWeight * qWeight
    const dWeight = docVector.get(term) ?? 0
    dot += qWeight * dWeight
  }

  for (const weight of docVector.values()) {
    docNormSq += weight * weight
  }

  const denom = Math.sqrt(queryNormSq) * Math.sqrt(docNormSq)
  if (denom === 0) return 0
  return dot / denom
}

function normalizeScores(results, key) {
  if (!results.length) return
  const max = Math.max(...results.map((r) => r[key]))
  const min = Math.min(...results.map((r) => r[key]))

  for (const row of results) {
    if (max === min) {
      row[`${key}Norm`] = 1
    } else {
      row[`${key}Norm`] = (row[key] - min) / (max - min)
    }
  }
}

async function fetchArticleDocuments(query, onProgress) {
  const clean = query.trim().toLowerCase()
  const cached = wikiCache.get(clean)
  if (cached && Date.now() - cached.ts < CACHE_TTL_MS) {
    onProgress(100)
    return { docs: cached.docs, fromCache: true }
  }

  const searchLimit = 25
  const pageLimit = 30
  const docs = []
  const seenTitles = new Set()

  const searchUrl = `${WIKI_BASE_URL}/w/api.php?action=query&list=search&srsearch=${encodeURIComponent(query)}&srlimit=${searchLimit}&format=json&origin=*`
  const searchRes = await fetch(searchUrl)
  if (!searchRes.ok) {
    throw new Error(`Article search failed (${searchRes.status})`)
  }

  onProgress(25)
  const searchData = await searchRes.json()
  const titles = (searchData?.query?.search ?? [])
    .map((item) => item?.title)
    .filter(Boolean)
    .slice(0, pageLimit)

  if (!titles.length) {
    onProgress(100)
    return { docs: [], fromCache: false }
  }

  for (let i = 0; i < titles.length; i += 1) {
    const title = titles[i]
    if (seenTitles.has(title)) continue
    seenTitles.add(title)

    const summaryUrl = `${WIKI_BASE_URL}/api/rest_v1/page/summary/${encodeURIComponent(title)}`

    try {
      const summaryRes = await fetch(summaryUrl)
      if (!summaryRes.ok) continue
      const summary = await summaryRes.json()
      const text = summary?.extract?.trim()
      if (!text) continue

      docs.push({
        id: docs.length + 1,
        title: summary.title,
        text,
        url: summary?.content_urls?.desktop?.page ?? '#',
      })
    } catch {
      // Keep partial results when some article summary calls fail.
    }

    const progress = 25 + Math.round(((i + 1) / titles.length) * 75)
    onProgress(Math.min(progress, 100))
  }

  wikiCache.set(clean, { ts: Date.now(), docs })
  return { docs, fromCache: false }
}

function buildTfIdfVector(tfMap, idfMap) {
  const vector = new Map()
  for (const [term, tf] of tfMap) {
    const idf = idfMap.get(term) ?? 0
    vector.set(term, tf * idf)
  }
  return vector
}

function runRetrievalPipeline(query, docs, topK, expansionTerms) {
  const index = buildIndex(docs)
  const queryTokens = tokenize(query).filter((t) => !STOP_WORDS.has(t))

  if (!queryTokens.length || !index.totalDocs) {
    return {
      queryTokens,
      expandedTerms: [],
      rows: [],
      index,
    }
  }

  const queryTf = new Map()
  for (const t of queryTokens) {
    queryTf.set(t, (queryTf.get(t) ?? 0) + 1)
  }

  const bm25Initial = []
  for (const stats of index.docStats.values()) {
    let score = 0
    for (const [term, qtf] of queryTf) {
      const tf = stats.tf.get(term)
      if (!tf) continue
      const idf = index.idf.get(term) ?? 0
      score += bm25TermScore(tf, idf, stats.length, index.avgLength) * qtf
    }
    bm25Initial.push({ docId: stats.id, score })
  }

  bm25Initial.sort((a, b) => b.score - a.score)
  const feedbackDocs = bm25Initial.slice(0, Math.min(5, bm25Initial.length))

  const expansionCandidates = new Map()
  for (const row of feedbackDocs) {
    const doc = index.docStats.get(row.docId)
    if (!doc) continue

    for (const [term, tf] of doc.tf) {
      if (queryTf.has(term) || STOP_WORDS.has(term)) continue
      const idf = index.idf.get(term) ?? 0
      const contribution = tf * idf
      expansionCandidates.set(term, (expansionCandidates.get(term) ?? 0) + contribution)
    }
  }

  const expandedTerms = [...expansionCandidates.entries()]
    .sort((a, b) => b[1] - a[1])
    .slice(0, expansionTerms)
    .map(([term]) => term)

  const weightedQueryTf = new Map(queryTf)
  for (const term of expandedTerms) {
    weightedQueryTf.set(term, (weightedQueryTf.get(term) ?? 0) + 0.55)
  }

  const queryVector = buildTfIdfVector(weightedQueryTf, index.idf)

  const rows = []
  for (const stats of index.docStats.values()) {
    let bm25 = 0
    for (const [term, qWeight] of weightedQueryTf) {
      const tf = stats.tf.get(term)
      if (!tf) continue
      const idf = index.idf.get(term) ?? 0
      bm25 += bm25TermScore(tf, idf, stats.length, index.avgLength) * qWeight
    }

    const docVector = buildTfIdfVector(stats.tf, index.idf)
    const cosine = cosineSimilaritySparse(queryVector, docVector)

    rows.push({
      docId: stats.id,
      title: stats.title,
      url: stats.url,
      snippet: stats.text,
      bm25,
      cosine,
      hybrid: 0,
    })
  }

  normalizeScores(rows, 'bm25')
  normalizeScores(rows, 'cosine')

  for (const row of rows) {
    row.hybrid = 0.65 * (row.bm25Norm ?? 0) + 0.35 * (row.cosineNorm ?? 0)
  }

  rows.sort((a, b) => b.hybrid - a.hybrid)

  return {
    queryTokens,
    expandedTerms,
    rows: rows.slice(0, topK),
    index,
  }
}

function App() {
  const [query, setQuery] = useState('bm25 query expansion cosine similarity')
  const [topK, setTopK] = useState(8)
  const [expansionTerms, setExpansionTerms] = useState(5)
  const [documents, setDocuments] = useState([])
  const [fromCache, setFromCache] = useState(false)
  const [isLoading, setIsLoading] = useState(false)
  const [progress, setProgress] = useState(0)
  const [error, setError] = useState('')
  const [hasRun, setHasRun] = useState(false)

  const result = useMemo(() => {
    return runRetrievalPipeline(query, documents, topK, expansionTerms)
  }, [query, documents, topK, expansionTerms])

  const handleRun = async () => {
    setHasRun(false)
    setError('')
    setIsLoading(true)
    setProgress(5)

    try {
      const trimmed = query.trim()
      if (!trimmed) {
        setDocuments([])
        setFromCache(false)
        setProgress(100)
        setHasRun(true)
        return
      }

      const { docs, fromCache: cached } = await fetchArticleDocuments(trimmed, setProgress)
      setDocuments(docs)
      setFromCache(cached)
      setProgress(100)
      setHasRun(true)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load articles.')
      setDocuments([])
      setProgress(0)
    } finally {
      setIsLoading(false)
    }
  }

  return (
    <main className="app-shell">
      <section className="control-panel">
        <div className="field-group wide">
          <label htmlFor="query">Test Query</label>
          <input
            id="query"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Try: neural retrieval in sparse indexing"
          />
        </div>

        <div className="field-group">
          <label htmlFor="topk">Top K</label>
          <input
            id="topk"
            type="number"
            min={3}
            max={20}
            value={topK}
            onChange={(e) => setTopK(Math.min(20, Math.max(3, Number(e.target.value) || 8)))}
          />
        </div>

        <div className="field-group">
          <label htmlFor="expand">Expansion Terms</label>
          <input
            id="expand"
            type="number"
            min={1}
            max={10}
            value={expansionTerms}
            onChange={(e) => setExpansionTerms(Math.min(10, Math.max(1, Number(e.target.value) || 5)))}
          />
        </div>

        <button className="run-btn" onClick={handleRun} disabled={isLoading}>
          {isLoading ? `Loading Articles ${Math.round(progress)}%` : 'Run Retrieval Test'}
        </button>
      </section>

      {error ? <section className="error-box">{error}</section> : null}

      {hasRun && (
        <>
          <section className="metrics-grid">
            <article className="metric">
              <h2>Documents Loaded</h2>
              <p>{documents.length}</p>
            </article>
            <article className="metric">
              <h2>Original Terms</h2>
              <p>{result.queryTokens.length}</p>
            </article>
            <article className="metric">
              <h2>Expansion Terms</h2>
              <p>{result.expandedTerms.length}</p>
            </article>
            <article className="metric">
              <h2>Cache</h2>
              <p>{fromCache ? 'Hit' : 'Miss'}</p>
            </article>
          </section>

          <section className="expansion-card">
            <h2>Expanded Query</h2>
            <p>
              <strong>Original:</strong> {result.queryTokens.join(' ') || 'none'}
            </p>
            <p>
              <strong>Added:</strong> {result.expandedTerms.join(', ') || 'none'}
            </p>
          </section>

          <section className="result-list">
            <h2>Ranked Articles</h2>
            {result.rows.length === 0 ? (
              <p className="empty">No ranked documents. Try a broader query.</p>
            ) : (
              result.rows.map((row, idx) => (
                <article className="result-row" key={row.docId}>
                  <div className="result-header">
                    <p className="rank">#{idx + 1}</p>
                    <a href={row.url} target="_blank" rel="noreferrer">
                      {row.title}
                    </a>
                  </div>

                  <p className="snippet">{row.snippet}</p>

                  <div className="scores">
                    <span>BM25 {formatScore(row.bm25)}</span>
                    <span>Cosine {formatScore(row.cosine)}</span>
                    <span>Hybrid {formatScore(row.hybrid)}</span>
                  </div>
                </article>
              ))
            )}
          </section>
        </>
      )}
    </main>
  )
}

export default App