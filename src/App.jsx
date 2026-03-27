import { useMemo, useState, useEffect } from 'react'
import './App.css'

const wikiCache = new Map()
const CACHE_TTL_MS = 5 * 60 * 1000
const WIKI_BASE_URL = import.meta.env.DEV ? '/wiki' : 'https://en.wikipedia.org'

// Fetch live Wikipedia docs for user-entered search terms.
async function fetchWikipediaDocuments(searchTerms, onProgress) {
  const docs = []
  const queries = [...new Set((searchTerms ?? []).map((x) => x.trim()).filter(Boolean))]
  let failedSearchRequests = 0
  let failedPageRequests = 0
  let rateLimitedRequests = 0
  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms))

  const cacheKey = queries.join('||').toLowerCase()
  const cached = wikiCache.get(cacheKey)
  if (cached && Date.now() - cached.timestamp < CACHE_TTL_MS) {
    if (onProgress) onProgress(100)
    return {
      docs: cached.docs,
      meta: {
        attemptedTerms: queries,
        failedSearchRequests: 0,
        failedPageRequests: 0,
        rateLimitedRequests: 0,
        fromCache: true,
      },
    }
  }

  const tryFetchJson = async (path) => {
    const url = `${WIKI_BASE_URL}${path}`

    for (let attempt = 0; attempt < 4; attempt += 1) {
      try {
        const res = await fetch(url)

        if (res.status === 429) {
          rateLimitedRequests += 1
          const retryAfter = Number(res.headers.get('retry-after') ?? 0)
          const backoffMs = retryAfter > 0 ? retryAfter * 1000 : 800 * (attempt + 1)
          await sleep(backoffMs)
          continue
        }

        if (!res.ok) {
          return null
        }

        return await res.json()
      } catch {
        await sleep(250 * (attempt + 1))
      }
    }

    return null
  }

  if (!queries.length) {
    if (onProgress) onProgress(100)
    return {
      docs: [],
      meta: {
        attemptedTerms: [],
        failedSearchRequests: 0,
        failedPageRequests: 0,
        rateLimitedRequests: 0,
        fromCache: false,
      },
    }
  }

  const maxResultsPerQuery = 12
  const maxDocs = 60
  const totalBatches = queries.length
  const stripHtml = (html) => (html ?? '').replace(/<[^>]*>/g, ' ').replace(/\s+/g, ' ').trim()
  let completedBatches = 0
  const visited = new Set()

  for (let i = 0; i < queries.length; i += 1) {
    const query = queries[i]

    if (docs.length >= maxDocs) break

    completedBatches += 1
    if (onProgress) {
      const progress = Math.round((completedBatches / totalBatches) * 70)
      onProgress(Math.max(1, progress))
    }

    try {
      const searchData = await tryFetchJson(
        `/w/api.php?action=query&generator=search&gsrsearch=${encodeURIComponent(query)}&gsrlimit=${maxResultsPerQuery}&prop=extracts&explaintext=true&exintro=true&exchars=1800&format=json&origin=*`
      )
      if (!searchData) {
        failedSearchRequests += 1
        continue
      }

      const pages = Object.values(searchData.query?.pages ?? {})

      if (!pages.length) {
        const openData = await tryFetchJson(
          `/w/api.php?action=opensearch&search=${encodeURIComponent(query)}&limit=10&namespace=0&format=json&origin=*`
        )
        const openTitles = Array.isArray(openData?.[1]) ? openData[1] : []
        for (const title of openTitles) {
          if (docs.length >= maxDocs) break
          if (visited.has(title)) continue
          visited.add(title)
          docs.push({
            id: docs.length + 1,
            title,
            text: title,
            url: `https://en.wikipedia.org/wiki/${encodeURIComponent(title.replace(/ /g, '_'))}`,
          })
        }
        continue
      }

      for (const page of pages) {
        if (docs.length >= maxDocs) break
        const title = page?.title
        if (!title || visited.has(title)) continue
        visited.add(title)

        const bodyText = stripHtml(page?.extract)
        if (!bodyText) continue

        docs.push({
          id: docs.length + 1,
          title,
          text: bodyText.substring(0, 2000),
          url: `https://en.wikipedia.org/wiki/${encodeURIComponent(title.replace(/ /g, '_'))}`,
        })
      }
    } catch (e) {
      failedSearchRequests += 1
    }
  }

  if (onProgress) onProgress(100)
  wikiCache.set(cacheKey, {
    timestamp: Date.now(),
    docs,
  })

  return {
    docs,
    meta: {
      attemptedTerms: queries,
      failedSearchRequests,
      failedPageRequests,
      rateLimitedRequests,
      fromCache: false,
    },
  }
}

function getDefaultDocuments() {
  return [
    {
      id: 1,
      title: 'React rendering patterns for large dashboards',
      text: 'React memoization rendering performance dashboard optimization hooks components.',
      url: '#'
    },
    {
      id: 2,
      title: 'Server-side batching and latency engineering',
      text: 'Throughput latency engineering queues batching systems memory bandwidth optimization.',
      url: '#'
    },
    {
      id: 3,
      title: 'BM25 fundamentals and ranking interpretation',
      text: 'BM25 ranking inverse document frequency term frequency normalization retrieval model.',
      url: '#'
    },
    {
      id: 4,
      title: 'Dynamic pruning with WAND and Block-Max WAND',
      text: 'WAND block max WAND pruning threshold retrieval skipping top k candidate evaluation.',
      url: '#'
    },
    {
      id: 5,
      title: 'Quantized scoring pipelines for sparse retrieval',
      text: 'Quantization integer impacts sparse retrieval scoring acceleration low bit representations.',
      url: '#'
    },
    {
      id: 6,
      title: 'Search evaluation metrics for thesis experiments',
      text: 'NDCG recall MRR ablation baseline experiments thesis methodology evaluation quality.',
      url: '#'
    },
    {
      id: 7,
      title: 'Memory efficient index metadata design',
      text: 'Index metadata compression memory footprint posting lists block metadata storage design.',
      url: '#'
    },
    {
      id: 8,
      title: 'Hybrid search and practical relevance tradeoffs',
      text: 'Hybrid search sparse dense retrieval relevance quality latency tradeoff production systems.',
      url: '#'
    },
  ]
}

function tokenize(text) {
  return text.toLowerCase().match(/[a-z0-9]+/g) ?? []
}

function buildIndex(docs) {
  const postings = new Map()
  const docStats = new Map()
  let totalLength = 0
  let totalUnique = 0

  for (const doc of docs) {
    const tokens = tokenize(`${doc.title} ${doc.text}`)
    const tf = new Map()
    for (const token of tokens) {
      tf.set(token, (tf.get(token) ?? 0) + 1)
    }

    const length = tokens.length
    const uniqueLength = tf.size
    totalLength += length
    totalUnique += uniqueLength

    docStats.set(doc.id, {
      length,
      uniqueLength,
      tf,
      doc,
    })

    for (const [term, freq] of tf) {
      const list = postings.get(term) ?? []
      list.push({ docId: doc.id, tf: freq })
      postings.set(term, list)
    }
  }

  const N = docs.length
  const avgLength = totalLength / N
  const avgUniqueLength = totalUnique / N
  const idf = new Map()

  for (const [term, list] of postings) {
    const df = list.length
    const value = Math.log(1 + (N - df + 0.5) / (df + 0.5))
    idf.set(term, value)
  }

  return { postings, docStats, idf, avgLength, avgUniqueLength }
}

function bm25Score(tf, idf, dl, avgdl, k1 = 1.2, b = 0.75) {
  const denom = tf + k1 * (1 - b + b * (dl / avgdl))
  return idf * ((tf * (k1 + 1)) / denom)
}

function improvedImpact(tf, idf, uniqueLen, avgUnique, alpha = 0.65) {
  const densityNorm = 1 + alpha * Math.log(1 + uniqueLen / avgUnique)
  return (idf * tf) / densityNorm
}

function toFixed2(value) {
  return Number(value.toFixed(2))
}

function toFixed4(value) {
  return Number(value.toFixed(4))
}

function toFixed6(value) {
  return Number(value.toFixed(6))
}

function App() {
  const [query, setQuery] = useState('retrieval optimization')
  const [k, setK] = useState(5)
  const [theme, setTheme] = useState('dark')
  const [documents, setDocuments] = useState([])
  const [fetchMeta, setFetchMeta] = useState({
    attemptedTerms: [],
    failedSearchRequests: 0,
    failedPageRequests: 0,
    rateLimitedRequests: 0,
    fromCache: false,
  })
  const [retrieveProgress, setRetrieveProgress] = useState(0)
  const [isRetrieving, setIsRetrieving] = useState(false)
  const [showResults, setShowResults] = useState(false)

  useEffect(() => {
    document.body.className = theme === 'dark' ? 'dark-mode' : 'light-mode'
  }, [theme])

  // Reset results when query or k changes
  useEffect(() => {
    setShowResults(false)
  }, [query, k])

  const handleRetrieve = async () => {
    setShowResults(false) // Hide while retrieving
    setIsRetrieving(true)
    setRetrieveProgress(1)
    
    // Always fetch live docs from Wikipedia using the main query box text.
    try {
      const liveQuery = query.trim()
      if (liveQuery) {
        const { docs, meta } = await fetchWikipediaDocuments([liveQuery], setRetrieveProgress)
        setDocuments(docs)
        setFetchMeta(meta)
      } else {
        setDocuments([])
        setFetchMeta({
          attemptedTerms: [],
          failedSearchRequests: 0,
          failedPageRequests: 0,
          rateLimitedRequests: 0,
          fromCache: false,
        })
      }
    } catch (error) {
      console.error('Error fetching live Wikipedia documents:', error)
      setDocuments([])
      setFetchMeta((prev) => ({
        ...prev,
        failedSearchRequests: prev.failedSearchRequests + 1,
      }))
    }

    setRetrieveProgress(100)

    await new Promise(resolve => setTimeout(resolve, 250))
    setIsRetrieving(false)
    setRetrieveProgress(0)
    setShowResults(true) // Show results after retrieval completes
  }

  const index = useMemo(() => buildIndex(documents), [documents])

  const precomputed = useMemo(() => {
    const quantized = new Map()
    const upperBounds = new Map()

    for (const [term, list] of index.postings) {
      let maxImpact = 0
      const impacts = new Map()

      for (const posting of list) {
        const stats = index.docStats.get(posting.docId)
        const raw = improvedImpact(
          posting.tf,
          index.idf.get(term) ?? 0,
          stats.uniqueLength,
          index.avgUniqueLength,
        )
        maxImpact = Math.max(maxImpact, raw)
        impacts.set(posting.docId, raw)
      }

      const scale = maxImpact === 0 ? 1 : 255 / maxImpact
      const qImpacts = new Map()
      for (const [docId, raw] of impacts) {
        qImpacts.set(docId, Math.round(raw * scale))
      }

      quantized.set(term, { impacts: qImpacts, scale })
      upperBounds.set(term, 255)
    }

    return { quantized, upperBounds }
  }, [index])

  const searchResult = useMemo(() => {
    const terms = tokenize(query)
    if (!terms.length) {
      return null
    }

    const candidateDocIds = new Set()
    const termDocSet = new Map()

    for (const term of terms) {
      const list = index.postings.get(term) ?? []
      const docsWithTerm = new Set()
      for (const posting of list) {
        candidateDocIds.add(posting.docId)
        docsWithTerm.add(posting.docId)
      }
      termDocSet.set(term, docsWithTerm)
    }

    const candidateIds = [...candidateDocIds]

    const runDefaultPipeline = () => {
      const defaultScores = []
      let defaultOps = 0

      for (const docId of candidateIds) {
        const stats = index.docStats.get(docId)
        let score = 0
        for (const term of terms) {
          const tf = stats.tf.get(term)
          if (!tf) continue
          defaultOps += 1
          score += bm25Score(
            tf,
            index.idf.get(term) ?? 0,
            stats.length,
            index.avgLength,
          )
        }
        defaultScores.push({
          docId,
          score,
          title: stats.doc.title,
          url: stats.doc.url,
        })
      }

      defaultScores.sort((a, b) => b.score - a.score)
      return {
        top: defaultScores.slice(0, k),
        ops: defaultOps,
      }
    }

    const runImprovedPipeline = () => {
      let improvedOps = 0
      let skipped = 0
      const topK = []
      let threshold = 0

      for (const docId of candidateIds) {
        let upper = 0
        for (const term of terms) {
          if (termDocSet.get(term)?.has(docId)) {
            upper += precomputed.upperBounds.get(term) ?? 0
          }
        }

        if (upper < threshold) {
          skipped += 1
          continue
        }

        let intScore = 0
        for (const term of terms) {
          const termData = precomputed.quantized.get(term)
          if (!termData) continue
          const value = termData.impacts.get(docId) ?? 0
          if (value > 0) improvedOps += 1
          intScore += value
        }

        const doc = index.docStats.get(docId).doc
        topK.push({ docId, score: intScore, title: doc.title, url: doc.url })
        topK.sort((a, b) => b.score - a.score)
        if (topK.length > k) topK.pop()
        threshold = topK.length === k ? topK[topK.length - 1].score : 0
      }

      return {
        top: [...topK],
        ops: improvedOps,
        skipped,
      }
    }

    const benchmarkAvgMs = (fn, iterations) => {
      const start = performance.now()
      for (let i = 0; i < iterations; i += 1) {
        fn()
      }
      return (performance.now() - start) / iterations
    }

    const firstDefault = runDefaultPipeline()
    const firstImproved = runImprovedPipeline()

    const benchmarkIterations =
      candidateIds.length <= 30 ? 60 : candidateIds.length <= 150 ? 30 : 12

    const defaultTime = benchmarkAvgMs(runDefaultPipeline, benchmarkIterations)
    const improvedTime = benchmarkAvgMs(runImprovedPipeline, benchmarkIterations)

    const defaultTop = firstDefault.top
    const improvedTop = firstImproved.top
    const defaultOps = firstDefault.ops
    const improvedOps = firstImproved.ops
    const skipped = firstImproved.skipped
    const overlapCount = improvedTop.filter((x) =>
      defaultTop.some((d) => d.docId === x.docId),
    ).length

    const minReliableMs = 0.0001
    const speedupText =
      defaultTime > minReliableMs && improvedTime > minReliableMs
        ? `${Math.min(toFixed2(defaultTime / improvedTime), 9999)}x`
        : 'N/A'

    return {
      terms,
      defaultTop,
      improvedTop,
      stats: {
        fetchedDocs: index.docStats.size,
        candidates: candidateIds.length,
        defaultOps,
        improvedOps,
        skipped,
        overlapAtK: `${overlapCount}/${k}`,
        skippedRate: candidateIds.length
          ? `${toFixed2((skipped / candidateIds.length) * 100)}%`
          : '0%',
        defaultTime: toFixed6(defaultTime),
        improvedTime: toFixed6(improvedTime),
        speedupText,
      },
    }
  }, [query, k, index, precomputed])

  return (
    <main className={`page theme-${theme}`}>
      {isRetrieving && (
        <div className="modal-overlay">
          <div className="modal-content">
            <h2>Retrieving...</h2>
            <div className="progress-bar-container">
              <div className="progress-bar" style={{ width: `${Math.min(100, retrieveProgress)}%` }}></div>
            </div>
            <p className="progress-text">{Math.min(100, Math.round(retrieveProgress))}%</p>
            <p className="modal-hint">Fetching live data from Wikipedia may take a little longer.</p>
          </div>
        </div>
      )}
      <header className="hero">
        <div className="hero-top">
          <div>
            <p className="badge">Sparse Retrieval Research Demo</p>
            <h1>QUAD-WAND Prototype</h1>
            <p className="subtitle">
              A side-by-side simulation of default BM25-style retrieval versus an
              improved internal pipeline using compact impacts and threshold pruning.
            </p>
          </div>
          <div className="header-controls">
            <button className="theme-toggle" onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')}>
              {theme === 'dark' ? '☀️' : '🌙'}
            </button>
            <a href="https://github.com/NathanJargon/QUAD-WAND" className="github-link" target="_blank" rel="noopener noreferrer">
              <svg width="24" height="24" viewBox="0 0 24 24" fill="currentColor">
                <path d="M12 0c-6.626 0-12 5.373-12 12 0 5.302 3.438 9.8 8.207 11.387.599.111.793-.261.793-.577v-2.234c-3.338.726-4.033-1.416-4.033-1.416-.546-1.387-1.333-1.756-1.333-1.756-1.089-.745.083-.729.083-.729 1.205.084 1.839 1.237 1.839 1.237 1.07 1.834 2.807 1.304 3.492.997.107-.775.418-1.305.762-1.604-2.665-.305-5.467-1.334-5.467-5.931 0-1.311.469-2.381 1.236-3.221-.124-.303-.535-1.524.117-3.176 0 0 1.008-.322 3.301 1.23.957-.266 1.983-.399 3.003-.404 1.02.005 2.047.138 3.006.404 2.291-1.552 3.297-1.23 3.297-1.23.653 1.653.242 2.874.118 3.176.77.84 1.235 1.911 1.235 3.221 0 4.609-2.807 5.624-5.479 5.921.43.372.823 1.102.823 2.222v 3.293c0 .319.192.694.801.576 4.765-1.589 8.199-6.086 8.199-11.386 0-6.627-5.373-12-12-12z"/>
              </svg>
              GitHub
            </a>
          </div>
        </div>
      </header>

      <section className="controls card">
        <label htmlFor="query">Query</label>
        <input
          id="query"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Type a query..."
        />

        <label htmlFor="topk">Top-K</label>
        <input
          id="topk"
          type="number"
          min={3}
          max={10}
          value={k}
          onChange={(e) => setK(Number(e.target.value) || 5)}
        />

        <button className="retrieve-btn" onClick={handleRetrieve} disabled={isRetrieving}>
          {isRetrieving ? 'Retrieving...' : 'Retrieve'}
        </button>
      </section>

      {showResults && searchResult && (
        <>
          <section className="stats">
            <article className="stat card">
              <h3>Live Docs Fetched</h3>
              <p>{searchResult.stats.fetchedDocs}</p>
            </article>
            <article className="stat card">
              <h3>Fetch Failures</h3>
              <p>{fetchMeta.failedSearchRequests + fetchMeta.failedPageRequests}</p>
            </article>
            <article className="stat card">
              <h3>Rate-Limited</h3>
              <p>{fetchMeta.rateLimitedRequests}</p>
            </article>
            <article className="stat card">
              <h3>Total Candidates</h3>
              <p>{searchResult.stats.candidates}</p>
            </article>
            <article className="stat card">
              <h3>Default (BM25) Time</h3>
              <p>{searchResult.stats.defaultTime} ms</p>
            </article>
            <article className="stat card">
              <h3>Improved (QUAD-WAND) Time</h3>
              <p>{searchResult.stats.improvedTime} ms</p>
            </article>
            <article className="stat card">
              <h3>Speedup (Improved / Default)</h3>
              <p>{searchResult.stats.speedupText}</p>
            </article>
            <article className="stat card">
              <h3>Documents Pruned</h3>
              <p>{searchResult.stats.skippedRate}</p>
            </article>
          </section>

          {searchResult.stats.fetchedDocs === 0 && (
            <section className="card empty-results">
              <h2>No Live Documents Fetched</h2>
              <p>
                Wikipedia returned no usable documents for this retrieve. Terms tried: {fetchMeta.attemptedTerms.join(', ') || 'none'}.
              </p>
              <p>
                Search failures: {fetchMeta.failedSearchRequests}, page failures: {fetchMeta.failedPageRequests}.
              </p>
            </section>
          )}

          {searchResult.stats.fetchedDocs > 0 && searchResult.stats.candidates === 0 && (
            <section className="card empty-results">
              <h2>No Lexical Matches Found</h2>
              <p>
                Fetched {searchResult.stats.fetchedDocs} live Wikipedia documents, but none contain exact token matches
                for this query. Try a broader term or fewer words.
              </p>
            </section>
          )}

          <section className="results-grid">
            <article className="card">
              <h2>Default BM25-Style Process</h2>
              <div className="perf-metric">
                <span className="metric-label">Score Operations:</span>
                <span className="metric-value">{searchResult.stats.defaultOps}</span>
                <span className="metric-separator">|</span>
                <span className="metric-label">Overlap @ K:</span>
                <span className="metric-value">{searchResult.stats.overlapAtK}</span>
              </div>
              <ol>
                {searchResult.defaultTop.map((item) => (
                  <li key={`default-${item.docId}`}>
                    {item.url && item.url !== '#' ? (
                      <a href={item.url} target="_blank" rel="noopener noreferrer" className="result-link">
                        {item.title}
                      </a>
                    ) : (
                      <span>{item.title}</span>
                    )}
                    <span className="score">score: {toFixed2(item.score)}</span>
                  </li>
                ))}
              </ol>
            </article>

            <article className="card">
              <h2>Improved QUAD-WAND Pipeline</h2>
              <div className="perf-metric">
                <span className="metric-label">Score Operations:</span>
                <span className="metric-value">{searchResult.stats.improvedOps}</span>
                <span className="metric-separator">|</span>
                <span className="metric-label">Documents Pruned:</span>
                <span className="metric-value">{searchResult.stats.skipped}</span>
              </div>
              <ol>
                {searchResult.improvedTop.map((item) => (
                  <li key={`improved-${item.docId}`}>
                    {item.url && item.url !== '#' ? (
                      <a href={item.url} target="_blank" rel="noopener noreferrer" className="result-link">
                        {item.title}
                      </a>
                    ) : (
                      <span>{item.title}</span>
                    )}
                    <span className="score">q-score: {item.score}</span>
                  </li>
                ))}
              </ol>
            </article>
          </section>
        </>
      )}
    </main>
  )
}

export default App
