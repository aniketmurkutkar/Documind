const SESSION_API_BASE = 'documind_api_base_url'

export function getSessionApiBase(): string {
  try {
    return sessionStorage.getItem(SESSION_API_BASE)?.trim() ?? ''
  } catch {
    return ''
  }
}

export function setSessionApiBase(url: string): void {
  try {
    const t = url.trim()
    if (!t) sessionStorage.removeItem(SESSION_API_BASE)
    else sessionStorage.setItem(SESSION_API_BASE, t.replace(/\/$/, ''))
  } catch {
    /* ignore */
  }
}

/** Absolute or empty; no trailing slash. */
export function resolveApiRoot(): string {
  const env = import.meta.env.VITE_API_URL?.trim()
  if (env) return env.replace(/\/$/, '')
  const session = getSessionApiBase()
  if (session) return session.replace(/\/$/, '')
  if (import.meta.env.DEV) return ''
  return ''
}

/** Path like `/health` → full URL or `/api/health` in dev behind proxy. */
export function apiUrl(path: string): string {
  const p = path.startsWith('/') ? path : `/${path}`
  const root = resolveApiRoot()
  if (root) return `${root}${p}`
  if (import.meta.env.DEV) return `/api${p}`
  return p
}

export type IngestPdfResult = {
  documents_ingested: number
  chunks_created: number
  total_chunks_indexed: number
  file_name: string
  page_count: number
  tables_extracted: number
  images_embedded: number
  ocr_page_count: number
  image_ocr_count: number
}

export type RetrievedChunk = {
  chunk_id: string
  doc_id: string
  score: number
  text: string
  metadata: Record<string, unknown>
  /** 1-based number the answer cites this chunk by, as [n]. */
  citation: number
  /** Original filename when known, else doc_id. */
  doc_name: string
  page: number | null
}

export type QueryResult = {
  answer: string
  cached: boolean
  route: string
  /** Model that produced the answer; null for retrieve-only or fallback text. */
  model?: string | null
  retrieved_context: RetrievedChunk[]
  /** Per-stage latency in milliseconds; generate_ms is null when generation was skipped. */
  timings?: QueryTimings
}

export type QueryTimings = {
  embed_ms: number
  retrieve_ms: number
  generate_ms: number | null
  total_ms: number
}

export type IndexedDocumentInfo = {
  doc_id: string
  chunk_count: number
  file_name: string | null
  source: string | null
}

export type IndexDocumentsResponse = {
  total_chunks: number
  documents: IndexedDocumentInfo[]
}

export async function fetchHealth(): Promise<{ status: string; indexed_vectors: number }> {
  const res = await fetch(apiUrl('/health'))
  if (!res.ok) throw new Error(`Health check failed (${res.status})`)
  return res.json()
}

export async function fetchIndexDocuments(): Promise<IndexDocumentsResponse> {
  const res = await fetch(apiUrl('/index/documents'))
  if (!res.ok) throw new Error(`Index list failed (${res.status})`)
  return res.json()
}

export async function clearIndex(): Promise<{ status: string; indexed_vectors: number }> {
  const res = await fetch(apiUrl('/index/clear'), { method: 'POST' })
  const text = await res.text()
  if (!res.ok) {
    let detail = text
    try {
      detail = JSON.parse(text).detail ?? text
    } catch {
      /* keep */
    }
    throw new Error(typeof detail === 'string' ? detail : JSON.stringify(detail))
  }
  return JSON.parse(text) as { status: string; indexed_vectors: number }
}

export async function ingestPdf(file: File, docId?: string): Promise<IngestPdfResult> {
  const fd = new FormData()
  fd.append('file', file)
  if (docId?.trim()) fd.append('doc_id', docId.trim())
  let res: Response
  try {
    res = await fetch(apiUrl('/ingest/pdf'), { method: 'POST', body: fd })
  } catch {
    throw new Error(`Could not reach the API to upload ${file.name}. Check the API URL and try again.`)
  }
  const text = await res.text()
  if (!res.ok) {
    let detail: unknown
    try {
      detail = JSON.parse(text).detail
    } catch {
      /* not JSON, e.g. an HTML error page from a proxy */
    }
    if (typeof detail === 'string') throw new Error(detail)
    if (detail) throw new Error(JSON.stringify(detail))
    if (res.status === 413) throw new Error(`${file.name} is too large for the server to accept.`)
    throw new Error(`Uploading ${file.name} failed (HTTP ${res.status}).`)
  }
  return JSON.parse(text) as IngestPdfResult
}

export async function postQuery(
  body: {
    query: string
    top_k?: number
    use_generation: boolean
    llm_base_url?: string | null
    llm_model?: string | null
    llm_route?: string | null
  },
  llmApiKey?: string | null,
): Promise<QueryResult> {
  const headers: Record<string, string> = { 'Content-Type': 'application/json' }
  if (llmApiKey?.trim()) headers['X-LLM-Api-Key'] = llmApiKey.trim()
  const res = await fetch(apiUrl('/query'), {
    method: 'POST',
    headers,
    body: JSON.stringify(body),
  })
  const text = await res.text()
  if (!res.ok) {
    let detail = text
    try {
      detail = JSON.parse(text).detail ?? text
    } catch {
      /* keep */
    }
    throw new Error(typeof detail === 'string' ? detail : JSON.stringify(detail))
  }
  return JSON.parse(text) as QueryResult
}

export type QueryStreamMeta = Omit<QueryResult, 'answer'>

/**
 * POST /query/stream: `onMeta` fires once with route, model and retrieved
 * chunks, then `onDelta` for each piece of answer text as it is generated.
 * Resolves when the stream ends.
 */
export async function streamQuery(
  body: Parameters<typeof postQuery>[0],
  llmApiKey: string | null | undefined,
  handlers: { onMeta: (meta: QueryStreamMeta) => void; onDelta: (text: string) => void },
): Promise<void> {
  const headers: Record<string, string> = { 'Content-Type': 'application/json' }
  if (llmApiKey?.trim()) headers['X-LLM-Api-Key'] = llmApiKey.trim()
  const res = await fetch(apiUrl('/query/stream'), {
    method: 'POST',
    headers,
    body: JSON.stringify(body),
  })
  if (!res.ok || !res.body) {
    const text = await res.text()
    let detail: unknown = text
    try {
      detail = JSON.parse(text).detail ?? text
    } catch {
      /* keep */
    }
    throw new Error(typeof detail === 'string' ? detail : JSON.stringify(detail))
  }

  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader()
  let buffer = ''
  for (;;) {
    const { value, done } = await reader.read()
    if (value) buffer += value.replace(/\r\n/g, '\n')
    let end: number
    while ((end = buffer.indexOf('\n\n')) !== -1) {
      const frame = buffer.slice(0, end)
      buffer = buffer.slice(end + 2)
      let event = 'message'
      let data = ''
      for (const line of frame.split('\n')) {
        if (line.startsWith('event:')) event = line.slice(6).trim()
        else if (line.startsWith('data:')) data += line.slice(5).trim()
      }
      if (event === 'meta') handlers.onMeta(JSON.parse(data) as QueryStreamMeta)
      else if (event === 'delta') handlers.onDelta((JSON.parse(data) as { text: string }).text)
      else if (event === 'done') return
    }
    if (done) return
  }
}
