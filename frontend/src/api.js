async function handle(res) {
  if (!res.ok) {
    let detail = res.statusText
    try {
      const j = await res.json()
      detail = j.detail || JSON.stringify(j)
    } catch (_) {}
    throw new Error(detail)
  }
  return res.json()
}

const json = (body) => ({
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
})

export const api = {
  health: () => fetch('/api/health').then(handle),
  list: () => fetch('/api/analyses').then(handle),
  get: (id) => fetch(`/api/analyses/${id}`).then(handle),
  remove: (id) => fetch(`/api/analyses/${id}`, { method: 'DELETE' }).then(handle),
  insights: (id, lang) => fetch(`/api/analyses/${id}/insights?lang=${lang}`).then(handle),
  demo: (kind, seed, params) => fetch('/api/demo', json({ kind, seed, params })).then(handle),
  rerun: (id, params) => fetch(`/api/analyses/${id}/rerun`, json({ params })).then(handle),
  chat: (id, message, history, lang) =>
    fetch(`/api/analyses/${id}/chat`, json({ message, history, lang })).then(handle),
  analyze: (file, params) => {
    const fd = new FormData()
    fd.append('file', file)
    fd.append('params', JSON.stringify(params))
    return fetch('/api/analyze', { method: 'POST', body: fd }).then(handle)
  },
}
