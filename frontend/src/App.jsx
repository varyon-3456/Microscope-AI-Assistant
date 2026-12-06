import { useCallback, useEffect, useState } from 'react'
import { api } from './api.js'
import { tr } from './i18n.js'
import Sidebar from './components/Sidebar.jsx'
import Viewer from './components/Viewer.jsx'
import Copilot from './components/Copilot.jsx'
import Compare from './components/Compare.jsx'
import { AnomalyList, FFTCard, Histogram, MetricCards, ObjectsTable, QualityCard } from './components/Panels.jsx'

const DEFAULT_PARAMS = {
  method: 'classical', threshold: 'otsu', polarity: 'auto', min_area: 40, smooth: 1.2,
  split_touching: true, split_sensitivity: 0.25, flatten_background: true,
  nm_per_px: '', anomaly_sensitivity: 1, anomaly_threshold: 3.5,
}

function cleanParams(p, lang) {
  const nm = p.nm_per_px === '' || p.nm_per_px == null ? null : Number(p.nm_per_px)
  return { ...p, nm_per_px: nm && nm > 0 ? nm : null, lang }
}

export default function App() {
  const [lang, setLang] = useState('es')
  const t = tr(lang)
  const [health, setHealth] = useState(null)
  const [history, setHistory] = useState([])
  const [analysis, setAnalysis] = useState(null)
  const [params, setParams] = useState(DEFAULT_PARAMS)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [tab, setTab] = useState('work')
  const [selectedId, setSelectedId] = useState(null)

  const refresh = useCallback(() => api.list().then(setHistory).catch(() => {}), [])
  useEffect(() => { api.health().then(setHealth).catch(() => setError('Backend no disponible en :8000')); refresh() }, [refresh])

  const show = (a) => {
    setAnalysis(a)
    setSelectedId(null)
    setTab('work')
    setParams((cur) => ({
      ...cur,
      ...Object.fromEntries(Object.keys(DEFAULT_PARAMS).filter((k) => a.params[k] !== undefined && a.params[k] !== null).map((k) => [k, a.params[k]])),
      nm_per_px: a.params.nm_per_px ?? '',
    }))
    refresh()
  }

  const run = async (fn) => {
    setBusy(true)
    setError('')
    try { show(await fn()) } catch (e) { setError(e.message) } finally { setBusy(false) }
  }

  const onFile = (f) => run(() => api.analyze(f, cleanParams(params, lang)))
  const onDemo = (kind, seed) => run(() => api.demo(kind, seed, { lang, method: params.method }))
  const onApply = () => analysis && run(() => api.rerun(analysis.id, cleanParams(params, lang)))
  const onPick = async (id) => {
    setBusy(true)
    try { show(await api.get(id)) } catch (e) { setError(e.message) } finally { setBusy(false) }
  }
  const onDelete = async (id) => {
    if (!window.confirm(t('deleteConfirm'))) return
    await api.remove(id).catch(() => {})
    if (analysis?.id === id) setAnalysis(null)
    refresh()
  }

  // refrescar los textos del copiloto al cambiar de idioma
  useEffect(() => {
    if (!analysis) return
    api.insights(analysis.id, lang).then((ins) => setAnalysis((a) => (a ? { ...a, insights: ins } : a))).catch(() => {})
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [lang])

  return (
    <div className="app">
      <Sidebar
        t={t} health={health} params={params} setParams={setParams}
        onFile={onFile} onDemo={onDemo} onApply={onApply} hasAnalysis={!!analysis}
        history={history} currentId={analysis?.id} onPick={onPick} onDelete={onDelete} busy={busy}
      />
      <main className="main">
        <div className="topbar">
          <div className="tabs">
            <button className={`tab ${tab === 'work' ? 'active' : ''}`} onClick={() => setTab('work')}>{t('workspace')}</button>
            <button className={`tab ${tab === 'cmp' ? 'active' : ''}`} onClick={() => setTab('cmp')}>{t('compare')}</button>
          </div>
          <div className="row">
            {analysis && tab === 'work' && (
              <>
                <a className="btn small" href={`/api/analyses/${analysis.id}/objects.csv`}>⬇ {t('exportCsv')}</a>
                <a className="btn small" href={`/api/analyses/${analysis.id}/report.html?lang=${lang}`}>⬇ {t('exportReport')}</a>
              </>
            )}
            <div className="seg">
              <button className={lang === 'es' ? 'active' : ''} onClick={() => setLang('es')}>ES</button>
              <button className={lang === 'en' ? 'active' : ''} onClick={() => setLang('en')}>EN</button>
            </div>
          </div>
        </div>

        {error && <div className="err">⚠ {error}</div>}

        {tab === 'cmp' && <Compare history={history} t={t} />}

        {tab === 'work' && !analysis && (
          <div className="hero">
            <svg width="86" height="86" viewBox="0 0 64 64">
              <defs><linearGradient id="hl" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stopColor="#22d3ee" /><stop offset="1" stopColor="#f472b6" /></linearGradient></defs>
              <circle cx="32" cy="30" r="18" fill="none" stroke="url(#hl)" strokeWidth="3" />
              <circle cx="32" cy="30" r="9" fill="none" stroke="url(#hl)" strokeWidth="2" strokeDasharray="4 3" />
              <circle cx="32" cy="30" r="3" fill="#f472b6" />
              <path d="M32 48v8M20 56h24" stroke="url(#hl)" strokeWidth="3" strokeLinecap="round" />
            </svg>
            <h2>{t('heroTitle')}</h2>
            <p>{t('heroText')}</p>
            <div className="cta">
              {['nanoparticles', 'cells', 'lattice'].map((k, i) => (
                <button key={k} className="btn" disabled={busy} onClick={() => onDemo(k, i + 1)}>🔬 {t(k)}</button>
              ))}
            </div>
            {busy && <div className="scan global-scan">{t('analyzing')}</div>}
          </div>
        )}

        {tab === 'work' && analysis && (
          <>
            <MetricCards a={analysis} t={t} />
            <div className="work">
              <Viewer analysis={analysis} t={t} selectedId={selectedId} onSelect={setSelectedId} busy={busy} />
              <Copilot analysis={analysis} t={t} lang={lang} health={health} />
            </div>
            <div className="grid3">
              <Histogram a={analysis} t={t} />
              <QualityCard a={analysis} t={t} />
              <FFTCard a={analysis} t={t} />
            </div>
            <div className="grid2">
              <AnomalyList a={analysis} t={t} lang={lang} onSelect={setSelectedId} />
              <ObjectsTable a={analysis} t={t} selectedId={selectedId} onSelect={setSelectedId} />
            </div>
          </>
        )}
      </main>
    </div>
  )
}
