import { useEffect, useRef, useState } from 'react'
import { api } from '../api.js'

export default function Copilot({ analysis, t, lang, health }) {
  const [msgs, setMsgs] = useState([])
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState(false)
  const bodyRef = useRef(null)

  useEffect(() => { setMsgs([]) }, [analysis.id])
  useEffect(() => {
    if ((msgs.length || busy) && bodyRef.current) bodyRef.current.scrollTop = bodyRef.current.scrollHeight
  }, [msgs, busy])

  const send = async (text) => {
    const q = (text ?? input).trim()
    if (!q || busy) return
    setInput('')
    const history = msgs.map((m) => ({ role: m.role, content: m.content }))
    setMsgs((m) => [...m, { role: 'user', content: q }])
    setBusy(true)
    try {
      const r = await api.chat(analysis.id, q, history, lang)
      setMsgs((m) => [...m, { role: 'assistant', content: r.answer, engine: r.engine }])
    } catch (e) {
      setMsgs((m) => [...m, { role: 'assistant', content: `⚠ ${e.message}`, engine: 'error' }])
    } finally {
      setBusy(false)
    }
  }

  const chips = [t('sug1'), t('sug2'), t('sug3'), t('sug4')]
  return (
    <div className="card copilot">
      <div className="head">
        <b>✨ {t('copilot')}</b>
        <span className={`badge ${health?.claude ? 'on' : ''}`}>{health?.claude ? t('claudeOn') : t('claudeOff')}</span>
      </div>
      <div className="body" ref={bodyRef}>
        <div className="section-title">{t('insights')}</div>
        {analysis.insights.map((i, idx) => (
          <div key={idx} className={`insight ${i.level}`}><b>{i.title}</b>{i.text}</div>
        ))}
        {msgs.map((m, i) => (
          <div key={i} className={`msg ${m.role}`}>
            {m.content}
            {m.engine && <small>{m.engine}</small>}
          </div>
        ))}
        {busy && <div className="msg assistant">{t('thinking')}</div>}
      </div>
      <div className="chips">
        {chips.map((c) => <button key={c} className="chip" onClick={() => send(c)}>{c}</button>)}
      </div>
      <div className="ask">
        <input value={input} placeholder={t('askPlaceholder')} onChange={(e) => setInput(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && send()} />
        <button className="btn primary" onClick={() => send()} disabled={busy}>{t('send')}</button>
      </div>
    </div>
  )
}
