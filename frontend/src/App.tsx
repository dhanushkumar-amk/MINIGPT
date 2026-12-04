import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Activity, ArrowDownToLine, BarChart3, BookOpen, Check, ChevronDown, CircleHelp, Copy, Cpu, Database, ExternalLink, Gauge, Info, Layers3, Menu, MessageSquareText, Play, Plus, RefreshCw, Settings2, ShieldCheck, Square, TerminalSquare, Type, WandSparkles, X } from 'lucide-react'
import { Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Badge, Button, Card, SectionTitle } from './components/ui'
import { formatBytes, formatNumber } from './lib'
import { formatGenerationPrompt, resolvePromptMode, wikipediaTrainingTokens } from './generation'
import type { PromptMode } from './generation'

type Page = 'Playground' | 'Tokenizer' | 'Training & benchmarks' | 'Model information'
type Metric = { prompt_tokens?: number; generated_tokens?: number; retrieved_tokens?: number; elapsed_seconds?: number; tokens_per_second?: number; finish_reason?: string }
type Run = Record<string, any>
type Dashboard = Record<string, any> | null
const nav = [
  { label: 'Playground' as Page, icon: MessageSquareText, group: 'Workspace' },
  { label: 'Tokenizer' as Page, icon: Type, group: 'Workspace' },
  { label: 'Training & benchmarks' as Page, icon: BarChart3, group: 'Insights' },
  { label: 'Model information' as Page, icon: Info, group: 'Insights' },
]

function App() {
  const [page, setPage] = useState<Page>('Playground')
  const [mobileNav, setMobileNav] = useState(false)
  const [model, setModel] = useState<Record<string, any> | null>(null)
  const [dashboard, setDashboard] = useState<Dashboard>(null)
  const [health, setHealth] = useState<'loading' | 'ready' | 'offline'>('loading')
  const [refresh, setRefresh] = useState(0)
  const healthRef = useRef<'loading' | 'ready' | 'offline'>('loading')
  const loadData = useCallback(async () => {
    try {
      const [healthResponse, modelResponse, dashboardResponse] = await Promise.all([
        fetch('/api/health'), fetch('/api/model'), fetch('/api/dashboard/data'),
      ])
      setHealth(healthResponse.ok && (await healthResponse.clone().json()).model_loaded ? 'ready' : 'offline')
      if (modelResponse.ok) setModel(await modelResponse.json())
      if (dashboardResponse.ok) setDashboard(await dashboardResponse.json())
    } catch { setHealth('offline') }
  }, [])
  useEffect(() => { healthRef.current = health }, [health])
  useEffect(() => {
    void loadData()
    const timer = window.setInterval(async () => {
      try {
        const response = await fetch('/api/health')
        const status = response.ok && (await response.json()).model_loaded ? 'ready' : 'offline'
        const wasOffline = healthRef.current !== 'ready'
        healthRef.current = status
        setHealth(status)
        if (status === 'ready' && wasOffline) void loadData()
      } catch {
        healthRef.current = 'offline'
        setHealth('offline')
      }
    }, 4000)
    return () => window.clearInterval(timer)
  }, [loadData, refresh])

  const activePage = page
  return <div className="app-shell min-h-screen bg-[#090e17] text-ink">
    <aside className={`sidebar ${mobileNav ? 'sidebar-open' : ''}`}>
      <div className="flex h-[76px] items-center gap-3 border-b border-line px-6">
        <div className="brand-mark"><Layers3 size={19} strokeWidth={2.3} /></div>
        <div><div className="text-[15px] font-semibold tracking-tight">MiniGPT <span className="text-brand">Studio</span></div><div className="mt-0.5 text-[10px] uppercase tracking-[.18em] text-muted">Model workspace</div></div>
        <button className="ml-auto text-muted md:hidden" onClick={() => setMobileNav(false)}><X size={18}/></button>
      </div>
      <div className="px-3 pt-7">
        {['Workspace', 'Insights'].map(group => <div key={group} className="mb-7">
          <p className="mb-2 px-3 text-[10px] font-semibold uppercase tracking-[.17em] text-[#65738b]">{group}</p>
          <div className="space-y-1">{nav.filter(item => item.group === group).map(item => <button key={item.label} onClick={() => { setPage(item.label); setMobileNav(false) }} className={`nav-item ${activePage === item.label ? 'nav-item-active' : ''}`}><item.icon size={17} strokeWidth={1.8}/><span>{item.label}</span>{activePage === item.label && <span className="ml-auto h-1.5 w-1.5 rounded-full bg-brand"/>}</button>)}</div>
        </div>)}
      </div>
        <div className="sidebar-bottom"><Card className="border-[#29364a] bg-[#111a29] p-3.5"><div className="flex items-center gap-2"><ShieldCheck size={15} className="text-mint"/><span className="text-xs font-medium">Local first</span><Badge tone="green">private</Badge></div><p className="mt-2 text-[11px] leading-relaxed text-muted">Your prompts stay with your MiniGPT server.</p></Card><div className="mt-4 flex items-center justify-between px-1 text-[11px] text-muted"><span>MiniGPT project</span><a href="https://github.com/dhanushkumar-amk/MINIGPT" target="_blank" rel="noreferrer" aria-label="GitHub"><ExternalLink size={15}/></a></div></div>
    </aside>
    {mobileNav && <button className="mobile-scrim" onClick={() => setMobileNav(false)} aria-label="Close navigation"/>}
    <main className="main-area">
      <header className="topbar"><button className="mr-3 text-muted md:hidden" onClick={() => setMobileNav(true)}><Menu size={19}/></button><div className="hidden items-center gap-2 text-xs text-muted sm:flex"><span>Studio</span><span className="text-[#445067]">/</span><span className="text-ink">{page}</span></div><div className="ml-auto flex items-center gap-3"><div className="flex items-center gap-2 rounded-full border border-line bg-[#0d1420] px-3 py-1.5"><span className={`status-dot ${health === 'ready' ? 'status-ready' : health === 'loading' ? 'status-loading' : ''}`}/><span className="text-[11px] text-muted">{health === 'ready' ? 'API connected' : health === 'loading' ? 'Connecting…' : 'API offline'}</span></div><button className="icon-button" title="Refresh data" onClick={() => setRefresh(value => value + 1)}><RefreshCw size={15}/></button><div className="avatar">M</div></div></header>
      <div className="content-wrap">
        {page === 'Playground' && <Playground model={model} online={health === 'ready'} />}
        {page === 'Tokenizer' && <TokenizerPage online={health === 'ready'} />}
        {page === 'Training & benchmarks' && <TrainingPage data={dashboard} />}
        {page === 'Model information' && <ModelPage model={model} data={dashboard} />}
      </div>
      <footer className="footer"><span>MiniGPT Studio <span className="text-[#3c4659]">·</span> educational model workspace</span><span>API <code>/docs</code></span></footer>
    </main>
  </div>
}

function Playground({ model, online }: { model: Record<string, any> | null; online: boolean }) {
  const [prompt, setPrompt] = useState('How do I parse a JSON string in Python?')
  const [temperature, setTemperature] = useState(0)
  const [topP, setTopP] = useState(1)
  const [topK, setTopK] = useState('')
  const [maxTokens, setMaxTokens] = useState(100)
  const [repetition, setRepetition] = useState(1)
  const [output, setOutput] = useState('')
  const [metrics, setMetrics] = useState<Metric | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [copied, setCopied] = useState(false)
  const [seed, setSeed] = useState<number | undefined>()
  const [useTechnical, setUseTechnical] = useState(false)
  const [promptMode, setPromptMode] = useState<PromptMode>('auto')
  const wikipediaTokens = wikipediaTrainingTokens(model)
  const effectivePromptMode = resolvePromptMode(promptMode, model)
  useEffect(() => {
    if (resolvePromptMode('auto', model) === 'completion') {
      setPrompt(current => current === 'How do I parse a JSON string in Python?' ? 'A computer is' : current)
    }
  }, [model?.checkpoint])
  const [retrievalSource, setRetrievalSource] = useState<{ source_id: string; source_title: string; term_coverage: number; source_url?: string; abstained?: boolean } | null>(null)
  const abortRef = useRef<AbortController | null>(null)
  const promptTokens = useMemo(() => model ? Math.ceil(new TextEncoder().encode(prompt).length / 2.48) : 0, [prompt, model])

  const generate = async () => {
    if (!online || busy || !prompt.trim()) return
    setBusy(true); setOutput(''); setError(''); setMetrics(null); setRetrievalSource(null)
    const controller = new AbortController(); abortRef.current = controller
    try {
      const response = await fetch('/api/generate/stream', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, signal: controller.signal,
        body: JSON.stringify({ prompt: formatGenerationPrompt(prompt, promptMode, model, useTechnical && Boolean(model?.technical_retrieval_available)), max_new_tokens: maxTokens, temperature, top_p: topP, top_k: topK ? Number(topK) : null, repetition_penalty: repetition, seed, use_technical_retrieval: useTechnical && Boolean(model?.technical_retrieval_available) }),
      })
      if (!response.ok || !response.body) throw new Error(await errorMessage(response))
      const reader = response.body.getReader(); const decoder = new TextDecoder(); let buffer = ''
      while (true) {
        const { value, done } = await reader.read(); if (done) break
        buffer += decoder.decode(value, { stream: true }); const events = buffer.split('\n\n'); buffer = events.pop() ?? ''
        for (const event of events) {
          const line = event.split('\n').find(part => part.startsWith('data: ')); if (!line) continue
          const data = JSON.parse(line.slice(6))
          if (data.error) throw new Error(data.error.message)
          if (data.retrieval) setRetrievalSource(data.retrieval)
          if (typeof data.text === 'string') setOutput(data.text)
          if (data.done) setMetrics(data.metrics)
        }
      }
    } catch (caught: any) { if (caught.name !== 'AbortError') setError(caught.message || 'Generation failed') }
    finally { setBusy(false); abortRef.current = null }
  }
  const stop = () => abortRef.current?.abort()
  const copy = async () => { await navigator.clipboard.writeText(output); setCopied(true); setTimeout(() => setCopied(false), 1600) }

  return <>
    <SectionTitle eyebrow="Workspace / playground" title="Model playground" description="Explore generation with your MiniGPT checkpoint." action={<div className="flex items-center gap-2"><Badge tone={online ? 'green' : 'yellow'}>{online ? 'Ready to generate' : 'Connect the API'}</Badge><Button variant="outline" className="hidden sm:inline-flex" onClick={() => { setPrompt(''); setOutput(''); setMetrics(null); setRetrievalSource(null) }}><Plus size={15}/> New session</Button></div>} />
    {!online && <Notice message="The API is not connected. Start the FastAPI server to use generation and tokenization." />}
    {model?.checkpoint_metadata?.qa_finetuned && <div className="mb-4 rounded-xl border border-line bg-[#111a29] px-4 py-3 text-xs leading-6 text-muted"><strong className="text-ink">QA-recovery checkpoint{wikipediaTokens > 0 ? `: ${formatNumber(wikipediaTokens / 1_000_000, 0)}M Wikipedia training targets` : ''}.</strong> Use chat mode for questions. This is an experimental model; verify its answers.</div>}
    {wikipediaTokens > 0 && !model?.checkpoint_metadata?.qa_finetuned && <div className="mb-4 rounded-xl border border-line bg-[#111a29] px-4 py-3 text-xs leading-6 text-muted"><strong className="text-ink">Wikipedia checkpoint: {formatNumber(wikipediaTokens / 1_000_000, 0)}M training tokens.</strong> This model continues text and has not recovered reliable question-answering. Catalog lookup is a separate option.</div>}
    <div className="mb-4 flex flex-wrap items-center gap-3 text-xs text-muted"><label htmlFor="prompt-mode">Input format</label><select id="prompt-mode" className="select-field w-auto" value={promptMode} disabled={busy || useTechnical} onChange={event => setPromptMode(event.target.value as PromptMode)}><option value="auto">Auto ({resolvePromptMode('auto', model) === 'completion' ? 'text completion' : 'chat'})</option><option value="completion">Text completion</option><option value="chat">Chat</option></select><span>{useTechnical ? 'Catalog lookup returns an authored answer.' : effectivePromptMode === 'completion' ? 'Enter the beginning of a passage, such as “A computer is”.' : 'Enter a message for the assistant.'}</span></div>
    <div className="grid grid-cols-1 gap-5 xl:grid-cols-[minmax(0,1fr)_310px]">
      <div className="space-y-5"><Card className="overflow-hidden"><div className="flex items-center justify-between border-b border-line px-5 py-4"><div className="flex items-center gap-3"><div className="rounded-xl bg-brand/10 p-2 text-brand"><WandSparkles size={17}/></div><div><div className="text-sm font-semibold">New generation</div><div className="mt-0.5 text-xs text-muted">Prompt and response</div></div></div><div className="flex items-center gap-2"><Badge tone="blue">{model?.name ?? 'Waiting for model'}</Badge><ChevronDown size={14} className="text-muted"/></div></div>
        <div className="p-5"><div className="mb-2 flex items-center justify-between"><label htmlFor="prompt" className="text-xs font-medium text-[#bdc7d8]">Prompt</label><span className="text-[11px] text-muted">~{promptTokens} tokens</span></div><textarea id="prompt" className="input-area min-h-[142px]" value={prompt} onChange={event => setPrompt(event.target.value)} placeholder="Write a prompt…" maxLength={100000}/><div className="mt-3 flex items-center gap-2 text-xs text-muted"><input id="techqa-retrieval" type="checkbox" className="accent-[#8b91ff]" checked={useTechnical} disabled={!model?.technical_retrieval_available} onChange={event => setUseTechnical(event.target.checked)}/><label htmlFor="techqa-retrieval">Use source-backed technical catalog</label>{!model?.technical_retrieval_available && <span>(catalog unavailable)</span>}</div><div className="mt-4 flex flex-wrap items-center justify-between gap-3"><div className="flex items-center gap-2 text-[11px] text-muted"><TerminalSquare size={14}/><span>Streaming response</span><span className="text-[#3d4a60]">·</span><span>Context {model?.max_context_tokens ?? '—'}</span></div><div className="flex gap-2">{busy ? <Button variant="outline" onClick={stop}><Square size={13} fill="currentColor"/> Stop</Button> : <Button onClick={() => void generate()} disabled={!online || !prompt.trim()}><Play size={14} fill="currentColor"/> Generate <span className="ml-1 text-[10px] opacity-70">⌘ ↵</span></Button>}</div></div></div>
        <div className="border-t border-line bg-[#0d1420]/65 p-5"><div className="mb-3 flex items-center justify-between"><div className="flex items-center gap-2 text-xs font-medium text-[#bdc7d8]"><span className={`h-1.5 w-1.5 rounded-full ${busy ? 'animate-pulse bg-mint' : 'bg-[#526078]'}`}/>{busy ? 'Generating' : 'Response'}</div><div className="flex items-center gap-1">{output && <><Button variant="ghost" className="h-8 px-2.5 text-xs" onClick={() => void copy()}>{copied ? <Check size={14}/> : <Copy size={14}/>} {copied ? 'Copied' : 'Copy'}</Button><Button variant="ghost" className="h-8 px-2.5 text-xs" disabled={busy} onClick={() => void generate()}><RefreshCw size={13}/> Regenerate</Button></>}</div></div><div className="response-area min-h-[110px] whitespace-pre-wrap text-sm leading-7">{output || (busy ? <span className="text-muted">Waiting for the first token<span className="cursor-blink">▋</span></span> : <span className="text-[#526078]">Generated text will stream here, one token at a time.</span>)}</div>{retrievalSource && <div className="mt-3 rounded-lg border border-line bg-[#0d1420] p-3 text-xs text-muted"><span className="font-medium text-[#bdc7d8]">{retrievalSource.abstained ? 'No source match' : 'Source-backed answer'}</span><div className="mt-1">{retrievalSource.source_title}</div><div className="mt-1">{retrievalSource.source_url && <a href={retrievalSource.source_url} target="_blank" rel="noreferrer" className="underline">Official documentation</a>}{!retrievalSource.abstained && <span> | {Math.round(retrievalSource.term_coverage * 100)}% query term coverage</span>}</div></div>}{error && <p className="mt-3 rounded-lg border border-rose-400/20 bg-rose-400/[.06] p-3 text-xs text-rose-200">{error}</p>}{metrics && <div className="mt-4 flex flex-wrap gap-x-5 gap-y-2 border-t border-line pt-3 text-[11px] text-muted">{metrics.finish_reason === 'retrieval' ? <span><b className="text-ink">{metrics.retrieved_tokens}</b> retrieved tokens</span> : <span><b className="text-ink">{metrics.generated_tokens}</b> generated tokens</span>}<span><b className="text-ink">{formatNumber(metrics.tokens_per_second)}</b> tok/s</span><span><b className="text-ink">{formatNumber(metrics.elapsed_seconds, 2)}s</b></span><span>finished by <b className="text-ink">{metrics.finish_reason ?? 'length'}</b></span></div>}</div>
      </Card><div className="grid grid-cols-2 gap-3 sm:grid-cols-4"><MiniStat label="Context window" value={formatNumber(model?.max_context_tokens)} icon={<Layers3 size={15}/>} /><MiniStat label="Max generation" value={`${formatNumber(model?.max_generation_tokens)} tokens`} icon={<ArrowDownToLine size={15}/>} /><MiniStat label="Model size" value={model ? `${formatNumber(model.parameters / 1_000_000, 2)}M` : '—'} icon={<Cpu size={15}/>} /><MiniStat label="Device" value={model?.device ?? '—'} icon={<Activity size={15}/>} /></div></div>
      <Card className="h-fit"><div className="flex items-center gap-2 border-b border-line px-4 py-4"><Settings2 size={16} className="text-brand"/><div className="text-sm font-semibold">Generation settings</div></div><div className="space-y-5 p-4"><SliderSetting label="Temperature" value={temperature} min={0} max={2} step={0.05} display={temperature.toFixed(2)} onChange={setTemperature} hint="Controls randomness"/><SliderSetting label="Top P" value={topP} min={0.05} max={1} step={0.01} display={topP.toFixed(2)} onChange={setTopP} hint="Nucleus sampling"/><SliderSetting label="Repetition penalty" value={repetition} min={0.5} max={2} step={0.05} display={repetition.toFixed(2)} onChange={setRepetition} hint="Discourages repeated tokens"/><div><div className="mb-2 flex justify-between text-xs"><label htmlFor="max-tokens" className="text-[#bdc7d8]">Max new tokens</label><span className="text-muted">{maxTokens}</span></div><input id="max-tokens" type="range" min={1} max={Math.min(512, model?.max_generation_tokens ?? 512)} value={maxTokens} onChange={event => setMaxTokens(Number(event.target.value))}/></div><div className="grid grid-cols-2 gap-3"><label className="text-xs text-[#bdc7d8]">Top K<select className="select-field mt-2" value={topK} onChange={event => setTopK(event.target.value)}><option value="">Off</option><option value="20">20</option><option value="40">40</option><option value="80">80</option></select></label><label className="text-xs text-[#bdc7d8]">Seed<input type="number" className="select-field mt-2" placeholder="Random" value={seed ?? ''} onChange={event => setSeed(event.target.value ? Number(event.target.value) : undefined)}/></label></div><div className="rounded-xl border border-line bg-[#0d1420] p-3 text-[11px] leading-relaxed text-muted"><CircleHelp size={13} className="mb-1.5 text-brand"/>Settings apply to the next generation. A fixed seed makes sampling reproducible.</div></div></Card>
    </div>
  </>
}

function SliderSetting({ label, value, min, max, step, display, hint, onChange }: { label: string; value: number; min: number; max: number; step: number; display: string; hint: string; onChange: (value: number) => void }) {
  return <div><div className="mb-2 flex items-center justify-between"><label className="text-xs font-medium text-[#bdc7d8]">{label}</label><span className="rounded-md bg-[#0c1320] px-2 py-1 font-mono text-[11px] text-brand">{display}</span></div><input type="range" min={min} max={max} step={step} value={value} onChange={event => onChange(Number(event.target.value))}/><p className="mt-1.5 text-[10px] text-muted">{hint}</p></div>
}

function TokenizerPage({ online }: { online: boolean }) {
  const [text, setText] = useState('MiniGPT turns text into tokens.'); const [result, setResult] = useState<{ token_ids: number[]; tokens: string[]; token_count: number } | null>(null); const [error, setError] = useState(''); const [loading, setLoading] = useState(false)
  const tokenize = async () => { setLoading(true); setError(''); try { const response = await fetch('/api/tokenize', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text }) }); if (!response.ok) throw new Error(await errorMessage(response)); setResult(await response.json()) } catch (e: any) { setError(e.message) } finally { setLoading(false) } }
  useEffect(() => { if (online) void tokenize() }, [online])
  const colors = ['token-purple','token-blue','token-green','token-orange','token-pink']
  return <><SectionTitle eyebrow="Insights / tokenizer" title="Tokenizer visualizer" description="Inspect how the byte-level BPE tokenizer splits a sample into vocabulary IDs." action={result && <Badge tone="blue">{result.token_count} tokens</Badge>}/>{!online && <Notice message="Connect the API to inspect token IDs. The vocabulary is served by the loaded model."/>}<div className="grid gap-5 xl:grid-cols-[.85fr_1.15fr]"><Card className="p-5"><div className="mb-3 flex items-center justify-between"><h2 className="text-sm font-semibold">Input text</h2><span className="text-[11px] text-muted">{text.length.toLocaleString()} characters</span></div><textarea className="input-area min-h-[210px]" value={text} onChange={e => setText(e.target.value)} maxLength={100000}/><div className="mt-4 flex items-center justify-between"><span className="text-[11px] text-muted">UTF-8 text · max 100,000 chars</span><Button disabled={!online || loading || !text.trim()} onClick={() => void tokenize()}><Type size={14}/>{loading ? 'Encoding…' : 'Tokenize text'}</Button></div>{error && <p className="mt-3 text-xs text-rose-300">{error}</p>}</Card><Card className="p-5"><div className="mb-4 flex items-center justify-between"><div><h2 className="text-sm font-semibold">Token boundaries</h2><p className="mt-1 text-xs text-muted">Each colored segment represents one token.</p></div><div className="flex items-center gap-2"><span className="h-2 w-2 rounded-full bg-brand"/><span className="text-[10px] text-muted">BPE piece</span></div></div><div className="token-cloud min-h-[160px]">{result ? result.tokens.map((token, index) => <span key={`${index}-${result.token_ids[index]}`} className={`token-piece ${colors[index % colors.length]}`} title={`Token ${index + 1} · ID ${result.token_ids[index]}`}><span className="token-id">{result.token_ids[index]}</span><span>{token.replaceAll(' ', '␠').replaceAll('\n', '↵')}</span></span>) : <p className="p-4 text-sm text-muted">Token pieces will appear here.</p>}</div>{result && <div className="mt-5 overflow-hidden rounded-xl border border-line"><div className="grid grid-cols-[70px_1fr_1fr] bg-[#0d1420] px-3 py-2 text-[10px] font-semibold uppercase tracking-wider text-muted"><span>Index</span><span>Piece</span><span>Token ID</span></div><div className="max-h-[270px] overflow-auto">{result.tokens.map((token,index) => <div key={index} className="grid grid-cols-[70px_1fr_1fr] border-t border-line/70 px-3 py-2.5 font-mono text-xs"><span className="text-muted">{String(index + 1).padStart(2,'0')}</span><span className="truncate text-ink">{JSON.stringify(token)}</span><span className="text-brand">{result.token_ids[index]}</span></div>)}</div></div>}</Card></div></>
}

function TrainingPage({ data }: { data: Dashboard }) {
  const runs: Run[] = data?.runs?.runs ?? []
  const values = useMemo(() => runs.map((run, index) => ({ name: run.model ?? run.experiment_id?.slice(-6) ?? `Run ${index + 1}`, train: number(run.training_loss), validation: number(run.validation_loss), speed: number(run.tokens_per_second), memory: number(run.peak_gpu_memory_mb) })), [runs])
  const benchmark = data?.benchmarks ?? {}; const lm = data?.language_model ?? {}; const quality = data?.quality ?? {}
  return <><SectionTitle eyebrow="Insights / reports" title="Training & benchmarks" description="Saved evaluation reports and tracked experiment runs." action={<Badge tone={runs.length ? 'green' : 'yellow'}>{runs.length} tracked runs</Badge>}/>{!data && <Notice message="Could not load evaluation reports. Start the API server to read local result files."/>}<div className="grid grid-cols-2 gap-3 xl:grid-cols-4"><MetricCard label="Runs compared" value={formatNumber(data?.runs?.runs_compared)} icon={<Layers3/>} foot="Pretraining, SFT & LoRA"/><MetricCard label="Best validation loss" value={bestValue(runs,'validation_loss')} icon={<Gauge/>} foot="Among tracked runs"/><MetricCard label="Peak throughput" value={`${bestValue(runs,'tokens_per_second')} tok/s`} icon={<Activity/>} foot="Recorded training speed"/><MetricCard label="Evaluation splits" value={String(Object.keys(lm?.results ?? {}).length)} icon={<Database/>} foot="Language model metrics"/></div><div className="mt-5 grid gap-5 xl:grid-cols-[1.4fr_.8fr]"><Card className="p-5"><div className="mb-5 flex items-center justify-between"><div><h2 className="text-sm font-semibold">Loss by run</h2><p className="mt-1 text-xs text-muted">Recorded training and validation metrics</p></div><Badge tone="blue">{values.length} records</Badge></div><div className="h-[270px]">{values.length ? <ResponsiveContainer width="100%" height="100%"><AreaChart data={values} margin={{top:4,right:6,left:-18,bottom:0}}><defs><linearGradient id="trainFill" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor="#8b9bff" stopOpacity={.22}/><stop offset="100%" stopColor="#8b9bff" stopOpacity={0}/></linearGradient><linearGradient id="valFill" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor="#68e0c1" stopOpacity={.2}/><stop offset="100%" stopColor="#68e0c1" stopOpacity={0}/></linearGradient></defs><CartesianGrid stroke="#253044" strokeDasharray="3 5" vertical={false}/><XAxis dataKey="name" tick={{fill:'#7e8aa0',fontSize:10}} axisLine={false} tickLine={false}/><YAxis tick={{fill:'#7e8aa0',fontSize:10}} axisLine={false} tickLine={false}/><Tooltip contentStyle={{background:'#111927',border:'1px solid #263246',borderRadius:12,fontSize:12}}/><Area type="monotone" dataKey="train" name="Train loss" stroke="#8b9bff" fill="url(#trainFill)" strokeWidth={2}/><Area type="monotone" dataKey="validation" name="Validation loss" stroke="#68e0c1" fill="url(#valFill)" strokeWidth={2}/></AreaChart></ResponsiveContainer> : <EmptyState title="No run metrics" body="Tracked run manifests will show loss curves here."/>}</div><div className="mt-4 flex gap-4 text-[11px] text-muted"><span className="flex items-center gap-2"><i className="legend-dot bg-brand"/>Train loss</span><span className="flex items-center gap-2"><i className="legend-dot bg-mint"/>Validation loss</span></div></Card><Card className="p-5"><h2 className="text-sm font-semibold">Benchmark snapshot</h2><p className="mt-1 text-xs text-muted">From saved performance report</p><div className="mt-4 space-y-1">{benchmarkMetrics(benchmark).map(item => <div key={item.label} className="flex items-center justify-between border-b border-line/70 py-3 last:border-0"><span className="text-xs text-muted">{item.label}</span><span className="font-mono text-xs text-ink">{String(item.value)}</span></div>)}</div><div className="mt-4 rounded-xl border border-brand/15 bg-brand/[.06] p-3 text-[11px] leading-relaxed text-muted">{String(quality?.note ?? 'Benchmark timings depend on hardware, model size, and generation settings.')}</div></Card></div><Card className="mt-5 overflow-hidden"><div className="flex items-center justify-between border-b border-line p-5"><div><h2 className="text-sm font-semibold">Experiment runs</h2><p className="mt-1 text-xs text-muted">Compare recorded runs and their speed and loss.</p></div><Button variant="outline" onClick={() => downloadJson(data?.runs, 'minigpt-runs.json')}><ArrowDownToLine size={14}/> Export JSON</Button></div><div className="overflow-x-auto"><table className="data-table"><thead><tr><th>Experiment</th><th>Model</th><th>Type</th><th>Train loss</th><th>Val. loss</th><th>Speed</th><th>Memory</th></tr></thead><tbody>{runs.map((run,index) => <tr key={run.experiment_id ?? index}><td><code className="text-brand">{String(run.experiment_id ?? `legacy-${index}`).slice(0,22)}</code></td><td className="font-medium text-ink">{run.model ?? '—'}</td><td><Badge tone={run.fine_tuning_method ? 'blue':'neutral'}>{run.fine_tuning_method ?? run.run_type ?? 'run'}</Badge></td><td>{formatNumber(run.training_loss)}</td><td>{formatNumber(run.validation_loss)}</td><td>{formatNumber(run.tokens_per_second)} tok/s</td><td>{run.peak_gpu_memory_mb == null ? '—' : `${formatNumber(run.peak_gpu_memory_mb)} MB`}</td></tr>)}</tbody></table>{!runs.length && <EmptyState title="No experiment report found" body="Create tracked training runs to populate this table."/>}</div></Card></>
}

function ModelPage({ model, data }: { model: Record<string, any> | null; data: Dashboard }) {
  const config = model?.config ?? data?.runs?.runs?.[0]?.model_config ?? {}; const tokenizer = data?.tokenizer ?? {}; const quality = data?.quality ?? {}
  return <><SectionTitle eyebrow="Insights / model" title="Model information" description="Architecture, runtime settings, data provenance, and current limitations." action={<Badge tone={model ? 'green':'yellow'}>{model?.name ?? 'Model unavailable'}</Badge>}/>{!model && <Notice message="Model details appear when the API has loaded a checkpoint."/>}<div className="grid gap-5 xl:grid-cols-[1.15fr_.85fr]"><Card className="p-5"><div className="flex items-start justify-between"><div><p className="text-[10px] uppercase tracking-[.15em] text-muted">Architecture</p><h2 className="mt-2 text-xl font-semibold">{model?.name ?? config.name ?? 'MiniGPT'}</h2><p className="mt-1 text-xs text-muted">Decoder-only Transformer · PyTorch</p></div><div className="rounded-xl bg-brand/10 p-3 text-brand"><Cpu size={20}/></div></div><div className="mt-6 grid grid-cols-2 gap-3 sm:grid-cols-3">{[['Parameters', model ? `${formatNumber(model.parameters / 1e6,2)}M` : '—'],['Context', `${formatNumber(model?.context_length ?? config.context_length)} tokens`],['Vocabulary', formatNumber(config.vocab_size ?? tokenizer.vocabulary_size)],['Layers', formatNumber(config.num_layers)],['Hidden size', formatNumber(config.hidden_size)],['Heads', formatNumber(config.num_heads)]].map(([label,value]) => <div key={label} className="rounded-xl border border-line bg-[#0d1420] p-3"><p className="text-[10px] text-muted">{label}</p><p className="mt-1.5 text-sm font-semibold">{value}</p></div>)}</div><h3 className="mb-3 mt-6 text-xs font-semibold uppercase tracking-[.12em] text-muted">Model configuration</h3><div className="overflow-hidden rounded-xl border border-line">{Object.entries(config).map(([key,value]) => <div key={key} className="flex items-center justify-between gap-3 border-b border-line/70 px-3.5 py-2.5 last:border-0"><code className="text-[11px] text-muted">{key}</code><span className="text-right font-mono text-[11px] text-ink">{String(value)}</span></div>)}</div></Card><div className="space-y-5"><Card className="p-5"><h2 className="text-sm font-semibold">Runtime & data</h2><div className="mt-4 space-y-3 text-xs">{[['Device',model?.device ?? 'Not connected'],['Checkpoint',model?.checkpoint?.split(/[\\/]/).slice(-2).join('/') ?? 'Not loaded'],['Training data','TinyStories'],['Tokenizer',tokenizer?.tokenizer_settings?.type ?? 'byte-level BPE'],['Vocabulary size',formatNumber(tokenizer?.vocabulary_size ?? config.vocab_size)]].map(([label,value]) => <div key={label} className="flex justify-between gap-4"><span className="text-muted">{label}</span><span className="truncate text-right text-ink">{value}</span></div>)}</div></Card><Card className="p-5"><div className="flex items-center gap-2"><ShieldCheck size={16} className="text-mint"/><h2 className="text-sm font-semibold">Known limitations</h2></div><ul className="mt-4 space-y-3 text-xs leading-relaxed text-muted"><li className="flex gap-2"><span className="mt-1.5 h-1 w-1 shrink-0 rounded-full bg-brand"/>Educational model trained on TinyStories and project instruction examples.</li><li className="flex gap-2"><span className="mt-1.5 h-1 w-1 shrink-0 rounded-full bg-brand"/>Short debug and comparison runs are not converged quality evaluations.</li><li className="flex gap-2"><span className="mt-1.5 h-1 w-1 shrink-0 rounded-full bg-brand"/>Outputs may be incorrect, repetitive, or unrelated to the prompt.</li><li className="flex gap-2"><span className="mt-1.5 h-1 w-1 shrink-0 rounded-full bg-brand"/>{String(quality?.note ?? 'Evaluation notes are available in the saved reports.')}</li></ul></Card><Card className="flex items-start gap-3 p-4"><BookOpen size={17} className="mt-0.5 shrink-0 text-brand"/><div><h2 className="text-xs font-semibold">Project documentation</h2><p className="mt-1 text-[11px] leading-relaxed text-muted">Model architecture, training process, data sources, and experiment settings are documented in this repository.</p></div></Card></div></div></>
}

function MiniStat({ label, value, icon }: { label: string; value: string; icon: React.ReactNode }) { return <Card className="p-3.5"><div className="flex items-center justify-between text-muted"><span className="text-[10px]">{label}</span><span className="text-brand">{icon}</span></div><div className="mt-2 truncate text-sm font-semibold">{value}</div></Card> }
function MetricCard({ label, value, icon, foot }: { label: string; value: string; icon: React.ReactNode; foot: string }) { return <Card className="p-4"><div className="flex items-center justify-between"><span className="text-[11px] text-muted">{label}</span><span className="text-brand">{icon}</span></div><p className="mt-3 text-xl font-semibold tracking-tight">{value}</p><p className="mt-1 text-[10px] text-muted">{foot}</p></Card> }
function Notice({ message }: { message: string }) { return <div className="mb-5 flex items-center gap-2 rounded-xl border border-amber-300/20 bg-amber-300/[.06] px-4 py-3 text-xs text-amber-100"><Info size={15}/>{message}</div> }
function EmptyState({ title, body }: { title: string; body: string }) { return <div className="flex min-h-[180px] flex-col items-center justify-center px-5 text-center"><div className="mb-3 rounded-xl bg-white/[.04] p-3 text-muted"><BarChart3 size={18}/></div><p className="text-sm font-medium">{title}</p><p className="mt-1 max-w-sm text-xs leading-relaxed text-muted">{body}</p></div> }
function number(value: unknown) { return typeof value === 'number' && Number.isFinite(value) ? value : 0 }
function bestValue(runs: Run[], key: string) { const nums = runs.map(run => Number(run[key])).filter(value => Number.isFinite(value)); return nums.length ? formatNumber(key === 'validation_loss' ? Math.min(...nums) : Math.max(...nums)) : '—' }
function benchmarkMetrics(report: Record<string,any>) { const rows: Array<[string,unknown]> = []; const add = (key:string,value:unknown) => rows.push([key.replaceAll('_',' '), typeof value === 'number' ? `${formatNumber(value)}${key.toLowerCase().includes('memory') ? ' MB' : key.toLowerCase().includes('second') ? ' s' : key.toLowerCase().includes('token') ? ' tok/s' : ''}` : String(value ?? '—')]); function walk(obj: any, depth=0) { if (!obj || typeof obj !== 'object' || depth > 2) return; for (const [key,value] of Object.entries(obj)) { if (typeof value === 'number') add(key,value); else if (value && typeof value === 'object') walk(value,depth+1) } } walk(report); return rows.slice(0,5).map(([label,value])=>({label,value})) }
function downloadJson(data: unknown, filename: string) { const link = document.createElement('a'); link.href = URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'})); link.download = filename; link.click(); URL.revokeObjectURL(link.href) }
async function errorMessage(response: Response) { try { const data = await response.json(); return data.error?.message ?? data.detail?.message ?? data.detail ?? `Request failed (${response.status})` } catch { return `Request failed (${response.status})` } }

export default App
