// Small form controls shared by the panels.

import { useEffect, useState, type ReactNode } from 'react'

export function Num({ value, onChange, step = 0.01, min, max, digits = 3, className = '', disabled = false, title }: { value: number | null; onChange: (v: number) => void; step?: number; min?: number; max?: number; digits?: number; className?: string; disabled?: boolean; title?: string }) {
  const fmt = (v: number | null) => (v == null ? '' : String(Number(v.toFixed(digits))))
  const [text, setText] = useState(fmt(value))
  const [focus, setFocus] = useState(false)
  useEffect(() => {
    if (!focus) setText(fmt(value))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [value, focus])
  const commit = (raw: string) => {
    let v = Number(raw)
    if (raw.trim() === '' || !Number.isFinite(v)) {
      setText(fmt(value))
      return
    }
    if (min != null) v = Math.max(min, v)
    if (max != null) v = Math.min(max, v)
    if (v !== value) onChange(v)
    setText(fmt(v))
  }
  return (
    <input
      type="number"
      title={title}
      disabled={disabled}
      className={`w-full rounded bg-slate-800/80 px-1.5 py-0.5 text-right text-[11px] tabular-nums text-slate-100 outline-none ring-1 ring-slate-700 focus:ring-sky-400 disabled:opacity-40 ${className}`}
      value={text}
      step={step}
      min={min}
      max={max}
      onFocus={() => setFocus(true)}
      onChange={(e) => {
        setText(e.target.value)
        // spinner arrows and wheel change the value without a blur: commit those at once
        if ((e.nativeEvent as InputEvent).inputType === undefined || (e.nativeEvent as InputEvent).inputType === 'insertReplacementText') commit(e.target.value)
      }}
      onBlur={(e) => {
        setFocus(false)
        commit(e.target.value)
      }}
      onKeyDown={(e) => {
        if (e.key === 'Enter') commit((e.target as HTMLInputElement).value)
        e.stopPropagation()
      }}
    />
  )
}

export function Txt({ value, onChange, className = '', placeholder }: { value: string; onChange: (v: string) => void; className?: string; placeholder?: string }) {
  const [text, setText] = useState(value)
  useEffect(() => setText(value), [value])
  return (
    <input
      className={`w-full rounded bg-slate-800/80 px-1.5 py-0.5 text-[11px] text-slate-100 outline-none ring-1 ring-slate-700 focus:ring-sky-400 ${className}`}
      value={text}
      placeholder={placeholder}
      onChange={(e) => setText(e.target.value)}
      onBlur={() => text !== value && onChange(text)}
      onKeyDown={(e) => {
        if (e.key === 'Enter') (e.target as HTMLInputElement).blur()
        e.stopPropagation()
      }}
    />
  )
}

export function Sel<T extends string | number>({ value, options, onChange, className = '', labels }: { value: T; options: readonly T[]; onChange: (v: T) => void; className?: string; labels?: Partial<Record<string, string>> }) {
  return (
    <select
      className={`w-full rounded bg-slate-800/80 px-1 py-0.5 text-[11px] text-slate-100 outline-none ring-1 ring-slate-700 focus:ring-sky-400 ${className}`}
      value={String(value)}
      onChange={(e) => onChange((typeof value === 'number' ? Number(e.target.value) : e.target.value) as T)}
    >
      {options.map((o) => (
        <option key={String(o)} value={String(o)}>
          {labels?.[String(o)] ?? String(o)}
        </option>
      ))}
    </select>
  )
}

export function Chk({ value, onChange, label, title }: { value: boolean; onChange: (v: boolean) => void; label?: string; title?: string }) {
  return (
    <label className="flex cursor-pointer items-center gap-1.5 text-[11px] text-slate-300" title={title}>
      <input type="checkbox" className="accent-sky-400" checked={value} onChange={(e) => onChange(e.target.checked)} />
      {label}
    </label>
  )
}

export function Row({ label, children, title }: { label: string; children: ReactNode; title?: string }) {
  return (
    <div className="grid grid-cols-[92px_1fr] items-center gap-2 py-0.5" title={title}>
      <span className="truncate text-[11px] text-slate-400">{label}</span>
      <div className="flex min-w-0 items-center gap-1">{children}</div>
    </div>
  )
}

export function Section({ title, children, right, open = true }: { title: string; children: ReactNode; right?: ReactNode; open?: boolean }) {
  const [show, setShow] = useState(open)
  return (
    <div className="border-b border-slate-800">
      <div className="flex items-center justify-between px-3 py-1.5">
        <button className="flex items-center gap-1 text-[10px] font-semibold uppercase tracking-wider text-slate-400 hover:text-slate-200" onClick={() => setShow(!show)}>
          <span className="inline-block w-2">{show ? '▾' : '▸'}</span>
          {title}
        </button>
        {right}
      </div>
      {show && <div className="px-3 pb-2">{children}</div>}
    </div>
  )
}

export function Btn({ children, onClick, active = false, title, className = '', disabled = false, tone = 'default' }: { children: ReactNode; onClick?: () => void; active?: boolean; title?: string; className?: string; disabled?: boolean; tone?: 'default' | 'primary' | 'danger' }) {
  const tones = {
    default: active ? 'bg-sky-500 text-slate-950 ring-sky-300' : 'bg-slate-800 text-slate-200 ring-slate-700 hover:bg-slate-700',
    primary: 'bg-emerald-500 text-slate-950 ring-emerald-300 hover:bg-emerald-400',
    danger: 'bg-slate-800 text-rose-300 ring-slate-700 hover:bg-rose-900/60',
  }
  return (
    <button title={title} disabled={disabled} onClick={onClick} className={`rounded px-2 py-1 text-[11px] font-medium ring-1 transition disabled:opacity-40 ${tones[tone]} ${className}`}>
      {children}
    </button>
  )
}

export function Vec3Field({ value, onChange, step = 0.01 }: { value: [number, number, number]; onChange: (v: [number, number, number]) => void; step?: number }) {
  return (
    <>
      {[0, 1, 2].map((i) => (
        <Num key={i} value={value[i]} step={step} onChange={(v) => onChange(value.map((x, j) => (j === i ? v : x)) as [number, number, number])} />
      ))}
    </>
  )
}
