import type { ButtonHTMLAttributes, HTMLAttributes, ReactNode } from 'react'
import { cn } from '../lib'

export function Button({ className, variant = 'default', ...props }: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: 'default' | 'ghost' | 'outline' | 'soft' }) {
  return <button className={cn('inline-flex items-center justify-center gap-2 rounded-lg px-3.5 py-2 text-sm font-medium transition disabled:pointer-events-none disabled:opacity-45', variant === 'default' ? 'bg-brand text-[#0c1020] hover:bg-[#a9b4ff]' : variant === 'outline' ? 'border border-line bg-transparent text-ink hover:bg-white/[.05]' : variant === 'soft' ? 'bg-brand/10 text-brand hover:bg-brand/15' : 'text-muted hover:bg-white/[.06] hover:text-ink', className)} {...props} />
}

export function Card({ className, ...props }: HTMLAttributes<HTMLDivElement>) {
  return <div className={cn('rounded-2xl border border-line bg-panel', className)} {...props} />
}

export function Badge({ children, tone = 'neutral' }: { children: ReactNode; tone?: 'neutral' | 'green' | 'yellow' | 'blue' }) {
  const styles = { neutral: 'bg-white/[.06] text-muted', green: 'bg-mint/10 text-mint', yellow: 'bg-amber-300/10 text-amber-200', blue: 'bg-brand/10 text-brand' }
  return <span className={cn('inline-flex items-center rounded-full px-2.5 py-1 text-[11px] font-medium', styles[tone])}>{children}</span>
}

export function SectionTitle({ eyebrow, title, description, action }: { eyebrow?: string; title: string; description?: string; action?: ReactNode }) {
  return <div className="mb-6 flex flex-wrap items-end justify-between gap-4"><div>{eyebrow && <p className="mb-2 text-[10px] font-semibold uppercase tracking-[.18em] text-brand">{eyebrow}</p>}<h1 className="text-2xl font-semibold tracking-tight text-ink">{title}</h1>{description && <p className="mt-1.5 text-sm text-muted">{description}</p>}</div>{action}</div>
}
