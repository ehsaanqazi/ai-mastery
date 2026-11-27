import { useEffect, useState } from 'react'
import { Star } from 'lucide-react'

const REPO = 'ehsaanqazi/ai-mastery'
const CACHE_KEY = 'gh-stars'
const CACHE_TTL = 60 * 60 * 1000 // 1 hour — keeps us well under GitHub's unauthenticated rate limit

function readCache(): number | null {
  try {
    const raw = localStorage.getItem(CACHE_KEY)
    if (!raw) return null
    const { count, at } = JSON.parse(raw)
    return Date.now() - at < CACHE_TTL && typeof count === 'number' ? count : null
  } catch {
    return null
  }
}

function formatCount(n: number) {
  return n >= 1000 ? `${(n / 1000).toFixed(n >= 10000 ? 0 : 1).replace(/\.0$/, '')}k` : String(n)
}

function GitHubMark({ size = 16 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
      <path d="M12 .5C5.73.5.75 5.48.75 11.75c0 4.97 3.22 9.18 7.69 10.67.56.1.77-.24.77-.54 0-.27-.01-1.15-.02-2.09-3.13.68-3.79-1.33-3.79-1.33-.51-1.3-1.25-1.65-1.25-1.65-1.02-.7.08-.68.08-.68 1.13.08 1.72 1.16 1.72 1.16 1 1.72 2.63 1.22 3.27.93.1-.73.39-1.22.71-1.5-2.5-.28-5.13-1.25-5.13-5.56 0-1.23.44-2.23 1.16-3.02-.12-.28-.5-1.43.11-2.98 0 0 .95-.3 3.1 1.15a10.8 10.8 0 0 1 5.64 0c2.15-1.46 3.1-1.15 3.1-1.15.61 1.55.23 2.7.11 2.98.72.79 1.16 1.79 1.16 3.02 0 4.32-2.64 5.27-5.15 5.55.4.35.76 1.03.76 2.08 0 1.5-.01 2.71-.01 3.08 0 .3.2.65.78.54 4.46-1.49 7.68-5.7 7.68-10.67C23.25 5.48 18.27.5 12 .5Z" />
    </svg>
  )
}

export default function GitHubStar() {
  const [stars, setStars] = useState<number | null>(() => readCache())

  useEffect(() => {
    if (stars !== null) return
    const ctrl = new AbortController()
    fetch(`https://api.github.com/repos/${REPO}`, { signal: ctrl.signal })
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (typeof data?.stargazers_count !== 'number') return
        setStars(data.stargazers_count)
        try {
          localStorage.setItem(CACHE_KEY, JSON.stringify({ count: data.stargazers_count, at: Date.now() }))
        } catch {
          /* storage unavailable — fine */
        }
      })
      .catch(() => {})
    return () => ctrl.abort()
  }, [stars])

  return (
    <a
      href={`https://github.com/${REPO}`}
      target="_blank"
      rel="noopener noreferrer"
      aria-label="Star AI Mastery on GitHub"
      className="group flex h-9 items-center overflow-hidden rounded-lg border border-line bg-surface text-sm text-muted transition-colors hover:border-faint hover:text-fg"
    >
      <span className="flex items-center gap-1.5 px-2.5">
        <GitHubMark />
        <Star size={14} className="transition-colors group-hover:fill-amber-400 group-hover:text-amber-400" />
        <span className="hidden font-medium md:inline">Star</span>
      </span>
      {stars !== null && (
        <span className="flex h-full items-center border-l border-line bg-sunken px-2.5 font-mono text-xs tabular-nums">
          {formatCount(stars)}
        </span>
      )}
    </a>
  )
}
