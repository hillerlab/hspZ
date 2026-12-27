"use client"

import { useMemo, useState } from "react"

/*
 * "Grow a hit": one seed hit, extended to both sides by hspZ's own rules, with
 * the X-drop and the threshold on two sliders.
 *
 * The two sequences are made up for this figure. The rules are the program's:
 *   - the scores are the default matrix of src/scoring.rs, and any pair with a
 *     soft-masked base scores -1000;
 *   - one side is walked as src/gpu/sieve.rs::exact_side walks it: add the
 *     score of each pair, remember the best sum, stop once the sum is more than
 *     X-drop below the best;
 *   - the right side starts one base behind the seed, the left side at the
 *     seed's last base, so the left side covers the seed;
 *   - entropy as in src/gpu/kernels.rs::find_hsps, only for a score from the
 *     threshold K to 3K.
 */

const BASES = "ACGT"
const MATRIX = [
  [91, -114, -31, -123],
  [-114, 100, -125, -31],
  [-31, -125, 100, -114],
  [-123, -31, -114, 91],
]
const MASKED = -1000
const LN4 = Math.fround(Math.log(4))

const REFERENCE = "GGATCACAGTCTAcACTGCTCACTCCAACCCCGGCCCCTGAGTCCGAGGAGAGGGTGCTTCAGAGTATGTATACCACTGGGTAGGATACGGCGGAGGGCA"
const QUERY = "TTATCACAGTCTACACTGCTCAAGCCAACTCCGGCCCCTTAGTCCGGGGAGAGGGTGCTCCAGAGGCGGTATATCACTGGTGCTTCGCCGGCGAAGGGCA"
const LENGTH = REFERENCE.length
const SEED_START = 34
const SEED_SIZE = 19
const HIT = SEED_START + SEED_SIZE

export const DEFAULT_XDROP = 910
export const DEFAULT_THRESHOLD = 3000

type Kind = "match" | "transition" | "mismatch" | "masked"

function pairScore(column: number): number {
  const r = BASES.indexOf(REFERENCE[column])
  const q = BASES.indexOf(QUERY[column])
  return r < 0 || q < 0 ? MASKED : MATRIX[r][q]
}

function pairKind(column: number): Kind {
  const r = BASES.indexOf(REFERENCE[column])
  const q = BASES.indexOf(QUERY[column])
  if (r < 0 || q < 0) return "masked"
  if (r === q) return "match"
  return (r + q) % 2 === 0 ? "transition" : "mismatch"
}

interface Side {
  /** The best sum, and the column where it was first reached (-1: no column raised it above 0). */
  best: number
  bestColumn: number
  /** The column at which the walk stopped (-1: it reached the end of the example). */
  stopColumn: number
  /** The columns that were walked, and the sum after each. */
  columns: number[]
  sums: number[]
}

function walk(columns: number[], xdrop: number): Side {
  let sum = 0
  let best = 0
  let bestColumn = -1
  let stopColumn = -1
  const walked: number[] = []
  const sums: number[] = []
  for (const column of columns) {
    sum += pairScore(column)
    walked.push(column)
    sums.push(sum)
    if (sum > best) {
      best = sum
      bestColumn = column
    }
    if (best - sum > xdrop) {
      stopColumn = column
      break
    }
  }
  return { best, bestColumn, stopColumn, columns: walked, sums }
}

function entropy(first: number, last: number): number {
  const counts = [0, 0, 0, 0]
  for (let column = first; column <= last; column++) {
    const r = BASES.indexOf(REFERENCE[column])
    if (r >= 0 && REFERENCE[column] === QUERY[column]) counts[r]++
  }
  if (counts[0] + counts[1] + counts[2] + counts[3] < 20) return 1
  const length = last - first + 1
  let h = 0
  for (const count of counts) {
    if (count > 0) h -= (count / length) * Math.log(count / length)
  }
  return h / LN4
}

const number = (value: number) => value.toLocaleString("en-US")
const bases = (count: number) => (count === 1 ? "1 base" : `${count} bases`)

// The drawing, in its own units.
const WIDTH = 1000
const LEFT = 20
const STEP = (WIDTH - 2 * LEFT) / LENGTH
const CURVE_TOP = 24
const CURVE_ZERO = 176
const SCALE = (CURVE_ZERO - CURVE_TOP) / 3200
const REF_Y = 214
const QUERY_Y = 262
const HEIGHT = 330
const x = (column: number) => LEFT + (column + 0.5) * STEP
const y = (sum: number) => CURVE_ZERO - Math.max(-900, Math.min(3300, sum)) * SCALE

export default function GrowHit() {
  const [xdrop, setXdrop] = useState(DEFAULT_XDROP)
  const [threshold, setThreshold] = useState(DEFAULT_THRESHOLD)

  const result = useMemo(() => {
    const right = walk(Array.from({ length: LENGTH - HIT }, (_, i) => HIT + i), xdrop)
    const left = walk(Array.from({ length: HIT }, (_, i) => HIT - 1 - i), xdrop)
    const first = left.bestColumn < 0 ? HIT : left.bestColumn
    const last = right.bestColumn < 0 ? HIT - 1 : right.bestColumn
    const score = left.best + right.best
    const checked = score >= threshold && score <= 3 * threshold
    const h = checked ? entropy(first, last) : 1
    const scaled = checked ? Math.trunc(score * h) : score
    return { left, right, first, last, score, checked, h, scaled, kept: scaled >= threshold && score >= threshold }
  }, [xdrop, threshold])

  const { left, right, first, last, score, checked, h, scaled, kept } = result
  const walked = new Set([...left.columns, ...right.columns])
  const curve = (side: Side) => [`${LEFT + HIT * STEP},${CURVE_ZERO}`, ...side.columns.map((column, i) => `${x(column)},${y(side.sums[i])}`)].join(" ")
  const where = (side: Side, name: string) =>
    side.stopColumn < 0
      ? `The ${name} side reaches the end of the example.`
      : `The ${name} side stops ${bases(Math.abs(side.stopColumn - side.bestColumn))} after its best score.`

  const verdict = score < threshold
    ? `Dropped at the score gate: ${number(score)} is below the threshold of ${number(threshold)}.`
    : !checked
      ? `Kept: ${number(score)} is more than three times the threshold, so there is no entropy check.`
      : kept
        ? `Kept: after the entropy check the score is ${number(score)} × ${h.toFixed(2)} = ${number(scaled)}, which reaches ${number(threshold)}.`
        : `Dropped by the entropy check: ${number(score)} × ${h.toFixed(2)} = ${number(scaled)}, which is below ${number(threshold)}.`

  return (
    <div className="grow">
      <svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} role="img" aria-label={`One seed hit extended to both sides with X-drop ${number(xdrop)}. The left side scores ${number(left.best)}, the right side ${number(right.best)}. ${verdict}`}>
        {/* the score along the way */}
        <line x1={LEFT} y1={CURVE_ZERO} x2={WIDTH - LEFT} y2={CURVE_ZERO} className="grow-axis" />
        <text x={WIDTH - LEFT} y={CURVE_TOP - 6} textAnchor="end" className="grow-small">score, counted from the seed hit outwards</text>
        {[left, right].map((side, i) => side.bestColumn >= 0 && (
          <g key={i}>
            <line
              x1={x(side.bestColumn)} y1={y(side.best - xdrop)}
              x2={x(side.columns[side.columns.length - 1])} y2={y(side.best - xdrop)}
              className="grow-limit"
            />
            <polyline points={curve(side)} className="grow-curve" />
            <circle cx={x(side.bestColumn)} cy={y(side.best)} r={6} className="grow-best" />
            <text x={x(side.bestColumn)} y={y(side.best) - 12} textAnchor="middle" className="grow-label">{number(side.best)}</text>
            {side.stopColumn >= 0 && (
              <path d={`M${x(side.stopColumn) - 6} ${y(side.sums[side.sums.length - 1]) - 6}l12 12m0 -12l-12 12`} className="grow-stop" />
            )}
          </g>
        ))}

        {/* the two sequences, and what each pair of bases is */}
        <text x={LEFT} y={REF_Y - 14} className="grow-small">reference</text>
        <text x={LEFT} y={QUERY_Y + 26} className="grow-small">query</text>
        <rect x={LEFT + SEED_START * STEP} y={REF_Y - 8} width={SEED_SIZE * STEP} height={QUERY_Y - REF_Y + 16} rx={4} className="grow-seed" />
        <text x={LEFT + (SEED_START + SEED_SIZE / 2) * STEP} y={REF_Y - 14} textAnchor="middle" className="grow-label">seed</text>
        <line x1={LEFT + 2} y1={REF_Y} x2={WIDTH - LEFT - 2} y2={REF_Y} className="grow-ref" />
        <line x1={LEFT + 2} y1={QUERY_Y} x2={WIDTH - LEFT - 2} y2={QUERY_Y} className="grow-query" />
        {Array.from({ length: LENGTH }, (_, column) => {
          const kind = pairKind(column)
          const short = kind === "mismatch" || kind === "masked"
          const reach = short ? 9 : (QUERY_Y - REF_Y) / 2 - 5
          return (
            <g key={column} className={`grow-pair grow-${kind}`} opacity={walked.has(column) ? 1 : 0.28}>
              <title>{`reference ${REFERENCE[column]}, query ${QUERY[column]}: ${kind === "masked" ? "soft-masked" : kind}, ${pairScore(column)}`}</title>
              <rect x={x(column) - 3} y={REF_Y + 5} width={6} height={reach} rx={2} className="top" />
              <rect x={x(column) - 3} y={QUERY_Y - 5 - reach} width={6} height={reach} rx={2} className="low" />
            </g>
          )
        })}

        {/* the HSP */}
        {last >= first && (
          <g>
            <rect x={LEFT + first * STEP} y={QUERY_Y + 38} width={(last - first + 1) * STEP} height={12} rx={4} className={kept ? "grow-hsp" : "grow-hsp grow-dropped"} />
            <text x={LEFT + ((first + last + 1) / 2) * STEP} y={QUERY_Y + 68} textAnchor="middle" className="grow-label">
              {kept ? `HSP: ${bases(last - first + 1)}, score ${number(scaled)}` : `${bases(last - first + 1)}, not kept`}
            </text>
          </g>
        )}
      </svg>

      <p className="grow-result" aria-live="polite">
        Left side {number(left.best)} + right side {number(right.best)} = {number(score)}. {verdict}{" "}
        <span className="grow-where">{where(left, "left")} {where(right, "right")}</span>
      </p>

      <div className="grow-controls">
        <label>
          <span>X-drop <output>{number(xdrop)}</output></span>
          <input type="range" min={0} max={2000} step={10} value={xdrop} onChange={(event) => setXdrop(Number(event.target.value))} />
        </label>
        <label>
          <span>Threshold <output>{number(threshold)}</output></span>
          <input type="range" min={1000} max={8000} step={100} value={threshold} onChange={(event) => setThreshold(Number(event.target.value))} />
        </label>
        <button type="button" onClick={() => { setXdrop(DEFAULT_XDROP); setThreshold(DEFAULT_THRESHOLD) }}>
          Back to the defaults
        </button>
      </div>

      <ul className="grow-legend">
        <li><i className="grow-key grow-match" /> same base</li>
        <li><i className="grow-key grow-transition" /> transition</li>
        <li><i className="grow-key grow-mismatch" /> other mismatch</li>
        <li><i className="grow-key grow-masked" /> soft-masked base</li>
        <li><i className="grow-key grow-cross" /> the extension stops</li>
        <li><i className="grow-key grow-dash" /> X-drop below the best score</li>
      </ul>
    </div>
  )
}
