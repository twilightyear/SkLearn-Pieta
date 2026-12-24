import { STATUS } from "../data.js";

const SERIES = ["normal", "caution", "critical"];
const WIDTH = 580;
const HEIGHT = 270;
const PLOT = { left: 27, right: 580, top: 10, bottom: 240 };
const MAX = 20;
const TICKS = Array.from({ length: 11 }, (_, i) => i * 2);
const BAR = 33;
const STEP = 37;

const y = (value) => PLOT.bottom - (value / MAX) * (PLOT.bottom - PLOT.top);

export default function BarChart({ data }) {
  const band = (PLOT.right - PLOT.left) / data.length;
  const summary = data
    .map((d) => `${d.name} ${SERIES.map((s) => `${STATUS[s].label} ${d[s]}명`).join(" ")}`)
    .join(", ");

  return (
    <svg
      viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
      role="img"
      aria-label={`중대별 현황: ${summary}`}
      className="block w-full text-xs"
    >
      {TICKS.map((tick) => (
        <g key={tick}>
          <line x1={PLOT.left} x2={PLOT.right} y1={y(tick)} y2={y(tick)} className="stroke-black/20" />
          <text x={PLOT.left - 11} y={y(tick) + 4} textAnchor="end" className="fill-neutral-300">
            {tick}
          </text>
        </g>
      ))}
      {data.map((d, i) => {
        const center = PLOT.left + band * (i + 0.5);
        return (
          <g key={d.name}>
            {SERIES.map((s, j) => (
              <rect
                key={s}
                x={center + (j - 1) * STEP - BAR / 2}
                y={y(d[s])}
                width={BAR}
                height={PLOT.bottom - y(d[s])}
                fill={STATUS[s].color}
              />
            ))}
            <text x={center} y={262} textAnchor="middle" className="fill-neutral-300">
              {d.name}
            </text>
          </g>
        );
      })}
    </svg>
  );
}
