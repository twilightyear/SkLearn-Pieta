import { STATUS } from "../data.js";

const OUTER = 273;
const INNER = OUTER / 2;
const SIZE = OUTER * 2 + 4;

// 12시 방향에서 시작해 시계 방향으로 비율(0~1)만큼 이동한 좌표
const point = (ratio, radius) => {
  const angle = ratio * 2 * Math.PI;
  return `${radius * Math.sin(angle)} ${-radius * Math.cos(angle)}`;
};

const slicePath = (start, end) => {
  const large = end - start > 0.5 ? 1 : 0;
  return [
    `M ${point(start, OUTER)}`,
    `A ${OUTER} ${OUTER} 0 ${large} 1 ${point(end, OUTER)}`,
    `L ${point(end, INNER)}`,
    `A ${INNER} ${INNER} 0 ${large} 0 ${point(start, INNER)}`,
    "Z",
  ].join(" ");
};

export default function DonutChart({ data }) {
  const total = data.reduce((sum, d) => sum + d.count, 0);
  const slices = data.map((d, i) => {
    const before = data.slice(0, i).reduce((sum, p) => sum + p.count, 0);
    return { ...d, path: slicePath(before / total, (before + d.count) / total) };
  });
  const summary = data.map((d) => `${STATUS[d.status].label} ${d.count}명`).join(", ");

  return (
    <svg
      viewBox={`${-SIZE / 2} ${-SIZE / 2} ${SIZE} ${SIZE}`}
      role="img"
      aria-label={`부대 현황: ${summary}`}
      className="mx-auto block w-full max-w-[550px]"
    >
      {slices.map((s) => (
        <path
          key={s.status}
          d={s.path}
          fill={STATUS[s.status].color}
          stroke="white"
          strokeWidth="2"
          strokeLinejoin="round"
        />
      ))}
    </svg>
  );
}
