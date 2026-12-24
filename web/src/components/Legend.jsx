import { STATUS } from "../data.js";

export default function Legend({ items, outlined = false }) {
  return (
    <ul className="flex justify-center gap-2.5 text-xs leading-4 text-neutral-300">
      {items.map((key) => (
        <li key={key} className="flex items-center gap-1.5">
          <span
            className={`h-3 w-10 ${outlined ? "border-2 border-white" : ""}`}
            style={{ backgroundColor: STATUS[key].color }}
          />
          {STATUS[key].label}
        </li>
      ))}
    </ul>
  );
}
