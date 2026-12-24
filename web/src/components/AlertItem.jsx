export default function AlertItem({ soldier, symptom }) {
  return (
    <li className="flex min-h-[54px] items-center gap-1 rounded-[10px] border border-critical bg-[#220000] px-4 py-3 font-bold text-[#ff6666] shadow-alert">
      <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true" className="size-4 shrink-0">
        <path
          fillRule="evenodd"
          d="M12 2 1 21h22L12 2Zm-1.2 7h2.4v6h-2.4V9Zm0 7.6h2.4V19h-2.4v-2.4Z"
        />
      </svg>
      <span>
        위급 알림: {soldier}의 {symptom}
      </span>
    </li>
  );
}
