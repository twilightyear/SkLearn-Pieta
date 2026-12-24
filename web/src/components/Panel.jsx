export default function Panel({ title, className = "", children }) {
  return (
    <section className={`flex min-w-0 flex-col rounded-2xl bg-panel p-5 shadow-panel ${className}`}>
      {title && <h2 className="mt-[18px] text-lg leading-[26px] font-bold text-normal">{title}</h2>}
      {children}
    </section>
  );
}
