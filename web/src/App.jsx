import AlertItem from "./components/AlertItem.jsx";
import BarChart from "./components/BarChart.jsx";
import DonutChart from "./components/DonutChart.jsx";
import Legend from "./components/Legend.jsx";
import Panel from "./components/Panel.jsx";
import { alerts, companies, unitStatus } from "./data.js";

export default function App() {
  return (
    <div className="min-h-screen border border-black bg-white px-[19px] pb-[17px] font-sans">
      <header className="flex h-20 items-center pb-2">
        <h1 className="text-[28px] font-extrabold text-normal text-shadow-glow">Pieta</h1>
      </header>

      <main className="grid grid-cols-1 gap-x-5 gap-y-4 lg:grid-cols-[2fr_1fr] xl:grid-rows-[688px_396px]">
        <Panel>
          <img
            src="/map.png"
            alt="서울 및 수도권 위성 지도"
            className="min-h-0 w-full flex-1 object-cover"
          />
        </Panel>

        <Panel title="부대 현황">
          <div className="mt-[29px] mb-2">
            <Legend items={["critical", "caution", "normal"]} outlined />
          </div>
          <DonutChart data={unitStatus} />
        </Panel>

        <Panel>
          <h2 className="mt-[18px] text-lg leading-[26px] font-bold text-normal">
            <label htmlFor="soldier-search">병사 검색</label>
          </h2>
          <input
            id="soldier-search"
            type="search"
            placeholder="병사 이름을 입력하세요..."
            className="mt-[21px] h-[37px] w-full rounded-lg border border-normal/15 bg-[#111] px-2.5 text-sm text-white shadow-field outline-none placeholder:text-neutral-500 focus-visible:border-normal"
          />
          <h2 className="mt-5 text-lg leading-[26px] font-bold text-critical">긴급 알림</h2>
          <ul className="mt-[21px] space-y-5">
            {alerts.map((alert) => (
              <AlertItem key={alert.id} {...alert} />
            ))}
          </ul>
        </Panel>

        <Panel title="대시보드">
          <div className="mt-[29px] mb-0.5">
            <Legend items={["normal", "caution", "critical"]} />
          </div>
          <BarChart data={companies} />
        </Panel>
      </main>
    </div>
  );
}
