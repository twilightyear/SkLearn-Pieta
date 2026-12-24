// 화면 표시용 샘플 데이터. API를 연결할 때 이 파일만 교체하면 됩니다.
export const STATUS = {
  normal: { label: "정상", color: "var(--color-normal)" },
  caution: { label: "주의", color: "var(--color-caution)" },
  critical: { label: "위급", color: "var(--color-critical)" },
};

export const unitStatus = [
  { status: "critical", count: 6 },
  { status: "caution", count: 4 },
  { status: "normal", count: 25 },
];

export const companies = [
  { name: "1중대", normal: 12, caution: 5, critical: 2 },
  { name: "2중대", normal: 19, caution: 2, critical: 1 },
  { name: "3중대", normal: 15, caution: 3, critical: 0 },
  { name: "4중대", normal: 10, caution: 4, critical: 3 },
];

export const alerts = [
  { id: 1, soldier: "일병 임지민", symptom: "심정지" },
  { id: 2, soldier: "일병 서광현", symptom: "무호흡 증상" },
];
