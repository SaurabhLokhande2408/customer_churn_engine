import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from 'recharts';
import { formatPercent } from '../../utils/formatters';

function CustomTooltip({ active, payload, label }) {
  if (!active || !payload || payload.length === 0) return null;

  return (
    <div className="rounded-lg border border-[#E5E5E5] bg-white px-3 py-2 shadow-md dark:border-neutral-700 dark:bg-[#171717]">
      <p className="mb-1 text-xs font-semibold text-[#171717] dark:text-[#F5F5F5]">{label}</p>
      <div className="space-y-1">
        {payload.map((entry) => (
          <div key={entry.dataKey} className="flex items-center justify-between gap-4 text-xs">
            <span className="flex items-center gap-1.5 text-[#737373] dark:text-[#A3A3A3]">
              <span
                className="inline-block h-2 w-2 rounded-full"
                style={{ backgroundColor: entry.color }}
              />
              {entry.name}
            </span>
            <span className="font-mono font-semibold tabular-nums text-[#171717] dark:text-[#F5F5F5]">
              {formatPercent(entry.value, 2)}
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}

export default function MetricsComparisonChart({ softVoting, stacking }) {
  const metricDefs = [
    { key: 'accuracy', label: 'Accuracy' },
    { key: 'precision', label: 'Precision' },
    { key: 'recall', label: 'Recall' },
    { key: 'f1_score', label: 'F1 Score' },
  ];

  const data = metricDefs
    .map((m) => ({
      metric: m.label,
      softVoting: typeof softVoting?.[m.key] === 'number' ? softVoting[m.key] : null,
      stacking: typeof stacking?.[m.key] === 'number' ? stacking[m.key] : null,
    }))
    .filter((d) => d.softVoting !== null || d.stacking !== null);

  if (data.length === 0) {
    return null;
  }

  return (
    <div className="rounded-xl border border-[#E5E5E5] bg-white p-5 shadow-[0_1px_2px_rgba(0,0,0,0.03)] dark:border-neutral-800 dark:bg-[#141414]">
      <div className="mb-4">
        <h3 className="text-sm font-semibold text-[#171717] dark:text-[#F5F5F5]">
          Soft Voting vs Stacking
        </h3>
        <p className="text-xs text-[#737373] dark:text-[#A3A3A3]">
          Core classification metrics returned by the evaluation pipeline
        </p>
      </div>

      <div className="h-72 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data} margin={{ top: 8, right: 12, left: -12, bottom: 4 }} barGap={8}>
            <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#E5E5E5" />
            <XAxis
              dataKey="metric"
              tick={{ fill: '#737373', fontSize: 12 }}
              axisLine={{ stroke: '#E5E5E5' }}
              tickLine={false}
            />
            <YAxis
              domain={[0, 1]}
              tickFormatter={(v) => `${Math.round(v * 100)}%`}
              tick={{ fill: '#737373', fontSize: 11 }}
              axisLine={false}
              tickLine={false}
            />
            <Tooltip content={<CustomTooltip />} cursor={{ fill: 'rgba(0, 0, 0, 0.03)' }} />
            <Legend wrapperStyle={{ fontSize: '12px', paddingTop: '12px' }} iconType="circle" />
            <Bar
              dataKey="softVoting"
              name="Soft Voting"
              fill="#171717"
              radius={[4, 4, 0, 0]}
              maxBarSize={38}
            />
            <Bar
              dataKey="stacking"
              name="Stacking"
              fill="#2563EB"
              radius={[4, 4, 0, 0]}
              maxBarSize={38}
            />
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
