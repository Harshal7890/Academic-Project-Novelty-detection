import React from 'react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  Cell,
} from 'recharts';
import { Card } from '../ui/Card';
import { getSectionLabel } from '../../utils/formatters';

export function SectionCharts({ topMatch }) {
  if (!topMatch) return null;

  const simScores = topMatch.section_similarity_scores || {};
  const overlapChartData = Object.entries(simScores).map(([secKey, score]) => {
    const pct = typeof score === 'number' ? Number((Math.max(0, Math.min(1, score)) * 100).toFixed(1)) : 0;
    return {
      sectionKey: secKey,
      name: getSectionLabel(secKey),
      overlapPct: pct,
      level: pct >= 30 ? 'High Overlap' : pct >= 15 ? 'Moderate Overlap' : 'Novel',
    };
  });

  const customTooltip = ({ active, payload, label }) => {
    if (active && payload && payload.length) {
      const item = payload[0]?.payload;
      return (
        <div className="bg-slate-900 text-white text-xs p-2.5 rounded-lg shadow-lg border border-slate-800">
          <p className="font-semibold text-slate-200">{label}</p>
          <p className="text-indigo-300 mt-0.5">
            {item?.level}: <span className="font-mono font-bold text-white">{item?.overlapPct}%</span>
          </p>
        </div>
      );
    }
    return null;
  };

  return (
    <Card
      title="Section-Level Overlap Overview"
      subtitle={`Qualitative section alignment against closest historical match (${topMatch.historical_project_id})`}
    >
      <div className="h-72 w-full pt-2">
        {overlapChartData.length > 0 ? (
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={overlapChartData}
              margin={{ top: 10, right: 10, left: -10, bottom: 45 }}
            >
              <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#f1f5f9" />
              <XAxis
                dataKey="name"
                angle={-35}
                textAnchor="end"
                interval={0}
                tick={{ fontSize: 11, fill: '#64748b' }}
              />
              <YAxis
                domain={[0, 100]}
                tick={{ fontSize: 11, fill: '#64748b' }}
                tickFormatter={(v) => `${v}%`}
              />
              <Tooltip content={customTooltip} />
              <Bar dataKey="overlapPct" name="Overlap %" radius={[4, 4, 0, 0]}>
                {overlapChartData.map((entry) => (
                  <Cell
                    key={`cell-${entry.sectionKey}`}
                    fill={
                      entry.overlapPct >= 30
                        ? '#f59e0b'
                        : entry.overlapPct >= 15
                        ? '#6366f1'
                        : '#10b981'
                    }
                  />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        ) : (
          <div className="flex items-center justify-center h-full text-slate-400 text-xs">
            No section overlap data available.
          </div>
        )}
      </div>
      <div className="mt-3 flex flex-wrap items-center gap-4 text-[11px] text-slate-500 border-t border-slate-100 pt-3">
        <span className="flex items-center gap-1.5">
          <span className="w-2.5 h-2.5 rounded-xs bg-amber-500 inline-block" /> High Overlap (≥ 30%)
        </span>
        <span className="flex items-center gap-1.5">
          <span className="w-2.5 h-2.5 rounded-xs bg-indigo-500 inline-block" /> Moderate Overlap (15%–29%)
        </span>
        <span className="flex items-center gap-1.5">
          <span className="w-2.5 h-2.5 rounded-xs bg-emerald-500 inline-block" /> Novel (&lt; 15%)
        </span>
      </div>
    </Card>
  );
}
