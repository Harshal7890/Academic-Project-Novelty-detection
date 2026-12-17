import React, { useState, useEffect, useCallback, useRef } from 'react';
import {
  Sparkles,
  RotateCw,
  AlertTriangle,
  Lightbulb,
  Compass,
  Target,
  Cpu,
  Database,
  Layers,
  ListOrdered,
  ShieldCheck,
  ChevronRight,
  CheckCircle2,
} from 'lucide-react';
import { Card } from '../ui/Card';
import { Button } from '../ui/Button';
import { Alert } from '../ui/Alert';
import { generateAIExplanation } from '../../services/api';

function AIExplanationSkeleton() {
  return (
    <div className="space-y-5 animate-pulse" aria-label="Generating AI explanation">
      <div className="p-4 rounded-xl bg-indigo-50/70 border border-indigo-100 space-y-2.5">
        <div className="h-4 w-48 bg-indigo-200/70 rounded" />
        <div className="h-3.5 w-full bg-indigo-200/60 rounded" />
        <div className="h-3.5 w-11/12 bg-indigo-200/60 rounded" />
        <div className="h-3.5 w-4/5 bg-indigo-200/60 rounded" />
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
        <div className="p-4 rounded-xl bg-amber-50/60 border border-amber-200/60 space-y-2.5">
          <div className="h-4 w-44 bg-amber-200/70 rounded" />
          <div className="h-3 w-full bg-amber-200/50 rounded" />
          <div className="h-3 w-10/12 bg-amber-200/50 rounded" />
          <div className="h-3 w-9/12 bg-amber-200/50 rounded" />
        </div>
        <div className="p-4 rounded-xl bg-emerald-50/60 border border-emerald-200/60 space-y-2.5">
          <div className="h-4 w-44 bg-emerald-200/70 rounded" />
          <div className="h-3 w-full bg-emerald-200/50 rounded" />
          <div className="h-3 w-10/12 bg-emerald-200/50 rounded" />
          <div className="h-3 w-8/12 bg-emerald-200/50 rounded" />
        </div>
      </div>

      <div className="p-4 rounded-xl bg-slate-100/80 border border-slate-200 space-y-2.5">
        <div className="h-4 w-52 bg-slate-200 rounded" />
        <div className="h-3 w-full bg-slate-200/80 rounded" />
        <div className="h-3 w-5/6 bg-slate-200/80 rounded" />
      </div>
    </div>
  );
}

export function AIExplanationPanel({
  proposalData,
  report,
  onExplanationLoaded,
}) {
  const [explanationData, setExplanationData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [regenWarning, setRegenWarning] = useState(null);
  const lastReportKeyRef = useRef(null);

  const reportFingerprint = report && proposalData
    ? `${proposalData.project_title || ''}|${proposalData.abstract || ''}|${
        proposalData.objectives || ''
      }|${proposalData.proposed_methodology || ''}|${proposalData.dataset || ''}|${
        report.overall_novelty_score_pct ?? ''
      }|${report.top_matches?.[0]?.historical_project_id || ''}`
    : null;

  const handleGenerate = useCallback(
    async (forceRegenerate = false) => {
      if (!report || !proposalData) return;

      setLoading(true);
      if (!forceRegenerate) {
        setError(null);
      }
      setRegenWarning(null);

      try {
        const res = await generateAIExplanation(proposalData, report, forceRegenerate);
        setExplanationData(res);
        setError(null);
        setRegenWarning(null);
        if (onExplanationLoaded) {
          onExplanationLoaded(res);
        }
      } catch (err) {
        const message = err.message || 'Failed to generate AI explanation.';
        if (forceRegenerate) {
          setRegenWarning((prev) =>
            explanationData
              ? `Regeneration failed: ${message}. Displaying previously generated analysis.`
              : prev
          );
          if (!explanationData) {
            setError(message);
          }
        } else {
          setError(message);
        }
      } finally {
        setLoading(false);
      }
    },
    [proposalData, report, explanationData, onExplanationLoaded]
  );

  // Auto-generate AI explanation immediately whenever a new evaluation report loads
  useEffect(() => {
    if (!report || !proposalData || !reportFingerprint) return;
    if (lastReportKeyRef.current === reportFingerprint) return;

    lastReportKeyRef.current = reportFingerprint;
    setExplanationData(null);
    setError(null);
    setRegenWarning(null);
    if (onExplanationLoaded) {
      onExplanationLoaded(null);
    }
    handleGenerate(false);
  }, [reportFingerprint, report, proposalData, handleGenerate, onExplanationLoaded]);

  if (!report || !proposalData) return null;

  const exp = explanationData?.explanation;

  // Separate overlapping sections from novel/low-overlap sections for Key Overlaps vs. Novel Contributions
  const sectionExplanations = exp?.section_overlap_explanation || [];
  const overlappingSections = sectionExplanations.filter((s) =>
    ['high', 'moderate'].includes((s.overlap_level || '').toLowerCase())
  );
  const novelSections = sectionExplanations.filter(
    (s) => (s.overlap_level || '').toLowerCase() === 'low'
  );

  return (
    <Card className="border-indigo-100 shadow-sm bg-white overflow-hidden transition-all">
      {/* Header Banner */}
      <div className="bg-gradient-to-r from-indigo-900 via-indigo-800 to-slate-900 px-6 py-5 text-white">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div className="space-y-1">
            <div className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-xs font-semibold bg-indigo-500/30 text-indigo-200 border border-indigo-400/30">
              <Sparkles className="w-3.5 h-3.5 text-indigo-300" />
              <span>Explainable AI Assessment</span>
            </div>
            <h3 className="text-lg font-bold tracking-tight text-white">
              Executive Summary & Research Guidance
            </h3>
            <p className="text-xs text-indigo-200/90 max-w-2xl">
              Plain-English interpretation of your novelty score, key overlaps vs. unique contributions, and actionable improvements.
            </p>
          </div>

          {explanationData && (
            <div className="shrink-0">
              <Button
                variant="secondary"
                size="sm"
                icon={RotateCw}
                loading={loading}
                disabled={loading}
                onClick={() => handleGenerate(true)}
                className="bg-white/10 hover:bg-white/20 text-white border-white/20 hover:border-white/30 backdrop-blur-xs"
              >
                {loading ? 'Refreshing...' : 'Regenerate Insights'}
              </Button>
            </div>
          )}
        </div>
      </div>

      {/* Main Content Area */}
      <div className="p-6 space-y-6">
        {regenWarning && (
          <Alert variant="warning" title="Regeneration Notice">
            {regenWarning}
          </Alert>
        )}

        {error && !explanationData && !loading && (
          <div className="p-5 rounded-xl bg-rose-50 border border-rose-200 text-rose-900 space-y-3">
            <div className="flex items-start gap-3">
              <AlertTriangle className="w-5 h-5 text-rose-600 shrink-0 mt-0.5" />
              <div>
                <h4 className="text-sm font-bold text-rose-950">AI Explanation Service Unavailable</h4>
                <p className="text-xs text-rose-800 mt-1 leading-relaxed">{error}</p>
                <p className="text-xs text-rose-700 mt-2">
                  Tip: Ensure <code className="bg-rose-100 px-1.5 py-0.5 rounded font-mono text-rose-900">GROQ_API_KEY</code> is configured in your backend environment file.
                </p>
              </div>
            </div>
            <div className="pt-1 flex justify-end">
              <Button size="sm" variant="secondary" onClick={() => handleGenerate(false)}>
                Try Again
              </Button>
            </div>
          </div>
        )}

        {/* Skeleton Loader while generating */}
        {loading && !exp && <AIExplanationSkeleton />}

        {/* Structured Plain-English AI Report */}
        {exp && (
          <div className="space-y-6 animate-fadeIn">
            {/* 1. Executive Summary */}
            <div className="p-4 sm:p-5 rounded-xl bg-indigo-50/80 border border-indigo-100 space-y-2.5">
              <div className="flex items-center gap-2 text-indigo-900 font-bold text-sm">
                <ShieldCheck className="w-4 h-4 text-indigo-600 shrink-0" />
                <span>Executive Summary</span>
              </div>
              <p className="text-xs sm:text-sm text-indigo-950 leading-relaxed font-medium">
                {exp.overall_novelty_interpretation}
              </p>
              {exp.why_similar && (
                <p className="text-xs text-slate-700 leading-relaxed pt-1 border-t border-indigo-200/60">
                  <strong className="text-indigo-900">Closest Comparison:</strong> {exp.why_similar}
                </p>
              )}
            </div>

            {/* 2. Key Overlaps vs. Novel Contributions */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
              {/* Key Overlaps & Missing Rigor */}
              <div className="p-4 rounded-xl bg-amber-50/70 border border-amber-200/80 space-y-3">
                <div className="flex items-center gap-2 text-amber-900 font-bold text-sm">
                  <AlertTriangle className="w-4 h-4 text-amber-600 shrink-0" />
                  <span>Key Overlaps & Gaps to Address</span>
                </div>
                <ul className="space-y-2 text-xs text-amber-950">
                  {overlappingSections.slice(0, 3).map((item, idx) => (
                    <li key={`ov-${idx}`} className="flex items-start gap-2">
                      <span className="w-1.5 h-1.5 rounded-full bg-amber-500 shrink-0 mt-1.5" />
                      <span>
                        <strong className="capitalize">{item.section}:</strong> {item.analysis}
                      </span>
                    </li>
                  ))}
                  {exp.what_is_missing?.map((item, idx) => (
                    <li key={`miss-${idx}`} className="flex items-start gap-2">
                      <span className="w-1.5 h-1.5 rounded-full bg-amber-600 shrink-0 mt-1.5" />
                      <span>{item}</span>
                    </li>
                  ))}
                </ul>
              </div>

              {/* Novel Contributions & Opportunities */}
              <div className="p-4 rounded-xl bg-emerald-50/70 border border-emerald-200/80 space-y-3">
                <div className="flex items-center gap-2 text-emerald-900 font-bold text-sm">
                  <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0" />
                  <span>Novel Contributions & Differentiation</span>
                </div>
                <ul className="space-y-2 text-xs text-emerald-950">
                  {novelSections.slice(0, 3).map((item, idx) => (
                    <li key={`nov-${idx}`} className="flex items-start gap-2">
                      <span className="w-1.5 h-1.5 rounded-full bg-emerald-500 shrink-0 mt-1.5" />
                      <span>
                        <strong className="capitalize">{item.section}:</strong> {item.analysis}
                      </span>
                    </li>
                  ))}
                  {exp.potential_research_gaps?.map((gap, idx) => (
                    <li key={`gap-${idx}`} className="flex items-start gap-2">
                      <span className="w-1.5 h-1.5 rounded-full bg-emerald-600 shrink-0 mt-1.5" />
                      <span>{gap}</span>
                    </li>
                  ))}
                </ul>
              </div>
            </div>

            {/* 3. Actionable Research Guidance */}
            <div className="space-y-4">
              <div className="p-4 rounded-xl bg-slate-50 border border-slate-200 space-y-3">
                <div className="flex items-center gap-2 text-slate-900 font-bold text-sm">
                  <Lightbulb className="w-4 h-4 text-indigo-600 shrink-0" />
                  <span>Actionable Research Guidance</span>
                </div>
                <ul className="space-y-2 text-xs text-slate-700">
                  {exp.specific_suggestions?.map((sug, idx) => (
                    <li key={idx} className="flex items-start gap-2">
                      <ChevronRight className="w-3.5 h-3.5 text-indigo-500 shrink-0 mt-0.5" />
                      <span>{sug}</span>
                    </li>
                  ))}
                </ul>

                {exp.potential_novel_directions?.length > 0 && (
                  <div className="pt-2 border-t border-slate-200/70 space-y-2">
                    <div className="text-xs font-semibold text-slate-800 flex items-center gap-1.5">
                      <Compass className="w-3.5 h-3.5 text-purple-600" />
                      <span>Promising Novel Directions</span>
                    </div>
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                      {exp.potential_novel_directions.map((dir, idx) => (
                        <div
                          key={idx}
                          className="p-2.5 rounded-lg bg-white border border-slate-200 text-xs text-slate-700 flex items-start gap-2"
                        >
                          <ChevronRight className="w-3.5 h-3.5 text-purple-500 shrink-0 mt-0.5" />
                          <span>{dir}</span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>

              {/* Section Improvement Recommendations */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5">
                <div className="p-3.5 rounded-lg border border-slate-200 bg-white space-y-1">
                  <div className="text-xs font-bold uppercase tracking-wider text-indigo-600 flex items-center gap-1.5">
                    <Target className="w-3.5 h-3.5" />
                    <span>Objectives</span>
                  </div>
                  <p className="text-xs text-slate-700 leading-relaxed">
                    {exp.recommended_improvements?.objectives}
                  </p>
                </div>

                <div className="p-3.5 rounded-lg border border-slate-200 bg-white space-y-1">
                  <div className="text-xs font-bold uppercase tracking-wider text-indigo-600 flex items-center gap-1.5">
                    <Layers className="w-3.5 h-3.5" />
                    <span>Proposed Methodology</span>
                  </div>
                  <p className="text-xs text-slate-700 leading-relaxed">
                    {exp.recommended_improvements?.proposed_methodology}
                  </p>
                </div>

                <div className="p-3.5 rounded-lg border border-slate-200 bg-white space-y-1">
                  <div className="text-xs font-bold uppercase tracking-wider text-indigo-600 flex items-center gap-1.5">
                    <Database className="w-3.5 h-3.5" />
                    <span>Dataset & Benchmarks</span>
                  </div>
                  <p className="text-xs text-slate-700 leading-relaxed">
                    {exp.recommended_improvements?.dataset}
                  </p>
                </div>

                <div className="p-3.5 rounded-lg border border-slate-200 bg-white space-y-1">
                  <div className="text-xs font-bold uppercase tracking-wider text-indigo-600 flex items-center gap-1.5">
                    <Cpu className="w-3.5 h-3.5" />
                    <span>Algorithm & Architecture</span>
                  </div>
                  <p className="text-xs text-slate-700 leading-relaxed">
                    {exp.recommended_improvements?.algorithm_model}
                  </p>
                </div>
              </div>

              {/* Prioritized Action Plan */}
              <div className="p-4 rounded-xl bg-slate-900 text-white space-y-3">
                <div className="flex items-center gap-2 text-amber-300 font-bold text-sm">
                  <ListOrdered className="w-4 h-4 text-amber-400 shrink-0" />
                  <span>Prioritized Next Steps Before Submission</span>
                </div>
                <div className="space-y-2">
                  {exp.prioritized_action_plan?.map((step, idx) => (
                    <div key={idx} className="flex items-start gap-3 text-xs sm:text-sm text-slate-200">
                      <span className="flex items-center justify-center w-5 h-5 rounded-full bg-indigo-500 text-white font-bold text-xs shrink-0 mt-0.5">
                        {idx + 1}
                      </span>
                      <span className="pt-0.5">{step}</span>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>
        )}
      </div>
    </Card>
  );
}
