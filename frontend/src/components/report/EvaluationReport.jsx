import React, { useState } from 'react';
import {
  Save,
  CheckCircle2,
  AlertTriangle,
  ShieldAlert,
  Layers,
  Database,
  ArrowRight,
} from 'lucide-react';
import { Card } from '../ui/Card';
import { Button } from '../ui/Button';
import { Alert } from '../ui/Alert';
import { Badge } from '../ui/Badge';
import { NoveltyGauge } from './NoveltyGauge';
import { SectionCharts } from './SectionCharts';
import { SimilarProjectCard } from './SimilarProjectCard';
import { AIExplanationPanel } from './AIExplanationPanel';
import { formatPercent } from '../../utils/formatters';

export function EvaluationReport({
  report,
  proposalData,
  onSave,
  saveLoading,
  saveSuccess,
  saveError,
  isDirtyAfterScoring,
  onViewInHistory,
  onReevaluate,
}) {
  const [aiExplanation, setAiExplanation] = useState(null);

  if (!report) return null;

  const topMatches = report.top_matches || [];
  const topMatch = topMatches.length > 0 ? topMatches[0] : null;
  const closestSimilarityPct = topMatch
    ? Math.max(0, Math.min(100, 100 - (topMatch.novelty_score_pct ?? 100)))
    : 0;

  return (
    <div className="space-y-8 animate-fadeIn">
      {/* 1. Mandatory Academic Disclaimer Notice */}
      <div className="bg-amber-50/90 border border-amber-200/90 rounded-2xl p-5 shadow-2xs">
        <div className="flex items-start gap-3.5">
          <ShieldAlert className="w-5 h-5 text-amber-600 shrink-0 mt-0.5" />
          <div className="space-y-1">
            <h4 className="text-xs font-bold uppercase tracking-wider text-amber-900">
              Corpus-Relative Novelty Assessment Notice
            </h4>
            <p className="text-sm font-medium text-amber-950 leading-relaxed">
              &ldquo;Novelty is estimated relative to the current reference corpus. This score does
              not prove originality, guarantee acceptance, or establish plagiarism.&rdquo;
            </p>
            <p className="text-xs text-amber-800 pt-1">
              Evaluated against {report.corpus_size_evaluated || 600} reference research initiatives.
            </p>
          </div>
        </div>
      </div>

      {/* 2. Top Summary & Gauge */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2">
          <NoveltyGauge
            percentage={report.overall_novelty_score_pct}
            tier={report.novelty_assessment_tier}
          />
        </div>

        {/* High-Level User-Friendly Metric Cards */}
        <div className="flex flex-col justify-between gap-3">
          <Card className="flex-1 flex flex-col justify-center">
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                Closest Historical Match
              </span>
              {topMatch && (
                <Badge variant="indigo" size="sm">
                  {formatPercent(closestSimilarityPct)} similar
                </Badge>
              )}
            </div>
            <div className="mt-2 text-sm font-bold text-slate-900 line-clamp-2">
              {topMatch?.historical_project_title || 'No reference match found'}
            </div>
            {topMatch && (
              <p className="text-xs text-slate-500 mt-1">
                Reference ID:{' '}
                <strong className="text-indigo-600 font-mono">
                  {topMatch.historical_project_id}
                </strong>{' '}
                &bull; {topMatch.historical_domain || 'General'}
              </p>
            )}
          </Card>

          <Card className="flex-1 flex flex-col justify-center bg-slate-50/70 border-slate-200">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-500">
              Candidate Proposal Title
            </span>
            <div className="mt-1 text-sm font-bold text-slate-900 line-clamp-2">
              {report.candidate_proposal_title}
            </div>
            <div className="text-[11px] text-slate-500 mt-1">
              Domain: {proposalData?.domain || 'General'}
            </div>
          </Card>
        </div>
      </div>

      {/* 3. Auto-Generated Explainable AI Report (Positioned Near Top) */}
      <AIExplanationPanel
        proposalData={proposalData}
        report={report}
        onExplanationLoaded={setAiExplanation}
      />

      {/* 4. Save Proposal Action Panel */}
      <Card className="border-indigo-100 bg-white">
        <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
          <div>
            <h4 className="text-sm font-bold text-slate-900 flex items-center gap-2">
              <Database className="w-4 h-4 text-indigo-600" />
              Save Evaluated Proposal to Database
            </h4>
            <p className="text-xs text-slate-500 mt-0.5">
              Store the candidate proposal and its explainable AI novelty report in your private workspace history.
            </p>
          </div>

          <div className="flex items-center gap-3 w-full sm:w-auto">
            {saveSuccess ? (
              <div className="flex flex-wrap items-center gap-3">
                <span className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-emerald-50 text-emerald-700 border border-emerald-200">
                  <CheckCircle2 className="w-4 h-4 text-emerald-600" />
                  Saved as {saveSuccess.project_id}
                </span>
                <Button
                  variant="secondary"
                  size="sm"
                  onClick={() => onViewInHistory(saveSuccess.project_id)}
                >
                  <span>View in History</span>
                  <ArrowRight className="w-3.5 h-3.5 ml-1" />
                </Button>
              </div>
            ) : (
              <Button
                variant="primary"
                size="md"
                icon={Save}
                loading={saveLoading}
                disabled={isDirtyAfterScoring}
                onClick={onSave}
                className="w-full sm:w-auto"
              >
                {saveLoading ? 'Saving...' : 'Save Proposal'}
              </Button>
            )}
          </div>
        </div>

        {/* Warning if fields modified after scoring */}
        {isDirtyAfterScoring && (
          <div className="mt-4 p-3 rounded-lg bg-amber-50 text-amber-900 border border-amber-200 text-xs flex items-center justify-between gap-3">
            <span className="flex items-center gap-2">
              <AlertTriangle className="w-4 h-4 text-amber-600 shrink-0" />
              The proposal was edited after evaluation. You must re-evaluate before saving.
            </span>
            <Button size="sm" variant="secondary" onClick={onReevaluate} className="shrink-0 text-xs">
              Re-evaluate Now
            </Button>
          </div>
        )}

        {/* Save error display */}
        {saveError && (
          <Alert variant="danger" title="Save Failed" className="mt-4">
            {saveError}
          </Alert>
        )}
      </Card>

      {/* 5. Visual Section-Level Overlap Overview */}
      {topMatch && <SectionCharts topMatch={topMatch} />}

      {/* 6. Top 5 Closest Historical Projects */}
      <div className="space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 border-b border-slate-200 pb-3">
          <div>
            <h3 className="text-base font-bold text-slate-900 flex items-center gap-2">
              <Layers className="w-4 h-4 text-indigo-600" />
              Top {topMatches.length} Closest Historical Projects
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Expand any project below to inspect section overlap status and side-by-side text comparisons.
            </p>
          </div>
          <span className="text-xs text-slate-400 font-mono">
            Candidate: &ldquo;{report.candidate_proposal_title.slice(0, 30)}...&rdquo;
          </span>
        </div>

        <div className="space-y-3">
          {topMatches.map((match, idx) => (
            <SimilarProjectCard
              key={match.historical_project_id || idx}
              match={match}
              rank={idx + 1}
              isTopMatch={idx === 0}
              aiExplanation={idx === 0 ? aiExplanation : null}
            />
          ))}
        </div>
      </div>
    </div>
  );
}
