import React, { useState } from 'react';
import {
  ChevronDown,
  ChevronUp,
  FileCheck,
  Tag,
  AlertTriangle,
  Sparkles,
  Layers,
  Quote,
} from 'lucide-react';
import { Badge } from '../ui/Badge';
import { formatPercent, getSectionLabel } from '../../utils/formatters';

const SECTION_SYNONYMS = {
  title: ['title', 'project title', 'project_title'],
  abstract: ['abstract', 'summary'],
  problem: ['problem', 'problem statement', 'problem_statement'],
  objectives: ['objectives', 'aims', 'goals'],
  methodology: ['methodology', 'proposed methodology', 'proposed_methodology'],
  dataset: ['dataset', 'datasets', 'dataset & benchmarks'],
  algorithm: ['algorithm', 'algorithms', 'algorithm model', 'algorithm_model', 'algorithms & models'],
  technology: ['technology', 'technologies', 'technology tools', 'technology_tools', 'technologies & tools'],
};

function findSectionAiInsight(aiExplanation, secKey) {
  const list = aiExplanation?.explanation?.section_overlap_explanation;
  if (!Array.isArray(list) || list.length === 0) return null;

  const aliases = SECTION_SYNONYMS[secKey] || [secKey];
  const labelLower = getSectionLabel(secKey).toLowerCase();

  for (const item of list) {
    const itemSec = (item.section || '').toLowerCase().trim();
    if (
      itemSec === secKey ||
      itemSec === labelLower ||
      aliases.some((a) => itemSec.includes(a) || a.includes(itemSec))
    ) {
      return item.analysis || null;
    }
  }
  return null;
}

function buildFallbackSectionReason(row, ev) {
  const merged = ev?.merged_terms || [];
  if (ev?.match_type === 'lexical' && merged.length > 0) {
    const names = merged
      .slice(0, 3)
      .map((m) => `"${m.term}"`)
      .join(', ');
    return `Shares key technical concepts (${names}) with the historical project.`;
  }
  if (ev?.match_type === 'semantic') {
    return 'Conceptual alignment detected across phrasing even where exact keywords differ.';
  }
  if (row.raw_similarity >= 0.3) {
    return 'High conceptual and structural similarity compared to the historical reference.';
  }
  if (row.raw_similarity >= 0.15) {
    return 'Moderate thematic overlap with partial differentiation in specifics.';
  }
  return 'Distinct technical approach with minimal direct overlap against this reference.';
}

export function SimilarProjectCard({ match, rank, isTopMatch = false, aiExplanation = null }) {
  const [isExpanded, setIsExpanded] = useState(isTopMatch);
  const [selectedSectionEvidence, setSelectedSectionEvidence] = useState(null);
  const [hoveredTerm, setHoveredTerm] = useState(null);
  const [pinnedTerm, setPinnedTerm] = useState(null);

  const effectiveActiveTerm = hoveredTerm || pinnedTerm;
  const similarityPct = Math.max(0, Math.min(100, 100 - (match.novelty_score_pct ?? 100)));

  const diffSummary = match.difference_summary || {
    high_overlap_sections: [],
    differentiating_sections: [],
  };

  const sectionEvidence = match.section_evidence || {};
  const rankedSections = match.ranked_sections || [];

  return (
    <div
      className={`rounded-xl border transition-all ${
        isTopMatch
          ? 'border-indigo-300 bg-white shadow-sm ring-1 ring-indigo-200'
          : 'border-slate-200 bg-white hover:border-slate-300'
      }`}
    >
      {/* Card Header */}
      <div
        onClick={() => setIsExpanded((prev) => !prev)}
        className="p-5 flex flex-col md:flex-row items-start md:items-center justify-between gap-4 cursor-pointer select-none"
      >
        <div className="flex items-start gap-3.5 min-w-0">
          <div
            className={`w-8 h-8 rounded-lg flex items-center justify-center font-bold text-xs shrink-0 ${
              isTopMatch
                ? 'bg-indigo-600 text-white'
                : 'bg-slate-100 text-slate-700'
            }`}
          >
            #{rank}
          </div>

          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2 mb-1">
              <span className="font-mono text-xs font-bold text-indigo-700 bg-indigo-50 px-2 py-0.5 rounded border border-indigo-100">
                {match.historical_project_id}
              </span>
              <span className="text-xs text-slate-500 font-medium">
                {match.historical_domain || 'General'}
              </span>
              {isTopMatch && (
                <Badge variant="indigo" size="sm">
                  Closest Historical Match
                </Badge>
              )}
            </div>

            <h4 className="text-base font-semibold text-slate-900 leading-snug">
              {match.historical_project_title}
            </h4>
          </div>
        </div>

        {/* Right Metric Pill & Toggle */}
        <div className="flex items-center gap-4 shrink-0 self-end md:self-auto">
          <div className="text-right">
            <div className="text-xs text-slate-500 font-medium">Estimated Novelty</div>
            <div className="text-lg font-black text-slate-900 font-mono">
              {formatPercent(match.novelty_score_pct)}
            </div>
            <div className="text-[11px] text-slate-500 font-medium">
              Match Similarity: {similarityPct.toFixed(1)}%
            </div>
            <div className="text-[11px] font-semibold text-indigo-600 mt-0.5">
              {match.novelty_category?.includes('Duplicate')
                ? 'Requires Faculty Review'
                : match.novelty_category || 'Novelty Assessment'}
            </div>
          </div>

          <button
            type="button"
            className="p-2 text-slate-400 hover:text-slate-600 rounded-lg hover:bg-slate-100 transition-colors"
            aria-label={isExpanded ? 'Collapse match details' : 'Expand match details'}
          >
            {isExpanded ? <ChevronUp className="w-5 h-5" /> : <ChevronDown className="w-5 h-5" />}
          </button>
        </div>
      </div>

      {/* Expanded Accordion Body */}
      {isExpanded && (
        <div className="px-5 pb-5 pt-2 border-t border-slate-100 space-y-5 text-sm text-slate-700">
          {/* Overlap & Differentiation Summary */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="p-3.5 rounded-lg bg-amber-50/70 border border-amber-200/70 text-xs">
              <div className="font-semibold text-amber-900 flex items-center gap-1.5 mb-1">
                <AlertTriangle className="w-4 h-4 text-amber-600" />
                High Overlap Sections (Similarity ≥ 0.30)
              </div>
              {diffSummary.high_overlap_sections && diffSummary.high_overlap_sections.length > 0 ? (
                <div className="flex flex-wrap gap-1.5 mt-2">
                  {diffSummary.high_overlap_sections.map((sec) => (
                    <span
                      key={sec}
                      className="px-2 py-0.5 rounded-md bg-amber-100 text-amber-800 font-medium"
                    >
                      {getSectionLabel(sec)}
                    </span>
                  ))}
                </div>
              ) : (
                <p className="text-amber-700 mt-1">No sections exceed the high similarity threshold.</p>
              )}
            </div>

            <div className="p-3.5 rounded-lg bg-emerald-50/70 border border-emerald-200/70 text-xs">
              <div className="font-semibold text-emerald-900 flex items-center gap-1.5 mb-1">
                <Sparkles className="w-4 h-4 text-emerald-600" />
                Differentiating Sections (Similarity &lt; 0.15)
              </div>
              {diffSummary.differentiating_sections && diffSummary.differentiating_sections.length > 0 ? (
                <div className="flex flex-wrap gap-1.5 mt-2">
                  {diffSummary.differentiating_sections.map((sec) => (
                    <span
                      key={sec}
                      className="px-2 py-0.5 rounded-md bg-emerald-100 text-emerald-800 font-medium"
                    >
                      {getSectionLabel(sec)}
                    </span>
                  ))}
                </div>
              ) : (
                <p className="text-emerald-700 mt-1">
                  Candidate shares baseline methodology across most sections.
                </p>
              )}
            </div>
          </div>

          {/* Simplified Section Overlap & AI Insights Summary */}
          {rankedSections.length > 0 && (
            <div>
              <div className="flex items-center justify-between mb-2">
                <h5 className="text-xs font-bold uppercase tracking-wider text-slate-500 flex items-center gap-1.5">
                  <Layers className="w-3.5 h-3.5 text-indigo-500" />
                  Section Overlap Summary
                </h5>
                <span className="text-[11px] text-slate-400">
                  Click any row to inspect side-by-side text
                </span>
              </div>
              <div className="overflow-x-auto rounded-lg border border-slate-200">
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-50 text-slate-600 font-semibold border-b border-slate-200">
                    <tr>
                      <th className="py-2.5 px-3 w-44">Section</th>
                      <th className="py-2.5 px-3 w-40">Status</th>
                      <th className="py-2.5 px-3">Why It Scored This Way</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-normal">
                    {rankedSections.map((row) => {
                      const evidence = sectionEvidence[row.section];
                      const isSelected = selectedSectionEvidence === row.section;
                      const aiReason = findSectionAiInsight(aiExplanation, row.section);
                      const reasonText = aiReason || buildFallbackSectionReason(row, evidence);

                      let statusVariant = 'success';
                      let statusLabel = 'Novel';
                      if (row.raw_similarity >= 0.3) {
                        statusVariant = 'danger';
                        statusLabel = 'High Overlap';
                      } else if (row.raw_similarity >= 0.15) {
                        statusVariant = 'warning';
                        statusLabel = 'Moderate Overlap';
                      }

                      return (
                        <tr
                          key={row.section}
                          onClick={() => {
                            setSelectedSectionEvidence(isSelected ? null : row.section);
                            setHoveredTerm(null);
                            setPinnedTerm(null);
                          }}
                          className={`hover:bg-slate-50 cursor-pointer transition-colors ${
                            isSelected ? 'bg-indigo-50/60' : ''
                          }`}
                        >
                          <td className="py-2.5 px-3 font-semibold text-slate-900 align-top">
                            {getSectionLabel(row.section)}
                          </td>
                          <td className="py-2.5 px-3 align-top">
                            <Badge variant={statusVariant} size="sm" dot>
                              {statusLabel}
                            </Badge>
                          </td>
                          <td className="py-2.5 px-3 text-slate-600 leading-relaxed">
                            {reasonText}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* Section Evidence Snippets (Candidate vs Historical) */}
          <div>
            <h5 className="text-xs font-bold uppercase tracking-wider text-slate-500 mb-2 flex items-center gap-1.5">
              <Quote className="w-3.5 h-3.5 text-indigo-500" />
              Source-Verified Snippets & Shared Informative Terms
            </h5>

            {/* Section tabs for evidence */}
            <div className="flex flex-wrap gap-1.5 mb-3">
              {Object.keys(sectionEvidence).map((secKey) => {
                const isActive = (selectedSectionEvidence || 'abstract') === secKey;
                const tabEv = sectionEvidence[secKey];
                const tabMatchType = tabEv?.match_type || (tabEv?.shared_terms?.length > 0 ? 'lexical' : 'none');

                return (
                  <button
                    key={secKey}
                    type="button"
                    onClick={() => {
                      setSelectedSectionEvidence(secKey);
                      setHoveredTerm(null);
                      setPinnedTerm(null);
                    }}
                    className={`inline-flex items-center gap-1.5 px-2.5 py-1 text-xs rounded-lg transition-all cursor-pointer font-medium ${
                      isActive
                        ? 'bg-indigo-600 text-white shadow-2xs'
                        : 'bg-slate-100 text-slate-600 hover:bg-slate-200'
                    }`}
                  >
                    {tabMatchType !== 'none' && (
                      <span
                        className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                          isActive
                            ? 'bg-white'
                            : tabMatchType === 'semantic'
                            ? 'bg-purple-500'
                            : 'bg-indigo-500'
                        }`}
                      />
                    )}
                    <span>{getSectionLabel(secKey)}</span>
                  </button>
                );
              })}
            </div>

            {/* Unified Side-by-Side Comparison View */}
            {(() => {
              const activeSec = selectedSectionEvidence || 'abstract';
              const ev = sectionEvidence[activeSec];
              if (!ev) {
                return (
                  <div className="p-4 rounded-lg bg-slate-50 border border-slate-200 text-xs text-slate-500">
                    No evidence record available for{' '}
                    <strong className="text-slate-700">{getSectionLabel(activeSec)}</strong>.
                  </div>
                );
              }

              const mergedTerms = ev.merged_terms || [];
              const snippets = ev.snippets || [];
              const matchType =
                ev.match_type || (mergedTerms.length > 0 || (ev.shared_terms?.length ?? 0) > 0 ? 'lexical' : 'none');

              const renderHighlightedText = (text, highlights = []) => {
                if (!text) {
                  return (
                    <span className="italic text-slate-400">
                      No text recorded for this section.
                    </span>
                  );
                }
                if (!highlights || highlights.length === 0) {
                  return <span>{text}</span>;
                }

                const sorted = [...highlights].sort((a, b) => a.start - b.start);
                const nodes = [];
                let cursor = 0;

                sorted.forEach((hl, idx) => {
                  const start = Math.max(0, hl.start);
                  const end = Math.min(text.length, hl.end);
                  if (start < cursor || start >= end) return;

                  if (start > cursor) {
                    nodes.push(<span key={`plain-${idx}`}>{text.slice(cursor, start)}</span>);
                  }

                  const isEmphasized = effectiveActiveTerm && hl.term === effectiveActiveTerm;
                  const isDimmed = effectiveActiveTerm && hl.term !== effectiveActiveTerm;
                  const isSemantic = hl.match_type === 'semantic';

                  let markClasses = isSemantic
                    ? 'bg-purple-100/90 text-purple-950 border-b-2 border-purple-400'
                    : 'bg-indigo-100/90 text-indigo-950 border-b-2 border-indigo-400';

                  if (isEmphasized) {
                    markClasses = isSemantic
                      ? 'bg-purple-600 text-white ring-2 ring-purple-300 shadow-2xs'
                      : 'bg-indigo-600 text-white ring-2 ring-indigo-300 shadow-2xs';
                  } else if (isDimmed) {
                    markClasses = 'bg-slate-100 text-slate-700';
                  }

                  nodes.push(
                    <mark
                      key={`hl-${idx}`}
                      title={`${hl.term}${hl.contribution > 0 ? ` (${hl.contribution.toFixed(4)})` : ''}`}
                      className={`px-1 py-0.5 rounded font-medium transition-colors ${markClasses}`}
                    >
                      {text.slice(start, end)}
                    </mark>
                  );
                  cursor = end;
                });

                if (cursor < text.length) {
                  nodes.push(<span key="plain-tail">{text.slice(cursor)}</span>);
                }
                return <>{nodes}</>;
              };

              // Fallback pairs if older response only had shared_terms without snippets
              const displaySnippets =
                snippets.length > 0
                  ? snippets
                  : [
                      {
                        candidate_snippet: ev.candidate_text || '',
                        historical_snippet: ev.historical_text || '',
                        match_type: matchType === 'semantic' ? 'semantic' : 'lexical',
                        semantic_score: null,
                        candidate_highlights: [],
                        historical_highlights: [],
                      },
                    ];

              return (
                <div className="rounded-xl border border-slate-200 bg-slate-50/50 p-4 space-y-3 text-xs">
                  {/* Top Merged Terms / Match Status Header */}
                  <div className="flex flex-col gap-2 border-b border-slate-200/80 pb-3">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="font-semibold text-slate-900">
                          {getSectionLabel(activeSec)} Comparison
                        </span>
                        {matchType === 'lexical' && (
                          <Badge variant="indigo" size="sm" dot>
                            Lexical Match
                          </Badge>
                        )}
                        {matchType === 'semantic' && (
                          <Badge variant="purple" size="sm" dot>
                            Semantic Match
                          </Badge>
                        )}
                        {matchType === 'none' && (
                          <Badge variant="success" size="sm">
                            No direct overlap — novel approach
                          </Badge>
                        )}
                      </div>

                      {mergedTerms.length > 0 && (
                        <span className="text-[11px] text-slate-400">
                          Hover or click a badge to highlight in text
                        </span>
                      )}
                    </div>

                    {/* Interactive Merged Phrase Badges */}
                    {mergedTerms.length > 0 && (
                      <div className="flex flex-wrap gap-1.5 pt-0.5">
                        {mergedTerms.map((mt, idx) => {
                          const isSelected = effectiveActiveTerm === mt.term;
                          const isSem = mt.match_type === 'semantic';
                          const isSyn = mt.match_type === 'synonym';

                          return (
                            <button
                              key={`${mt.term}-${idx}`}
                              type="button"
                              onMouseEnter={() => setHoveredTerm(mt.term)}
                              onMouseLeave={() => setHoveredTerm(null)}
                              onClick={() =>
                                setPinnedTerm((prev) => (prev === mt.term ? null : mt.term))
                              }
                              className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11px] font-medium border transition-all cursor-pointer ${
                                isSelected
                                  ? isSem
                                    ? 'bg-purple-600 text-white border-purple-700 shadow-2xs'
                                    : 'bg-indigo-600 text-white border-indigo-700 shadow-2xs'
                                  : isSem
                                  ? 'bg-purple-50 text-purple-800 border-purple-200 hover:bg-purple-100'
                                  : 'bg-white text-slate-800 border-slate-200 hover:border-indigo-300 hover:bg-indigo-50/50'
                              }`}
                            >
                              <Tag className="w-3 h-3 shrink-0 opacity-75" />
                              <span>
                                {isSem ? mt.term.replace(/\s*\(\d+\.\d+\)$/, '') : mt.term}
                              </span>
                              {isSyn && (
                                <span
                                  className={`text-[10px] ${
                                    isSelected ? 'text-white/90' : 'text-slate-500'
                                  }`}
                                >
                                  (Synonym)
                                </span>
                              )}
                            </button>
                          );
                        })}
                      </div>
                    )}
                  </div>

                  {/* Unified Side-by-Side Snippets */}
                  <div className="space-y-3">
                    {displaySnippets.map((sg, idx) => (
                      <div key={idx} className="space-y-2">
                        {sg.match_type === 'semantic' && (
                          <div className="flex items-center justify-between">
                            <span className="inline-flex items-center gap-1.5 text-[11px] font-medium text-purple-700 bg-purple-50 border border-purple-200 px-2 py-0.5 rounded-md">
                              <Sparkles className="w-3 h-3" />
                              Semantic Match
                            </span>
                          </div>
                        )}

                        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                          <div className="p-3 rounded-lg bg-white border border-slate-200">
                            <div className="text-[10px] font-bold uppercase tracking-wider text-indigo-700 mb-1.5">
                              Candidate Proposal
                            </div>
                            <p className="text-slate-700 leading-relaxed whitespace-pre-wrap">
                              {renderHighlightedText(sg.candidate_snippet, sg.candidate_highlights)}
                            </p>
                          </div>

                          <div className="p-3 rounded-lg bg-white border border-slate-200">
                            <div className="text-[10px] font-bold uppercase tracking-wider text-purple-700 mb-1.5">
                              Historical Project ({match.historical_project_id})
                            </div>
                            <p className="text-slate-700 leading-relaxed whitespace-pre-wrap">
                              {renderHighlightedText(sg.historical_snippet, sg.historical_highlights)}
                            </p>
                          </div>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              );
            })()}
          </div>
        </div>
      )}
    </div>
  );
}
