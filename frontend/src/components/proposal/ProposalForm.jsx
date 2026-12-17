import React, { useRef, useState } from 'react';
import { Sparkles, RotateCcw, AlertCircle, BookOpen, SlidersHorizontal, UploadCloud, FileUp, X } from 'lucide-react';
import { Card } from '../ui/Card';
import { Button } from '../ui/Button';
import { Alert } from '../ui/Alert';
import { Badge } from '../ui/Badge';
import { SECTION_CONFIG, SAMPLE_PROPOSALS, getSectionLabel } from '../../utils/formatters';
import { parseProposalPdf } from '../../services/api';

const MAX_PDF_BYTES = 10 * 1024 * 1024;

export function ProposalForm({
  formData,
  pdfStatus = null,
  onChange,
  onReset,
  onLoadSample,
  onApplyParsedPdf,
  onSubmit,
  loading,
  error,
  isDirtyAfterScoring,
  hasScored,
}) {
  const [fieldErrors, setFieldErrors] = useState({});
  const [activeSampleIndex, setActiveSampleIndex] = useState(0);
  const [isDraggingPdf, setIsDraggingPdf] = useState(false);
  const [pdfParsing, setPdfParsing] = useState(false);
  const [pdfError, setPdfError] = useState(null);
  const [summaryDismissed, setSummaryDismissed] = useState(false);
  const fileInputRef = useRef(null);

  const showProposalFields = Boolean(pdfStatus || formData._isSample);

  const validate = () => {
    const errors = {};
    for (const sec of SECTION_CONFIG) {
      if (sec.required) {
        const val = (formData[sec.key] || '').trim();
        if (!val) {
          errors[sec.key] = `${sec.label} is required.`;
        } else if (val.length < sec.minLength) {
          errors[sec.key] = `${sec.label} must be at least ${sec.minLength} characters (currently ${val.length}).`;
        }
      }
    }
    setFieldErrors(errors);
    return Object.keys(errors).length === 0;
  };

  const handleSubmit = (e) => {
    e.preventDefault();
    if (validate()) {
      onSubmit();
    }
  };

  const handleFieldChange = (key, value) => {
    onChange(key, value);
    if (fieldErrors[key]) {
      setFieldErrors((prev) => {
        const copy = { ...prev };
        delete copy[key];
        return copy;
      });
    }
  };

  const handleSampleSelect = (e) => {
    const idx = parseInt(e.target.value, 10);
    setActiveSampleIndex(idx);
    onLoadSample(SAMPLE_PROPOSALS[idx].data);
    setFieldErrors({});
    setPdfError(null);
    setSummaryDismissed(false);
  };

  const handleResetClick = () => {
    setPdfError(null);
    setSummaryDismissed(false);
    setFieldErrors({});
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
    onReset();
  };

  const handlePdfFile = async (file) => {
    if (!file) return;
    setPdfError(null);

    if (!file.name.toLowerCase().endsWith('.pdf')) {
      if (onApplyParsedPdf) onApplyParsedPdf(null, null);
      setPdfError('Invalid file type. Please upload a .pdf document.');
      return;
    }
    if (file.size === 0) {
      if (onApplyParsedPdf) onApplyParsedPdf(null, null);
      setPdfError('The selected PDF file is empty.');
      return;
    }
    if (file.size > MAX_PDF_BYTES) {
      if (onApplyParsedPdf) onApplyParsedPdf(null, null);
      setPdfError('PDF exceeds the 10 MB size limit. Please upload a smaller file.');
      return;
    }

    setPdfParsing(true);
    try {
      const result = await parseProposalPdf(file);
      const parsedMeta = {
        filename: result.filename || file.name,
        extractionMethod: result.extraction_method,
        extractedCount: result.extracted_count ?? 0,
        totalSections: result.total_sections ?? 8,
        missingSections: result.missing_sections || [],
        modelUsed: result.model_used || null,
        warning: result.warning || null,
        hasExtractedDomain: Boolean((result.sections?.domain || '').trim()),
      };
      if (onApplyParsedPdf && result?.sections) {
        onApplyParsedPdf(result.sections, parsedMeta);
      }
      setFieldErrors({});
      setSummaryDismissed(false);
    } catch (err) {
      if (onApplyParsedPdf) onApplyParsedPdf(null, null);
      setPdfError(err.message || 'Failed to parse PDF proposal.');
    } finally {
      setPdfParsing(false);
      if (fileInputRef.current) {
        fileInputRef.current.value = '';
      }
    }
  };

  const handleFileInputChange = (e) => {
    const file = e.target.files?.[0];
    if (file) {
      handlePdfFile(file);
    }
  };

  const handleDragOver = (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (!pdfParsing) {
      setIsDraggingPdf(true);
    }
  };

  const handleDragLeave = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDraggingPdf(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDraggingPdf(false);
    if (pdfParsing) return;
    const file = e.dataTransfer?.files?.[0];
    if (file) {
      handlePdfFile(file);
    }
  };

  return (
    <form onSubmit={handleSubmit} className="space-y-6">
      {/* Top action / toolbar card */}
      <Card className="bg-gradient-to-r from-slate-900 via-indigo-950 to-slate-900 text-white border-slate-800">
        <div className="flex flex-col lg:flex-row items-start lg:items-center justify-between gap-4">
          <div className="space-y-1">
            <div className="flex items-center gap-2">
              <Badge variant="indigo" size="sm" dot>
                8-Section Proposal Input
              </Badge>
              <span className="px-2 py-0.5 rounded-full text-[11px] font-medium bg-emerald-500/20 text-emerald-300 border border-emerald-400/30">
                Two-Tier Hybrid Architecture (Top 50 Shortlist &bull; α=0.60)
              </span>
              {formData._isSample && (
                <span className="px-2 py-0.5 rounded-full text-[11px] font-medium bg-amber-500/20 text-amber-300 border border-amber-400/30">
                  Demo Sample Preloaded
                </span>
              )}
            </div>
            <h3 className="text-base sm:text-lg font-bold text-white">
              Candidate Academic Proposal Details
            </h3>
            <p className="text-xs text-slate-300">
              Provide project details across all eight required academic sections to calculate novelty against the historical corpus.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2.5 w-full lg:w-auto">
            {/* Sample Selector */}
            <div className="flex items-center gap-2">
              <BookOpen className="w-4 h-4 text-indigo-400 hidden sm:block" />
              <select
                aria-label="Load demonstration sample proposal"
                value={activeSampleIndex}
                onChange={handleSampleSelect}
                className="bg-slate-800 text-slate-200 text-xs rounded-lg px-2.5 py-2 border border-slate-700 focus:outline-hidden focus:border-indigo-400 cursor-pointer"
              >
                {SAMPLE_PROPOSALS.map((s, idx) => (
                  <option key={s.name} value={idx}>
                    Preset: {s.name}
                  </option>
                ))}
              </select>
            </div>

            <Button
              type="button"
              variant="secondary"
              size="sm"
              icon={RotateCcw}
              onClick={handleResetClick}
              className="bg-slate-800/80 text-slate-200 border-slate-700 hover:bg-slate-700 hover:text-white"
            >
              Reset
            </Button>

            <Button
              type="submit"
              variant="primary"
              size="md"
              icon={Sparkles}
              loading={loading}
              disabled={!showProposalFields || pdfParsing}
              className="bg-indigo-500 hover:bg-indigo-600 text-white font-semibold shadow-md"
            >
              {loading ? 'Evaluating...' : 'Evaluate Novelty'}
            </Button>
          </div>
        </div>
      </Card>

      {/* Active Scoring Engine Banner (Two-Tier Hybrid Architecture) */}
      <div className="bg-white rounded-xl border border-slate-200/90 px-4 py-3 shadow-2xs flex flex-col sm:flex-row sm:items-center justify-between gap-2">
        <div className="flex items-center gap-2.5">
          <SlidersHorizontal className="w-4 h-4 text-indigo-600 shrink-0" />
          <div className="text-xs text-slate-700">
            <strong className="font-semibold text-slate-900">Active Engine: Two-Tier Tuned Hybrid (α=0.60)</strong>
            <span className="text-slate-500 ml-1.5">
              — Shortlists top 50 lexical candidates via TF-IDF, then scores across both 60% Lexical and 40% Dense Semantic (all-MiniLM-L6-v2) channels.
            </span>
          </div>
        </div>
        <Badge variant="success" size="sm" dot>
          Calibrated Best Model
        </Badge>
      </div>
      {/* Dirty Warning if scored and edited */}
      {hasScored && isDirtyAfterScoring && (
        <Alert variant="warning" title="Proposal Modified Since Last Evaluation">
          You made changes to the proposal fields. The previous evaluation report is invalidated.
          Please click <strong>Evaluate Novelty</strong> again to refresh the analysis before saving.
        </Alert>
      )}

      {/* Global API error alert */}
      {error && (
        <Alert variant="danger" title="Evaluation Request Failed">
          {error}
        </Alert>
      )}

      {/* PDF Drag-and-Drop / Auto-Populate Banner */}
      <div
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        className={`rounded-xl border-2 border-dashed transition-all p-4 sm:p-5 ${
          isDraggingPdf
            ? 'border-indigo-500 bg-indigo-50/70'
            : 'border-slate-300 bg-slate-50/70 hover:border-indigo-400 hover:bg-indigo-50/30'
        }`}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept=".pdf,application/pdf"
          onChange={handleFileInputChange}
          className="hidden"
          aria-label="Upload proposal PDF file"
        />

        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div className="flex items-start gap-3">
            <div className="w-10 h-10 rounded-lg bg-indigo-100 text-indigo-600 flex items-center justify-center shrink-0">
              <UploadCloud className="w-5 h-5" />
            </div>
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <h4 className="text-sm font-semibold text-slate-900">
                  Import Proposal from PDF
                </h4>
                <Badge variant="neutral" size="sm">
                  Max 10 MB
                </Badge>
              </div>
              <p className="text-xs text-slate-500 mt-0.5">
                Drag and drop your academic proposal PDF here or click <strong>Upload PDF</strong> to auto-fill all proposal sections below. Review the filled fields and click <strong>Evaluate Novelty</strong>.
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <Button
              type="button"
              variant="secondary"
              size="sm"
              icon={FileUp}
              loading={pdfParsing}
              onClick={() => fileInputRef.current?.click()}
            >
              {pdfParsing ? 'Extracting Sections...' : 'Upload PDF'}
            </Button>
          </div>
        </div>

        {pdfError && (
          <div className="mt-3">
            <Alert variant="danger" title="PDF Extraction Failed">
              {pdfError}
            </Alert>
          </div>
        )}

        {pdfStatus && !summaryDismissed && (
          <div className="mt-3 pt-3 border-t border-slate-200/80 flex flex-col gap-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2">
                <Badge
                  variant={pdfStatus.missingSections.length === 0 ? 'success' : 'warning'}
                  size="sm"
                  dot
                >
                  {pdfStatus.extractedCount} / {pdfStatus.totalSections} sections extracted
                </Badge>
                <Badge variant="indigo" size="sm">
                  {pdfStatus.extractionMethod === 'hybrid_llm'
                    ? `Hybrid AI (${pdfStatus.modelUsed || 'qwen/qwen3.8-27b'})`
                    : 'Deterministic Parser'}
                </Badge>
                <span className="text-xs text-slate-600 font-medium truncate max-w-xs" title={pdfStatus.filename}>
                  {pdfStatus.filename}
                </span>
              </div>

              <button
                type="button"
                onClick={() => setSummaryDismissed(true)}
                className="text-slate-400 hover:text-slate-600 p-1 rounded cursor-pointer"
                aria-label="Dismiss PDF parse summary"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>

            {pdfStatus.missingSections.length > 0 && (
              <p className="text-xs text-amber-800 bg-amber-50 border border-amber-200/80 rounded-lg px-3 py-1.5">
                <strong>Needs manual review:</strong>{' '}
                {pdfStatus.missingSections.map((key) => getSectionLabel(key)).join(', ')}.
              </p>
            )}

            {pdfStatus.warning && (
              <p className="text-xs text-slate-600">
                {pdfStatus.warning}
              </p>
            )}
          </div>
        )}
      </div>

      {/* Input Sections & Bottom Action Bar (Revealed only after PDF import or sample load) */}
      {showProposalFields && (
        <>
          <div className="space-y-5">
            {SECTION_CONFIG.map((sec, index) => {
              const val = formData[sec.key] || '';
              const hasError = !!fieldErrors[sec.key];
              const isShort = sec.rows === 1;

              return (
                <div
                  key={sec.key}
                  className={`bg-white rounded-xl border transition-all p-5 shadow-2xs ${
                    hasError
                      ? 'border-rose-300 ring-1 ring-rose-300'
                      : 'border-slate-200/90 focus-within:border-indigo-500 focus-within:ring-1 focus-within:ring-indigo-500'
                  }`}
                >
                  <div className="flex flex-wrap items-center justify-between gap-2 mb-1.5">
                    <label
                      htmlFor={sec.key}
                      className="text-sm font-semibold text-slate-900 flex items-center gap-1.5"
                    >
                      <span className="w-5 h-5 rounded-md bg-slate-100 text-slate-600 text-xs flex items-center justify-center font-bold">
                        {index + 1}
                      </span>
                      {sec.label}
                      {sec.required && <span className="text-rose-500 text-sm">*</span>}
                    </label>

                    <div className="flex items-center gap-2">
                      {pdfStatus && val.trim() && (sec.key !== 'domain' || pdfStatus.hasExtractedDomain) && (
                        <Badge variant="success" size="sm">
                          Auto-filled
                        </Badge>
                      )}
                      {pdfStatus?.missingSections?.includes(sec.key) && !val.trim() && (
                        <Badge variant="warning" size="sm">
                          Needs review
                        </Badge>
                      )}
                      <div className="text-[11px] text-slate-400 font-mono">
                        {val.length} chars
                        {sec.minLength > 0 && ` (min ${sec.minLength})`}
                      </div>
                    </div>
                  </div>

                  {sec.hint && (
                    <p className="text-xs text-slate-500 mb-2.5">{sec.hint}</p>
                  )}

                  {isShort ? (
                    <input
                      id={sec.key}
                      name={sec.key}
                      type="text"
                      value={val}
                      placeholder={sec.placeholder}
                      onChange={(e) => handleFieldChange(sec.key, e.target.value)}
                      className={`w-full px-3.5 py-2.5 rounded-lg text-sm text-slate-900 border transition-colors focus:outline-hidden ${
                        hasError
                          ? 'border-rose-300 bg-rose-50/20'
                          : 'border-slate-300 bg-slate-50/40 focus:bg-white focus:border-indigo-500'
                      }`}
                    />
                  ) : (
                    <textarea
                      id={sec.key}
                      name={sec.key}
                      rows={sec.rows}
                      value={val}
                      placeholder={sec.placeholder}
                      onChange={(e) => handleFieldChange(sec.key, e.target.value)}
                      className={`w-full px-3.5 py-2.5 rounded-lg text-sm text-slate-900 border transition-colors focus:outline-hidden leading-relaxed ${
                        hasError
                          ? 'border-rose-300 bg-rose-50/20'
                          : 'border-slate-300 bg-slate-50/40 focus:bg-white focus:border-indigo-500'
                      }`}
                    />
                  )}

                  {hasError && (
                    <p className="mt-1.5 text-xs text-rose-600 flex items-center gap-1 font-medium">
                      <AlertCircle className="w-3.5 h-3.5" />
                      {fieldErrors[sec.key]}
                    </p>
                  )}
                </div>
              );
            })}
          </div>

          {/* Bottom evaluation button & notice */}
          <div className="flex flex-col sm:flex-row items-center justify-between gap-4 p-5 bg-white rounded-xl border border-slate-200">
            <div className="text-xs text-slate-500 leading-normal max-w-lg">
              <strong className="text-slate-700">Notice:</strong> Clicking Evaluate Novelty calculates
              similarity against the 600 reference projects and returns the XAI report. It{' '}
              <strong className="text-slate-700">does not save</strong> your proposal to the database
              until you review and explicitly click "Save Proposal".
            </div>

            <Button
              type="submit"
              variant="primary"
              size="lg"
              icon={Sparkles}
              loading={loading}
              className="w-full sm:w-auto"
            >
              {loading ? 'Analyzing Novelty...' : 'Evaluate Proposal'}
            </Button>
          </div>
        </>
      )}
    </form>
  );
}
