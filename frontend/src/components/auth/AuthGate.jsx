import React from 'react';
import { SignIn } from '@clerk/react';
import { GraduationCap, Sparkles, ShieldCheck, FileText, Database } from 'lucide-react';

export function AuthGate({ healthData }) {
  const isHealthy = healthData?.status === 'healthy';

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-950 via-indigo-950 to-slate-900 flex items-center justify-center p-4 sm:p-8">
      <div className="max-w-5xl w-full grid grid-cols-1 lg:grid-cols-2 gap-8 items-center">
        {/* Left column: Academic Platform Overview */}
        <div className="text-white space-y-6 px-2">
          <div className="inline-flex items-center gap-3">
            <div className="w-11 h-11 rounded-2xl bg-gradient-to-tr from-indigo-500 to-purple-500 flex items-center justify-center shadow-lg">
              <GraduationCap className="w-6 h-6 text-white" />
            </div>
            <div>
              <h1 className="text-xl font-bold tracking-tight">
                Academic Project Novelty Detection
              </h1>
              <p className="text-xs font-medium text-indigo-300 uppercase tracking-wider">
                Explainable AI Evaluation Platform
              </p>
            </div>
          </div>

          <div className="space-y-2">
            <h2 className="text-2xl sm:text-3xl font-black tracking-tight leading-tight">
              Evaluate proposal originality with transparent NLP evidence.
            </h2>
            <p className="text-sm text-slate-300 leading-relaxed">
              Sign in with your Clerk account to upload proposal PDFs, score novelty across eight academic sections, generate on-demand AI gap analyses, and maintain your private submission history.
            </p>
          </div>

          <div className="space-y-3 pt-1">
            <div className="flex items-start gap-3">
              <div className="w-8 h-8 rounded-lg bg-white/10 flex items-center justify-center shrink-0">
                <FileText className="w-4 h-4 text-indigo-300" />
              </div>
              <div>
                <div className="text-sm font-semibold text-white">Section-Wise PDF Auto-Fill</div>
                <div className="text-xs text-slate-300">
                  Upload a proposal PDF to populate all 8 canonical sections automatically.
                </div>
              </div>
            </div>

            <div className="flex items-start gap-3">
              <div className="w-8 h-8 rounded-lg bg-white/10 flex items-center justify-center shrink-0">
                <Sparkles className="w-4 h-4 text-purple-300" />
              </div>
              <div>
                <div className="text-sm font-semibold text-white">Hybrid Lexical + Semantic Scoring</div>
                <div className="text-xs text-slate-300">
                  Compare against {healthData?.reference_corpus_size ?? 600} reference projects with additive feature attribution.
                </div>
              </div>
            </div>

            <div className="flex items-start gap-3">
              <div className="w-8 h-8 rounded-lg bg-white/10 flex items-center justify-center shrink-0">
                <ShieldCheck className="w-4 h-4 text-emerald-300" />
              </div>
              <div>
                <div className="text-sm font-semibold text-white">Private Per-User Workspace</div>
                <div className="text-xs text-slate-300">
                  Saved evaluations and proposal history are isolated to your account.
                </div>
              </div>
            </div>
          </div>

          <div className="pt-2">
            <span
              className={`inline-flex items-center gap-2 px-3 py-1 rounded-full text-xs font-medium border ${
                isHealthy
                  ? 'bg-emerald-500/15 text-emerald-200 border-emerald-400/30'
                  : 'bg-amber-500/15 text-amber-200 border-amber-400/30'
              }`}
            >
              <Database className="w-3.5 h-3.5" />
              {isHealthy
                ? `Backend Connected (${healthData?.reference_corpus_size ?? 600} Reference Projects)`
                : 'Connecting to Backend API...'}
            </span>
          </div>
        </div>

        {/* Right column: Clerk Sign-In Widget */}
        <div className="flex justify-center lg:justify-end">
          <SignIn routing="hash" />
        </div>
      </div>
    </div>
  );
}
