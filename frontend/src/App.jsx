import React, { useState, useEffect, useCallback } from 'react';
import { Show, useAuth } from '@clerk/react';
import { Layout } from './components/layout/Layout';
import { DashboardPage } from './pages/DashboardPage';
import { EvaluatePage } from './pages/EvaluatePage';
import { HistoryPage } from './pages/HistoryPage';
import { ProposalDetailModal } from './components/history/ProposalDetailModal';
import { AuthGate } from './components/auth/AuthGate';
import { LoadingSpinner } from './components/ui/LoadingSpinner';
import { getHealth, getProposals, setAuthTokenProvider } from './services/api';

export function App() {
  const { isLoaded, isSignedIn, getToken, userId } = useAuth();

  const [currentTab, setCurrentTab] = useState('dashboard'); // 'dashboard' | 'evaluate' | 'history'
  const [healthData, setHealthData] = useState(null);
  const [healthLoading, setHealthLoading] = useState(true);

  // Recent proposals for dashboard preview
  const [recentProposals, setRecentProposals] = useState([]);
  const [proposalsLoading, setProposalsLoading] = useState(false);

  // Selected proposal for modal inspection
  const [selectedProjectId, setSelectedProjectId] = useState(null);

  // Register Clerk token provider immediately when auth state changes
  useEffect(() => {
    setAuthTokenProvider(() => (isSignedIn ? getToken() : Promise.resolve(null)));
  }, [isSignedIn, getToken]);

  const fetchHealthData = useCallback(async () => {
    setHealthLoading(true);
    try {
      const data = await getHealth();
      setHealthData(data);
    } catch {
      setHealthData({
        status: 'disconnected',
        reference_corpus_size: 600,
        submitted_proposals_count: 0,
        model_loaded: false,
        message: 'Could not connect to FastAPI backend.',
      });
    } finally {
      setHealthLoading(false);
    }
  }, []);

  const fetchRecentProposals = useCallback(async () => {
    if (!isSignedIn) {
      setRecentProposals([]);
      return;
    }
    setProposalsLoading(true);
    try {
      const data = await getProposals(5, 0);
      setRecentProposals(data.proposals || []);
    } catch {
      setRecentProposals([]);
    } finally {
      setProposalsLoading(false);
    }
  }, [isSignedIn]);

  // Load health on mount & refresh user-scoped data when Clerk auth state changes
  useEffect(() => {
    if (!isLoaded) return;

    setAuthTokenProvider(() => (isSignedIn ? getToken() : Promise.resolve(null)));
    fetchHealthData();

    if (isSignedIn) {
      fetchRecentProposals();
    } else {
      setRecentProposals([]);
      setSelectedProjectId(null);
      setCurrentTab('dashboard');
    }
  }, [isLoaded, isSignedIn, userId, getToken, fetchHealthData, fetchRecentProposals]);

  const handleProposalSaved = () => {
    fetchHealthData();
    fetchRecentProposals();
  };

  const handleViewDetails = (projectId) => {
    setSelectedProjectId(projectId);
  };

  const getPageMeta = () => {
    switch (currentTab) {
      case 'evaluate':
        return {
          title: 'Evaluate Academic Proposal',
          subtitle: 'Assess proposal novelty and generate multi-section explainable AI report',
        };
      case 'history':
        return {
          title: 'Submitted Proposal History',
          subtitle: 'Past evaluated proposals stored in your private workspace',
        };
      default:
        return {
          title: 'Dashboard Overview',
          subtitle: 'Corpus status, baseline metrics, and recent proposal novelty scores',
        };
    }
  };

  if (!isLoaded) {
    return (
      <div className="min-h-screen bg-slate-50 flex items-center justify-center">
        <LoadingSpinner text="Initializing authentication..." />
      </div>
    );
  }

  const meta = getPageMeta();

  return (
    <Show when="signed-in" fallback={<AuthGate healthData={healthData} />}>
      <Layout
        currentTab={currentTab}
        setCurrentTab={setCurrentTab}
        title={meta.title}
        subtitle={meta.subtitle}
        healthData={healthData}
        healthLoading={healthLoading}
        onRefreshHealth={fetchHealthData}
      >
        {currentTab === 'dashboard' && (
          <DashboardPage
            healthData={healthData}
            healthLoading={healthLoading}
            recentProposals={recentProposals}
            proposalsLoading={proposalsLoading}
            onNavigateTab={setCurrentTab}
            onViewDetails={handleViewDetails}
          />
        )}

        {currentTab === 'evaluate' && (
          <EvaluatePage
            onViewProposalDetails={(id) => {
              setSelectedProjectId(id);
              setCurrentTab('history');
            }}
            onProposalSaved={handleProposalSaved}
          />
        )}

        {currentTab === 'history' && (
          <HistoryPage
            selectedProjectId={selectedProjectId}
            onClearSelectedProject={() => setSelectedProjectId(null)}
            onNavigateTab={setCurrentTab}
          />
        )}

        {/* Global detail modal when selected from dashboard */}
        {currentTab === 'dashboard' && selectedProjectId && (
          <ProposalDetailModal
            projectId={selectedProjectId}
            isOpen={!!selectedProjectId}
            onClose={() => setSelectedProjectId(null)}
          />
        )}
      </Layout>
    </Show>
  );
}

export default App;
