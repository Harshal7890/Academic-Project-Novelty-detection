import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { ClerkProvider } from '@clerk/react';
import './index.css';
import App from './App.jsx';

const PUBLISHABLE_KEY = import.meta.env.VITE_CLERK_PUBLISHABLE_KEY;

function MissingClerkKeyNotice() {
  return (
    <div className="min-h-screen bg-slate-50 flex items-center justify-center p-6">
      <div className="max-w-lg w-full bg-white border border-slate-200 rounded-2xl shadow-sm p-6 space-y-4">
        <h1 className="text-lg font-bold text-slate-900">
          Clerk Configuration Required
        </h1>
        <p className="text-sm text-slate-600 leading-relaxed">
          Set <code className="px-1.5 py-0.5 rounded bg-slate-100 text-slate-800 font-mono text-xs">VITE_CLERK_PUBLISHABLE_KEY</code> in{' '}
          <code className="px-1.5 py-0.5 rounded bg-slate-100 text-slate-800 font-mono text-xs">frontend/.env</code>{' '}
          (see <code className="px-1.5 py-0.5 rounded bg-slate-100 text-slate-800 font-mono text-xs">frontend/.env.example</code>) and restart the Vite dev server.
        </p>
      </div>
    </div>
  );
}

createRoot(document.getElementById('root')).render(
  <StrictMode>
    {PUBLISHABLE_KEY ? (
      <ClerkProvider publishableKey={PUBLISHABLE_KEY} afterSignOutUrl="/">
        <App />
      </ClerkProvider>
    ) : (
      <MissingClerkKeyNotice />
    )}
  </StrictMode>,
);
