import React, { useState } from 'react';
import { useAuth } from '../AuthContext';
import { api } from '../api/client';

export default function AuthPage() {
  const [isLogin, setIsLogin] = useState(true);
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [displayName, setDisplayName] = useState('');
  const [inviteCode, setInviteCode] = useState('');
  const [error, setError] = useState('');
  const { setUser } = useAuth();

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError('');
    try {
      if (isLogin) {
        const u = await api.login({ email, password });
        setUser(u);
      } else {
        const u = await api.register({ email, password, display_name: displayName, invite_code: inviteCode });
        setUser(u);
      }
    } catch (err: any) {
      setError(err.message || 'Authentication failed');
    }
  };

  return (
    <div className="min-h-screen flex items-center justify-center bg-slate-50 p-4">
      <div className="bg-white p-6 sm:p-8 rounded-xl shadow-xs max-w-md w-full border border-slate-200">
        <h2 className="text-2xl font-bold mb-4 text-slate-900">{isLogin ? 'Login to Coach' : 'Create an Account'}</h2>
        <p className="text-sm text-slate-600 mb-4">
          AI Interview Coach runs realistic, adaptive mock interviews for Product Manager roles and gives you scored feedback. Creating an account needs an invite code.
        </p>
        {error && (
          <div role="alert" className="rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-700 mb-4">
            {error}
          </div>
        )}
        <form onSubmit={handleSubmit} className="space-y-4">
          {!isLogin && (
            <div>
              <label htmlFor="auth-display-name" className="block text-xs font-semibold uppercase text-slate-600 mb-1">
                Display Name
              </label>
              <input
                id="auth-display-name"
                type="text"
                placeholder="Candidate Name"
                value={displayName}
                onChange={e => setDisplayName(e.target.value)}
                className="w-full border border-slate-300 p-2.5 rounded-lg text-sm focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500 focus-visible:ring-2 focus-visible:ring-indigo-600"
              />
            </div>
          )}
          {!isLogin && (
            <div>
              <label htmlFor="auth-invite" className="block text-xs font-semibold uppercase text-slate-600 mb-1">
                Invite Code
              </label>
              <input
                id="auth-invite"
                type="text"
                placeholder="Invite code (shared with you by the project owner)"
                value={inviteCode}
                onChange={e => { setInviteCode(e.target.value); setError(''); }}
                className="w-full border border-slate-300 p-2.5 rounded-lg text-sm focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500 focus-visible:ring-2 focus-visible:ring-indigo-600"
                required
              />
            </div>
          )}
          <div>
            <label htmlFor="auth-email" className="block text-xs font-semibold uppercase text-slate-600 mb-1">
              Email Address
            </label>
            <input
              id="auth-email"
              type="email"
              placeholder="candidate@example.com"
              value={email}
              onChange={e => setEmail(e.target.value)}
              className="w-full border border-slate-300 p-2.5 rounded-lg text-sm focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500 focus-visible:ring-2 focus-visible:ring-indigo-600"
              required
            />
          </div>
          <div>
            <label htmlFor="auth-password" className="block text-xs font-semibold uppercase text-slate-600 mb-1">
              Password
            </label>
            <input
              id="auth-password"
              type="password"
              placeholder="••••••••"
              value={password}
              onChange={e => setPassword(e.target.value)}
              className="w-full border border-slate-300 p-2.5 rounded-lg text-sm focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500 focus-visible:ring-2 focus-visible:ring-indigo-600"
              required
              minLength={8}
            />
          </div>
          <button
            type="submit"
            className="w-full bg-indigo-600 text-white font-semibold py-3 rounded-lg hover:bg-indigo-700 transition shadow-sm min-h-[44px] focus-visible:ring-2 focus-visible:ring-indigo-600 focus-visible:ring-offset-2"
          >
            {isLogin ? 'Login' : 'Register'}
          </button>
        </form>
        <div className="mt-4 text-center">
          <button
            type="button"
            onClick={() => setIsLogin(!isLogin)}
            className="text-sm text-indigo-600 hover:text-indigo-800 underline p-1 rounded focus-visible:ring-2 focus-visible:ring-indigo-600"
          >
            {isLogin ? 'Need an account? Register' : 'Have an account? Login'}
          </button>
        </div>
      </div>
    </div>
  );
}

