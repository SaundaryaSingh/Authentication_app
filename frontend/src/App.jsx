import React, { useState } from 'react';

const API_BASE_URL = 'http://127.0.0.1:8000';

function App() {
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [user, setUser] = useState(null);
  const [loading, setLoading] = useState(false);
  const [toast, setToast] = useState({ show: false, message: '', isError: true });

  const showToast = (message, isError = true) => {
    setToast({ show: true, message, isError });
    setTimeout(() => {
      setToast({ show: false, message: '', isError: true });
    }, 3000);
  };

  const handleLogin = async (e) => {
    e.preventDefault();
    if (!username || !password) {
      showToast('Please fill in all fields');
      return;
    }

    setLoading(true);

    try {
      const response = await fetch(`${API_BASE_URL}/api/auth/login`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ username, password }),
      });

      const data = await response.json();

      if (response.ok) {
        showToast('Login verification complete!', false);
        setTimeout(() => {
          setUser(data.user);
          setLoading(false);
        }, 500);
      } else {
        showToast(data.detail || 'Invalid credentials');
        setLoading(false);
      }
    } catch (err) {
      showToast('Cannot connect to auth server');
      setLoading(false);
    }
  };

  const handleLogout = () => {
    setUser(null);
    setUsername('');
    setPassword('');
  };

  // Login View
  const renderLogin = () => (
    <div className="container">
      <div className="logo-container">
        <div className="logo-icon">
          {/* Shield Lock Icon */}
          <svg fill="none" stroke="currentColor" strokeWidth="1.5" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
            <path strokeLinecap="round" strokeLinejoin="round" d="M16.5 10.5V6.75a4.5 4.5 0 10-9 0v3.75m-.75 11.25h10.5a2.25 2.25 0 002.25-2.25v-6.75a2.25 2.25 0 00-2.25-2.25H6.75a2.25 2.25 0 00-2.25 2.25v6.75a2.25 2.25 0 002.25 2.25z" />
          </svg>
        </div>
        <h1 className="title">AEGIS SYSTEM</h1>
        <p className="subtitle">Modular Access Control Interface</p>
      </div>

      <form className="form-container" onSubmit={handleLogin}>
        <div className="form-group">
          <span className="input-icon">
            {/* User Icon */}
            <svg fill="none" stroke="currentColor" strokeWidth="1.5" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
              <path strokeLinecap="round" strokeLinejoin="round" d="M15.75 6a3.75 3.75 0 11-7.5 0 3.75 3.75 0 017.5 0zM4.501 20.118a7.5 7.5 0 0114.998 0A17.933 17.933 0 0112 21.75c-2.676 0-5.216-.584-7.499-1.632z" />
            </svg>
          </span>
          <input
            type="text"
            className="form-input"
            placeholder="Username"
            value={username}
            onChange={(e) => setUsername(e.target.value)}
            disabled={loading}
          />
        </div>

        <div className="form-group">
          <span className="input-icon">
            {/* Lock Icon */}
            <svg fill="none" stroke="currentColor" strokeWidth="1.5" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
              <path strokeLinecap="round" strokeLinejoin="round" d="M16.5 10.5V6.75a4.5 4.5 0 10-9 0v3.75m-.75 11.25h10.5a2.25 2.25 0 002.25-2.25v-6.75a2.25 2.25 0 00-2.25-2.25H6.75a2.25 2.25 0 00-2.25 2.25v6.75a2.25 2.25 0 002.25 2.25z" />
            </svg>
          </span>
          <input
            type="password"
            className="form-input"
            placeholder="Password"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            disabled={loading}
          />
        </div>

        <button type="submit" className="submit-btn" disabled={loading}>
          {loading ? <div className="spinner"></div> : 'Authenticate'}
        </button>
      </form>

      {toast.show && (
        <div className={`alert-toast ${toast.isError ? 'alert-error' : 'alert-success'}`}>
          {toast.message}
        </div>
      )}
    </div>
  );

  // Dashboard View
  const renderDashboard = () => (
    <div className="container">
      <div className="dashboard-icon">
        {/* Shield Check Icon */}
        <svg fill="none" stroke="currentColor" strokeWidth="1.5" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
          <path strokeLinecap="round" strokeLinejoin="round" d="M9 12.75L11.25 15 15 9.75m-3-7.036A11.959 11.959 0 013.598 6 11.99 11.99 0 003 9.749c0 5.592 3.824 10.29 9 11.622 5.176-1.332 9-6.03 9-11.622 0-1.31-.21-2.571-.598-3.751h-.152c-3.196 0-6.1-1.248-8.25-3.285z" />
        </svg>
      </div>

      <h1 className="title" style={{ color: 'var(--success-color)', background: 'none', WebkitTextFillColor: 'initial' }}>
        ACCESS GRANTED
      </h1>
      <div className="divider"></div>

      <p className="welcome-text">Welcome back, {user}!</p>
      <p className="tier-text">Security Tier: Level 1 (Password)</p>

      <div className="modules-box">
        <h2 className="modules-title">Upcoming Modules</h2>
        
        <div className="module-row">
          <div className="module-info">
            {/* Smile / Face Icon */}
            <svg fill="none" stroke="currentColor" strokeWidth="1.5" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
              <path strokeLinecap="round" strokeLinejoin="round" d="M15.182 15.182a4.5 4.5 0 01-6.364 0M21 12a9 9 0 11-18 0 9 9 0 0118 0zM9.75 9.75c0 .414-.168.75-.375.75S9 10.164 9 9.75 9.168 9 9.375 9s.375.336.375.75zm-.375 0h.008v.015h-.008V9.75zm5.625 0c0 .414-.168.75-.375.75s-.375-.336-.375-.75.168-.75.375-.75.375.336.375.75zm-.375 0h.008v.015h-.008V9.75z" />
            </svg>
            <span>Face Lock</span>
          </div>
          <span className="module-badge">Step 2</span>
        </div>

        <div className="module-row">
          <div className="module-info">
            {/* Eye Icon */}
            <svg fill="none" stroke="currentColor" strokeWidth="1.5" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
              <path strokeLinecap="round" strokeLinejoin="round" d="M2.036 12.322a1.012 1.012 0 010-.639C3.423 7.51 7.36 4.5 12 4.5c4.638 0 8.573 3.007 9.963 7.178.07.207.07.431 0 .639C20.577 16.49 16.64 19.5 12 19.5c-4.638 0-8.573-3.007-9.963-7.178z" />
              <path strokeLinecap="round" strokeLinejoin="round" d="M15 12a3 3 0 11-6 0 3 3 0 016 0z" />
            </svg>
            <span>Eye Blink Sensor</span>
          </div>
          <span className="module-badge">Step 3</span>
        </div>

        <div className="module-row">
          <div className="module-info">
            {/* Hand Gesture Icon */}
            <svg fill="none" stroke="currentColor" strokeWidth="1.5" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
              <path strokeLinecap="round" strokeLinejoin="round" d="M10.05 4.575a1 1 0 01.83.94l-.046 2.014a2.776 2.776 0 00.785 1.9l1.637 1.637a2.776 2.776 0 001.9.785l2.014-.046a1 1 0 01.94.83l.52 3.125a1 1 0 01-.628 1.089l-2.94 1.176" />
              <path strokeLinecap="round" strokeLinejoin="round" d="M12 9V2m-3.5 7V4.5m7 4.5V3" />
            </svg>
            <span>Gesture Lock</span>
          </div>
          <span className="module-badge">Step 4</span>
        </div>
      </div>

      <button className="logout-btn" onClick={handleLogout}>Lock Console</button>

      {toast.show && (
        <div className={`alert-toast ${toast.isError ? 'alert-error' : 'alert-success'}`}>
          {toast.message}
        </div>
      )}
    </div>
  );

  return user ? renderDashboard() : renderLogin();
}

export default App;
