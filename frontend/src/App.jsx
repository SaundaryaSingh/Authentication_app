import React, { useState, useRef, useEffect } from 'react';
import { FaceLandmarker, FilesetResolver } from '@mediapipe/tasks-vision';

const API_BASE_URL = 'http://127.0.0.1:8000';

const drawNeonFaceMesh = (ctx, landmarks, width, height) => {
  const silhouetteIdxs = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109];
  const leftEyeIdxs = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246];
  const rightEyeIdxs = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466];
  const lipsOuterIdxs = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95, 78];
  const leftEyebrowIdxs = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46];
  const rightEyebrowIdxs = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276];
  const noseIdxs = [168, 6, 197, 195, 5, 4];

  const drawPath = (idxs, close = false) => {
    ctx.beginPath();
    for (let i = 0; i < idxs.length; i++) {
      const idx = idxs[i];
      const pt = landmarks[idx];
      if (!pt) continue;
      if (i === 0) {
        ctx.moveTo(pt.x * width, pt.y * height);
      } else {
        ctx.lineTo(pt.x * width, pt.y * height);
      }
    }
    if (close) {
      ctx.closePath();
    }
    ctx.stroke();
  };

  // 1. Draw all points as small dots
  ctx.fillStyle = 'rgba(6, 182, 212, 0.4)';
  for (let i = 0; i < landmarks.length; i++) {
    const pt = landmarks[i];
    ctx.beginPath();
    ctx.arc(pt.x * width, pt.y * height, 1, 0, 2 * Math.PI);
    ctx.fill();
  }

  // 2. Draw glowing contours
  ctx.strokeStyle = 'rgba(6, 182, 212, 0.85)';
  ctx.lineWidth = 1.5;
  ctx.shadowColor = 'rgba(6, 182, 212, 0.6)';
  ctx.shadowBlur = 4;

  drawPath(silhouetteIdxs, true);
  drawPath(leftEyeIdxs, true);
  drawPath(rightEyeIdxs, true);
  drawPath(leftEyebrowIdxs, false);
  drawPath(rightEyebrowIdxs, false);
  drawPath(lipsOuterIdxs, true);
  drawPath(noseIdxs, false);

  // Reset shadow
  ctx.shadowBlur = 0;
};

function App() {
  const [authMode, setAuthMode] = useState('password'); // 'password' or 'face'
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [user, setUser] = useState(null);
  const [loginMethod, setLoginMethod] = useState(''); // 'password' or 'face'
  const [loading, setLoading] = useState(false);
  const [toast, setToast] = useState({ show: false, message: '', isError: true });
  
  // Camera state/refs
  const [streamActive, setStreamActive] = useState(false);
  const [cameraError, setCameraError] = useState(null);
  const videoRef = useRef(null);
  const canvasRef = useRef(null);

  // MediaPipe FaceMesh state/refs
  const [landmarker, setLandmarker] = useState(null);
  const [engineLoading, setEngineLoading] = useState(true);
  const currentLandmarksRef = useRef(null);
  const loopRef = useRef(null);
  const lastVideoTimeRef = useRef(-1);

  // Face Registration wizard state
  const [isRegistering, setIsRegistering] = useState(false);
  const [registerStep, setRegisterStep] = useState('auth'); // 'auth', 'record', 'ready', 'saving', 'done'
  const [regUsername, setRegUsername] = useState('');
  const [regPassword, setRegPassword] = useState('');
  const [isCapturingPose, setIsCapturingPose] = useState(false);
  const [recordProgress, setRecordProgress] = useState(0); // 0 to 100
  const [secondsRemaining, setSecondsRemaining] = useState(15);
  const [capturedImages, setCapturedImages] = useState([]); // Array of base64 JPEGs

  const showToast = (message, isError = true) => {
    setToast({ show: true, message, isError });
    setTimeout(() => {
      setToast({ show: false, message: '', isError: true });
    }, 5000);
  };

  // Load MediaPipe FaceLandmarker
  useEffect(() => {
    let active = true;
    async function initMesh() {
      try {
        console.log("Loading Face Mesh FilesetResolver...");
        const vision = await FilesetResolver.forVisionTasks(
          "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm"
        );
        if (!active) return;
        
        console.log("Initializing FaceLandmarker...");
        const landmarkerInstance = await FaceLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
            delegate: "GPU"
          },
          runningMode: "VIDEO",
          numFaces: 1
        });
        if (!active) return;
        setLandmarker(landmarkerInstance);
        setEngineLoading(false);
        console.log("Face Mesh engine ready.");
      } catch (err) {
        console.error("Failed to load FaceMesh:", err);
        setToast({ show: true, message: "Biometric model loading failed. Offline fallback in use.", isError: true });
        setEngineLoading(false);
      }
    }
    initMesh();
    return () => {
      active = false;
    };
  }, []);

  // Start Camera with Secure Context error boundaries
  const startCamera = async () => {
    setCameraError(null);
    console.log("Attempting to start webcam...");

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      const errorMsg = "Webcam access blocked by security policy. Camera requires a Secure Context (HTTPS) or loopback ('localhost'/'127.0.0.1').";
      setCameraError(errorMsg);
      showToast("Security Restriction: Camera requires localhost or HTTPS", true);
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 480, height: 360, facingMode: 'user' }
      });
      
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        setStreamActive(true);
        console.log("Webcam stream successfully started.");
      }
    } catch (err) {
      console.error("Failed to acquire webcam stream:", err);
      setCameraError(`Camera Error: ${err.message || "Unknown error"}. Check hardware and permissions.`);
      showToast("Webcam initialization failed.", true);
    }
  };

  // Stop Camera
  const stopCamera = () => {
    if (videoRef.current && videoRef.current.srcObject) {
      console.log("Stopping webcam stream...");
      const tracks = videoRef.current.srcObject.getTracks();
      tracks.forEach(track => track.stop());
      videoRef.current.srcObject = null;
    }
    setStreamActive(false);
    currentLandmarksRef.current = null;
  };

  // Start/stop camera based on auth mode / registration mode
  useEffect(() => {
    const needCamera = (authMode === 'face' && !user) || (isRegistering && registerStep !== 'auth' && registerStep !== 'saving' && registerStep !== 'done');
    if (needCamera) {
      startCamera();
    } else {
      stopCamera();
    }
    return () => stopCamera();
  }, [authMode, user, isRegistering, registerStep]);

  // Real-time detection loop
  useEffect(() => {
    if (!streamActive || !landmarker || !videoRef.current) {
      if (loopRef.current) {
        cancelAnimationFrame(loopRef.current);
        loopRef.current = null;
      }
      return;
    }

    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas) return;

    const ctx = canvas.getContext('2d');

    const predictLoop = () => {
      if (video.readyState >= 2) {
        const now = performance.now();
        if (video.currentTime !== lastVideoTimeRef.current) {
          lastVideoTimeRef.current = video.currentTime;
          
          const results = landmarker.detectForVideo(video, now);
          
          if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;
          }

          ctx.clearRect(0, 0, canvas.width, canvas.height);

          if (results.faceLandmarks && results.faceLandmarks.length > 0) {
            const landmarks = results.faceLandmarks[0];
            currentLandmarksRef.current = landmarks;
            drawNeonFaceMesh(ctx, landmarks, canvas.width, canvas.height);
          } else {
            currentLandmarksRef.current = null;
          }
        }
      }
      loopRef.current = requestAnimationFrame(predictLoop);
    };

    loopRef.current = requestAnimationFrame(predictLoop);

    return () => {
      if (loopRef.current) {
        cancelAnimationFrame(loopRef.current);
        loopRef.current = null;
      }
    };
  }, [streamActive, landmarker]);

  const handlePasswordLogin = async (e) => {
    e.preventDefault();
    if (!username || !password) {
      showToast('Please enter both username and password');
      return;
    }

    setLoading(true);

    try {
      const response = await fetch(`${API_BASE_URL}/api/auth/login`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ username, password }),
      });

      const data = await response.json();

      if (response.ok) {
        showToast('Login verification complete!', false);
        setLoginMethod('password');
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

  const handleFaceLogin = async () => {
    if (!username) {
      showToast('Please enter your username to log in with Face Lock.');
      return;
    }

    if (!videoRef.current || !streamActive) {
      showToast('Camera is not active.');
      return;
    }

    setLoading(true);

    try {
      const images = [];
      const canvas = document.createElement('canvas');
      canvas.width = 320;
      canvas.height = 240;
      const ctx = canvas.getContext('2d');

      for (let i = 0; i < 8; i++) {
        // Capture frame from video element
        ctx.drawImage(videoRef.current, 0, 0, canvas.width, canvas.height);
        const base64Image = canvas.toDataURL('image/jpeg', 0.6);
        images.push(base64Image);
        // Wait 100ms
        await new Promise((resolve) => setTimeout(resolve, 100));
      }

      const response = await fetch(`${API_BASE_URL}/api/auth/face-login`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ username, images }),
      });

      const data = await response.json();

      if (response.ok) {
        showToast('Face match identified! Access granted.', false);
        setLoginMethod('face');
        stopCamera();
        setTimeout(() => {
          setUser(data.user);
          setLoading(false);
        }, 500);
      } else {
        showToast(data.detail || 'Face verification failed');
        setLoading(false);
      }
    } catch (err) {
      showToast('Face comparison request failed.');
      setLoading(false);
    }
  };

  // Face Registration flow
  const handleRegAuth = async (e) => {
    e.preventDefault();
    if (!regUsername || !regPassword) {
      showToast('Please enter both credentials to proceed');
      return;
    }
    setLoading(true);

    try {
      const response = await fetch(`${API_BASE_URL}/api/auth/login`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ username: regUsername, password: regPassword }),
      });

      if (response.ok) {
        showToast('Credentials verified. Initiating Camera.', false);
        setTimeout(() => {
          setRegisterStep('straight');
          setLoading(false);
        }, 500);
      } else {
        const data = await response.json();
        showToast(data.detail || 'Access Denied: Invalid credentials');
        setLoading(false);
      }
    } catch (err) {
      showToast('Cannot connect to auth server');
      setLoading(false);
    }
  };

  const startRecordingVideo = () => {
    if (isCapturingPose) return;
    if (!currentLandmarksRef.current) {
      showToast('Face not detected. Keep your face centered in the box.');
      return;
    }

    setIsCapturingPose(true);
    setRecordProgress(0);
    setSecondsRemaining(15);
    
    let frames = [];
    let count = 0;
    const duration = 15000; // 15 seconds
    const intervalTime = 125; // capture every 125ms (8 FPS)
    const totalFrames = duration / intervalTime; // 120 frames
    
    const captureCanvas = document.createElement('canvas');
    captureCanvas.width = 320;
    captureCanvas.height = 240;
    const captureCtx = captureCanvas.getContext('2d');
    
    const captureInterval = setInterval(() => {
      // Capture live images if face is tracked and webcam active
      if (videoRef.current && currentLandmarksRef.current) {
        captureCtx.drawImage(videoRef.current, 0, 0, captureCanvas.width, captureCanvas.height);
        const b64 = captureCanvas.toDataURL('image/jpeg', 0.6);
        frames.push(b64);
      }
      
      count++;
      setRecordProgress(Math.min(100, Math.floor((count / totalFrames) * 100)));
      setSecondsRemaining(Math.max(0, 15 - Math.floor((count * intervalTime) / 1000)));
      
      if (count >= totalFrames) {
        clearInterval(captureInterval);
        setCapturedImages(frames);
        setIsCapturingPose(false);
        showToast(`Calibration recording complete! Collected ${frames.length} frames.`, false);
        setRegisterStep('ready');
      }
    }, intervalTime);
  };

  const handleRegSubmit = async () => {
    setLoading(true);
    setRegisterStep('saving');

    try {
      const response = await fetch(`${API_BASE_URL}/api/auth/register-face`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          username: regUsername,
          password: regPassword,
          images: capturedImages
        }),
      });

      const data = await response.json();

      if (response.ok) {
        showToast('Face model trained successfully!', false);
        setRegisterStep('done');
      } else {
        showToast(data.detail || 'Training failed.');
        setRegisterStep('ready');
      }
    } catch (err) {
      showToast('Biometric saving failed.');
      setRegisterStep('ready');
    } finally {
      setLoading(false);
    }
  };

  const resetRegistration = () => {
    setIsRegistering(false);
    setRegisterStep('auth');
    setRegUsername('');
    setRegPassword('');
    setIsCapturingPose(false);
    setRecordProgress(0);
    setSecondsRemaining(15);
    setCapturedImages([]);
  };

  const handleLogout = () => {
    setUser(null);
    setUsername('');
    setPassword('');
    setAuthMode('password');
    resetRegistration();
  };

  // Login View
  const renderLogin = () => (
    <div className="container" style={{ height: authMode === 'face' ? '650px' : '580px' }}>
      <div className="logo-container">
        <div className="logo-icon">
          <svg fill="none" stroke="currentColor" strokeWidth="1.5" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
            <path strokeLinecap="round" strokeLinejoin="round" d="M16.5 10.5V6.75a4.5 4.5 0 10-9 0v3.75m-.75 11.25h10.5a2.25 2.25 0 002.25-2.25v-6.75a2.25 2.25 0 00-2.25-2.25H6.75a2.25 2.25 0 00-2.25 2.25v6.75a2.25 2.25 0 002.25 2.25z" />
          </svg>
        </div>
        <h1 className="title">AEGIS SYSTEM</h1>
        <p className="subtitle">Biometric access control interface</p>
      </div>

      <div className="mode-switch-container">
        <button 
          type="button" 
          className={`mode-btn ${authMode === 'password' ? 'active' : ''}`}
          onClick={() => setAuthMode('password')}
          disabled={loading}
        >
          Password
        </button>
        <button 
          type="button" 
          className={`mode-btn ${authMode === 'face' ? 'active' : ''}`}
          onClick={() => setAuthMode('face')}
          disabled={loading || engineLoading}
        >
          {engineLoading ? 'Loading Mesh...' : 'Face Lock'}
        </button>
      </div>

      {authMode === 'password' ? (
        <form className="form-container" onSubmit={handlePasswordLogin}>
          <div className="form-group">
            <span className="input-icon">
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
      ) : (
        <div className="face-auth-container">
          <div className="form-group" style={{ marginBottom: '15px' }}>
            <span className="input-icon">
              <svg fill="none" stroke="currentColor" strokeWidth="1.5" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
                <path strokeLinecap="round" strokeLinejoin="round" d="M15.75 6a3.75 3.75 0 11-7.5 0 3.75 3.75 0 017.5 0zM4.501 20.118a7.5 7.5 0 0114.998 0A17.933 17.933 0 0112 21.75c-2.676 0-5.216-.584-7.499-1.632z" />
              </svg>
            </span>
            <input
              type="text"
              className="form-input"
              placeholder="Enter Username"
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              disabled={loading}
            />
          </div>

          <div className="camera-box">
            {cameraError ? (
              <div className="camera-placeholder" style={{ padding: '15px 20px', color: 'var(--error-color)' }}>
                <p style={{ fontSize: '11px', lineHeight: '1.4' }}>{cameraError}</p>
              </div>
            ) : (
              <>
                <video 
                  ref={videoRef} 
                  autoPlay 
                  playsInline 
                  muted 
                  className="camera-video"
                  style={{ position: 'absolute', top: 0, left: 0, width: '100%', height: '100%', objectFit: 'cover' }}
                />
                <canvas 
                  ref={canvasRef}
                  style={{ position: 'absolute', top: 0, left: 0, width: '100%', height: '100%', transform: 'scaleX(-1)', zIndex: 4 }}
                />
                {streamActive ? (
                  <>
                    <div className="camera-mask"></div>
                    <div className="camera-scan"></div>
                  </>
                ) : (
                  <div className="camera-placeholder">
                    <div className="spinner" style={{ borderColor: 'var(--text-secondary)' }}></div>
                    <p style={{ marginTop: '10px', fontSize: '12px', color: 'var(--text-secondary)' }}>
                      Initializing Camera...
                    </p>
                  </div>
                )}
              </>
            )}
          </div>

          <button 
            type="button" 
            className="submit-btn scan-btn" 
            onClick={handleFaceLogin}
            disabled={loading || !streamActive || !username}
          >
            {loading ? <div className="spinner"></div> : 'Verify Face Lock'}
          </button>
        </div>
      )}

      <p 
        onClick={() => { setIsRegistering(true); setRegisterStep('auth'); }} 
        style={{ color: 'var(--accent-color)', cursor: 'pointer', fontSize: '13px', marginTop: '18px', fontWeight: 600 }}
      >
        Setup / Train Face Lock
      </p>

      {toast.show && (
        <div 
          className={`alert-toast ${toast.isError ? 'alert-error' : 'alert-success'}`}
          style={{ bottom: authMode === 'face' ? '20px' : '25px' }}
        >
          {toast.message}
        </div>
      )}
    </div>
  );

  // Biometric Face Registration Wizard
  const renderRegisterBiometrics = () => {
    const isAuth = registerStep === 'auth';
    const isSaving = registerStep === 'saving';
    const isDone = registerStep === 'done';
    const isReady = registerStep === 'ready';

    const getDynamicPrompt = () => {
      if (recordProgress <= 20) return "Look STRAIGHT at the camera 👤";
      if (recordProgress <= 40) return "Slowly turn your head to the LEFT ⬅️";
      if (recordProgress <= 60) return "Slowly turn your head to the RIGHT ➡️";
      if (recordProgress <= 80) return "Slowly tilt your head UP ⬆️";
      return "Slowly tilt your head DOWN ⬇️";
    };

    let containerHeight = '580px';
    if (!isAuth && !isSaving && !isDone && !isReady) {
      containerHeight = '680px';
    }

    return (
      <div className="container" style={{ height: containerHeight }}>
        <div className="logo-container" style={{ marginBottom: '15px' }}>
          <h1 className="title" style={{ fontSize: '20px' }}>BIOMETRIC SETUP</h1>
          <p className="subtitle">Real-time 3D landmark mesh capture</p>
        </div>

        {isAuth && (
          <form className="form-container" onSubmit={handleRegAuth} style={{ width: '100%' }}>
            <p style={{ fontSize: '13px', color: 'var(--text-secondary)', marginBottom: '20px', lineHeight: '1.4' }}>
              Confirm your system credentials to begin Face Lock enrollment.
            </p>
            <div className="form-group">
              <span className="input-icon">
                <svg fill="none" stroke="currentColor" strokeWidth="1.5" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
                  <path strokeLinecap="round" strokeLinejoin="round" d="M15.75 6a3.75 3.75 0 11-7.5 0 3.75 3.75 0 017.5 0zM4.501 20.118a7.5 7.5 0 0114.998 0A17.933 17.933 0 0112 21.75c-2.676 0-5.216-.584-7.499-1.632z" />
                </svg>
              </span>
              <input
                type="text"
                className="form-input"
                placeholder="Username"
                value={regUsername}
                onChange={(e) => setRegUsername(e.target.value)}
                disabled={loading}
              />
            </div>
            <div className="form-group">
              <span className="input-icon">
                <svg fill="none" stroke="currentColor" strokeWidth="1.5" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
                  <path strokeLinecap="round" strokeLinejoin="round" d="M16.5 10.5V6.75a4.5 4.5 0 10-9 0v3.75m-.75 11.25h10.5a2.25 2.25 0 002.25-2.25v-6.75a2.25 2.25 0 00-2.25-2.25H6.75a2.25 2.25 0 00-2.25 2.25v6.75a2.25 2.25 0 002.25 2.25z" />
                </svg>
              </span>
              <input
                type="password"
                className="form-input"
                placeholder="Password"
                value={regPassword}
                onChange={(e) => setRegPassword(e.target.value)}
                disabled={loading}
              />
            </div>
            <button type="submit" className="submit-btn" disabled={loading}>
              {loading ? <div className="spinner"></div> : 'Verify & Continue'}
            </button>
            <p onClick={resetRegistration} style={{ color: 'var(--text-secondary)', cursor: 'pointer', fontSize: '13px', marginTop: '15px' }}>
              Cancel
            </p>
          </form>
        )}

        {!isAuth && !isSaving && !isDone && !isReady && (
          <div className="face-auth-container" style={{ width: '100%' }}>
            {/* Step Guidance Text */}
            <div style={{ minHeight: '60px', marginBottom: '10px' }}>
              <p style={{ fontSize: '14px', fontWeight: 700, lineHeight: '1.4', color: isCapturingPose ? 'var(--accent-hover)' : 'var(--text-primary)' }}>
                {isCapturingPose 
                  ? getDynamicPrompt()
                  : "Calibrate Face Structure: Slowly tilt and turn your head during the 15-second recording."}
              </p>
              <p style={{ fontSize: '11px', color: 'var(--text-secondary)', marginTop: '4px' }}>
                Ensure your face is well-lit and fits inside the box.
              </p>
            </div>

            {/* Recording Progress Bar */}
            {isCapturingPose && (
              <div style={{ width: '100%', marginBottom: '15px' }}>
                <div style={{ width: '100%', height: '6px', backgroundColor: 'rgba(255,255,255,0.1)', borderRadius: '3px', overflow: 'hidden' }}>
                  <div style={{ width: `${recordProgress}%`, height: '100%', backgroundColor: 'var(--accent-color)', boxShadow: '0 0 8px var(--accent-color)', transition: 'width 0.1s linear' }} />
                </div>
                <p style={{ fontSize: '12px', color: 'var(--accent-color)', marginTop: '6px', fontWeight: 600 }}>
                  Recording: {secondsRemaining}s remaining...
                </p>
              </div>
            )}

            <div className="camera-box">
              {cameraError ? (
                <div style={{ padding: '15px 20px', color: 'var(--error-color)' }}>
                  <p style={{ fontSize: '11px' }}>{cameraError}</p>
                </div>
              ) : (
                <>
                  <video 
                    ref={videoRef} 
                    autoPlay 
                    playsInline 
                    muted 
                    className="camera-video"
                    style={{ position: 'absolute', top: 0, left: 0, width: '100%', height: '100%', objectFit: 'cover' }}
                  />
                  <canvas 
                    ref={canvasRef}
                    style={{ position: 'absolute', top: 0, left: 0, width: '100%', height: '100%', transform: 'scaleX(-1)', zIndex: 4 }}
                  />
                  {streamActive ? (
                    <>
                      <div className="camera-mask" style={{ border: '2px dashed var(--accent-color)' }}></div>
                    </>
                  ) : (
                    <div className="camera-placeholder">
                      <div className="spinner"></div>
                      <p style={{ marginTop: '10px', fontSize: '12px' }}>Initializing mesh...</p>
                    </div>
                  )}
                </>
              )}
            </div>

            <button 
              className="submit-btn" 
              onClick={startRecordingVideo} 
              disabled={!streamActive || isCapturingPose}
            >
              {isCapturingPose ? `Recording Biometrics (${recordProgress}%)` : 'Start 15s Calibration Video'}
            </button>
          </div>
        )}

        {isReady && (
          <div style={{ width: '100%', display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
            <div style={{ color: 'var(--success-color)', marginBottom: '15px' }}>
              <svg fill="none" stroke="currentColor" strokeWidth="2" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg" style={{ width: '60px', height: '60px' }}>
                <path strokeLinecap="round" strokeLinejoin="round" d="M9 12.75L11.25 15 15 9.75M21 12c0 1.268-.63 2.39-1.593 3.068a3.745 3.745 0 01-1.043 3.296 3.745 3.745 0 01-3.296 1.043A3.745 3.745 0 0110 21c-1.268 0-2.39-.63-3.068-1.593a3.746 3.746 0 01-3.296-1.043 3.745 3.745 0 01-1.043-3.296A3.745 3.745 0 013 12c0-1.268.63-2.39 1.593-3.068a3.745 3.745 0 011.043-3.296 3.746 3.746 0 013.296-1.043A3.746 3.746 0 0114 3c1.268 0 2.39.63 3.068 1.593a3.746 3.746 0 013.296 1.043 3.746 3.746 0 011.043 3.296A3.745 3.745 0 0121 12z" />
              </svg>
            </div>
            <h2 style={{ fontSize: '18px', fontWeight: 600, marginBottom: '10px' }}>Calibration Complete</h2>
            <p style={{ fontSize: '13px', color: 'var(--text-secondary)', marginBottom: '25px', lineHeight: '1.4' }}>
              Biometric mapping complete! Collected {capturedImages.length} frames of your face structure. Click below to compile and save your face lock profile.
            </p>
            <button className="submit-btn scan-btn" onClick={handleRegSubmit} disabled={loading}>
              {loading ? <div className="spinner"></div> : 'Submit Profile'}
            </button>
            <p onClick={resetRegistration} style={{ color: 'var(--text-secondary)', cursor: 'pointer', fontSize: '13px', marginTop: '15px' }}>
              Reset Setup
            </p>
          </div>
        )}

        {isSaving && (
          <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
            <div className="spinner" style={{ width: '40px', height: '40px', borderTopColor: 'var(--accent-color)', marginBottom: '15px' }}></div>
            <p style={{ fontSize: '14px', fontWeight: 600 }}>Tuning Face Recognition Engine...</p>
            <p style={{ fontSize: '12px', color: 'var(--text-secondary)', marginTop: '5px' }}>
              Extracting 128D SFace characteristic embeddings...
            </p>
          </div>
        )}

        {isDone && (
          <div style={{ width: '100%', display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
            <div style={{ color: 'var(--success-color)', marginBottom: '15px' }}>
              <svg fill="none" stroke="currentColor" strokeWidth="2.5" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg" style={{ width: '60px', height: '60px' }}>
                <path strokeLinecap="round" strokeLinejoin="round" d="M4.5 12.75l6 6 9-13.5" />
              </svg>
            </div>
            <h2 style={{ fontSize: '18px', fontWeight: 600, marginBottom: '10px' }}>Biometrics Registered</h2>
            <p style={{ fontSize: '13px', color: 'var(--text-secondary)', marginBottom: '25px', lineHeight: '1.4' }}>
              Face Lock profile compiled successfully! You can now log in securely using Face Lock with your username.
            </p>
            <button className="submit-btn" onClick={resetRegistration}>
              Go to Login
            </button>
          </div>
        )}

        {toast.show && (
          <div className={`alert-toast ${toast.isError ? 'alert-error' : 'alert-success'}`} style={{ bottom: '25px' }}>
            {toast.message}
          </div>
        )}
      </div>
    );
  };

  // Dashboard View
  const renderDashboard = () => (
    <div className="container" style={{ height: '580px' }}>
      <div className="dashboard-icon">
        <svg fill="none" stroke="currentColor" strokeWidth="1.5" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
          <path strokeLinecap="round" strokeLinejoin="round" d="M9 12.75L11.25 15 15 9.75m-3-7.036A11.959 11.959 0 013.598 6 11.99 11.99 0 003 9.749c0 5.592 3.824 10.29 9 11.622 5.176-1.332 9-6.03 9-11.622 0-1.31-.21-2.571-.598-3.751h-.152c-3.196 0-6.1-1.248-8.25-3.285z" />
        </svg>
      </div>

      <h1 className="title" style={{ color: 'var(--success-color)', background: 'none', WebkitTextFillColor: 'initial' }}>
        ACCESS GRANTED
      </h1>
      <div className="divider"></div>

      <p className="welcome-text">Logged in as {user}</p>
      <p className="tier-text">
        Method: {loginMethod === 'face' ? 'Security Tier 2 (Face Biometric)' : 'Security Tier 1 (Password)'}
      </p>

      <div className="modules-box">
        <h2 className="modules-title">System Modules</h2>
        
        {/* Face Lock - Marked Active */}
        <div className="module-row active-module">
          <div className="module-info">
            <svg fill="none" stroke="currentColor" strokeWidth="1.5" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
              <path strokeLinecap="round" strokeLinejoin="round" d="M15.182 15.182a4.5 4.5 0 01-6.364 0M21 12a9 9 0 11-18 0 9 9 0 0118 0zM9.75 9.75c0 .414-.168.75-.375.75S9 10.164 9 9.75 9.168 9 9.375 9s.375.336.375.75zm-.375 0h.008v.015h-.008V9.75zm5.625 0c0 .414-.168.75-.375.75s-.375-.336-.375-.75.168-.75.375-.75.375.336.375.75zm-.375 0h.008v.015h-.008V9.75z" />
            </svg>
            <span style={{ fontWeight: 600, color: 'var(--text-primary)' }}>Face Lock</span>
          </div>
          <span className="module-badge active-badge">Active</span>
        </div>

        <div className="module-row">
          <div className="module-info">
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

  if (user) return renderDashboard();
  if (isRegistering) return renderRegisterBiometrics();
  return renderLogin();
}

export default App;
