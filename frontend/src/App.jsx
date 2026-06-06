import React, { useState, useRef, useEffect } from 'react';
import { FaceLandmarker, HandLandmarker, FilesetResolver } from '@mediapipe/tasks-vision';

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

const drawNeonHandMesh = (ctx, landmarks, width, height) => {
  const connections = [
    [0, 1], [1, 2], [2, 3], [3, 4], // Thumb
    [0, 5], [5, 6], [6, 7], [7, 8], // Index
    [5, 9], [9, 10], [10, 11], [11, 12], // Middle
    [9, 13], [13, 14], [14, 15], [15, 16], // Ring
    [13, 17], [17, 18], [18, 19], [19, 20] // Pinky
  ];

  // 1. Draw points
  ctx.fillStyle = 'rgba(139, 92, 246, 0.5)';
  for (let i = 0; i < landmarks.length; i++) {
    const pt = landmarks[i];
    ctx.beginPath();
    ctx.arc(pt.x * width, pt.y * height, 3.5, 0, 2 * Math.PI);
    ctx.fill();
  }

  // 2. Draw connections
  ctx.strokeStyle = 'rgba(139, 92, 246, 0.85)';
  ctx.lineWidth = 2.0;
  ctx.shadowColor = 'rgba(139, 92, 246, 0.6)';
  ctx.shadowBlur = 5;

  for (let i = 0; i < connections.length; i++) {
    const [from, to] = connections[i];
    const p1 = landmarks[from];
    const p2 = landmarks[to];
    if (p1 && p2) {
      ctx.beginPath();
      ctx.moveTo(p1.x * width, p1.y * height);
      ctx.lineTo(p2.x * width, p2.y * height);
      ctx.stroke();
    }
  }
  ctx.shadowBlur = 0;
};

const calculateEAR = (landmarks, indices) => {
  if (!landmarks || landmarks.length === 0) return 0;
  
  const p1 = landmarks[indices[0]];
  const p2 = landmarks[indices[1]];
  const p3 = landmarks[indices[2]];
  const p4 = landmarks[indices[3]];
  const p5 = landmarks[indices[4]];
  const p6 = landmarks[indices[5]];
 
  if (!p1 || !p2 || !p3 || !p4 || !p5 || !p6) return 0;

  const dVert1 = Math.hypot(p2.x - p6.x, p2.y - p6.y);
  const dVert2 = Math.hypot(p3.x - p5.x, p3.y - p5.y);
  const dHoriz = Math.hypot(p1.x - p4.x, p1.y - p4.y);

  if (dHoriz === 0) return 0;

  return (dVert1 + dVert2) / (2.0 * dHoriz);
};

const captureFrame = (videoEl) => {
  if (!videoEl) return '';
  try {
    const canvas = document.createElement('canvas');
    canvas.width = 320;
    canvas.height = 240;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(videoEl, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL('image/jpeg', 0.6);
  } catch (e) {
    console.error("Frame capture error", e);
    return '';
  }
};

const extractHandData = (landmarks) => {
  if (!landmarks || landmarks.length < 21) return null;
  const getDistance = (p1, p2) => Math.hypot(p1.x - p2.x, p1.y - p2.y);
  
  const isFingerExtended = (tipIdx, pipIdx) => {
    const dTipWrist = getDistance(landmarks[tipIdx], landmarks[0]);
    const dPipWrist = getDistance(landmarks[pipIdx], landmarks[0]);
    // If the Tip's distance to the wrist is greater than the PIP's distance to the wrist, it is Extended (1).
    return dTipWrist > dPipWrist ? 1 : 0;
  };

  // 1. Determine extensions
  // For the Thumb: Compare the distance between Thumb Tip (4) and Pinky MCP (17) vs Thumb IP (3) and Pinky MCP (17).
  const isThumbExtended = getDistance(landmarks[4], landmarks[17]) > getDistance(landmarks[3], landmarks[17]) ? 1 : 0;
  
  // For the four fingers (Index, Middle, Ring, Pinky): Compare Tip distance to wrist vs PIP distance to wrist.
  const isIndexExtended = isFingerExtended(8, 6);
  const isMiddleExtended = isFingerExtended(12, 10);
  const isRingExtended = isFingerExtended(16, 14);
  const isPinkyExtended = isFingerExtended(20, 18);
  
  const pattern = [isThumbExtended, isIndexExtended, isMiddleExtended, isRingExtended, isPinkyExtended];
  
  // 2. Compute geometry ratios normalized by palm width
  const palmWidth = getDistance(landmarks[5], landmarks[17]);
  if (palmWidth === 0) return null;
  
  const geometry = [
    getDistance(landmarks[5], landmarks[0]) / palmWidth,
    getDistance(landmarks[9], landmarks[0]) / palmWidth,
    getDistance(landmarks[13], landmarks[0]) / palmWidth,
    getDistance(landmarks[17], landmarks[0]) / palmWidth,
    getDistance(landmarks[4], landmarks[0]) / palmWidth,
    getDistance(landmarks[8], landmarks[0]) / palmWidth,
    getDistance(landmarks[12], landmarks[0]) / palmWidth,
    getDistance(landmarks[16], landmarks[0]) / palmWidth,
    getDistance(landmarks[20], landmarks[0]) / palmWidth
  ];
  
  return { pattern, geometry };
};

const getDefaultProgressText = () => {
  return "Perform eye liveness challenge to authenticate.";
};

function App() {
  const [authMode, setAuthMode] = useState('password'); // 'password', 'face', 'liveness', or 'gesture'
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [user, setUser] = useState(null);
  const [loginMethod, setLoginMethod] = useState(''); // 'password', 'face', 'liveness', or 'gesture'
  const [loading, setLoading] = useState(false);
  const [toast, setToast] = useState({ show: false, message: '', isError: true });
  
  // Camera state/refs
  const [streamActive, setStreamActive] = useState(false);
  const [cameraError, setCameraError] = useState(null);
  const videoRef = useRef(null);
  const canvasRef = useRef(null);

  // MediaPipe state/refs
  const [landmarker, setLandmarker] = useState(null);
  const [handLandmarker, setHandLandmarker] = useState(null);
  const [engineLoading, setEngineLoading] = useState(true);
  const [handEngineLoading, setHandEngineLoading] = useState(true);
  
  const currentLandmarksRef = useRef(null);
  const currentHandLandmarksRef = useRef(null); // stores { landmarks, label }
  const loopRef = useRef(null);
  const lastVideoTimeRef = useRef(-1);

  // Biometric Registration wizard state
  const [isRegistering, setIsRegistering] = useState(false);
  const [registerStep, setRegisterStep] = useState('auth'); // 'auth', 'gesture-intro', 'gesture-record', 'gesture-ready', 'face-record', 'face-ready', 'saving', 'done'
  const [regType, setRegType] = useState('face'); // 'face' or 'gesture'
  const [regUsername, setRegUsername] = useState('');
  const [regPassword, setRegPassword] = useState('');
  const [isCapturingGesture, setIsCapturingGesture] = useState(false);
  const [recordProgress, setRecordProgress] = useState(0); // 0 to 100
  
  // Face Registration mapping variables
  const [capturedImages, setCapturedImages] = useState([]);
  const [isCapturingPose, setIsCapturingPose] = useState(false);
  const [secondsRemaining, setSecondsRemaining] = useState(15);

  // Gesture Registration mapping variables
  const [regGesturePattern, setRegGesturePattern] = useState([]);
  const [regGestureGeometry, setRegGestureGeometry] = useState([]);

  // Liveness Pattern Engine state/refs
  const [livenessActive, setLivenessActive] = useState(false);
  const [currentEAR, setCurrentEAR] = useState({ left: 0.0, right: 0.0 });
  const [patternStep, setPatternStep] = useState(0); // 0, 1, 2, 3, 4
  const [patternProgressText, setPatternProgressText] = useState("Perform eye liveness challenge to authenticate.");

  // Gesture Authentication Engine state/refs
  const [gestureActive, setGestureActive] = useState(false);
  
  const patternStepRef = useRef(0);
  const lastPatternActionTimeRef = useRef(0);
  const eyeStateRef = useRef({ left: 'OPEN', right: 'OPEN' });
  const leftCloseTimeRef = useRef(0);
  const closedFrameRef = useRef(null);
  const rollingFramesRef = useRef([]);
  const lastStateUpdateRef = useRef(0);
  const capturedHandFrames = useRef([]);
  const consecutiveLeftHandFrames = useRef(0);

  // Refs to prevent stale closures in requestAnimationFrame loop
  const usernameRef = useRef(username);
  const authModeRef = useRef(authMode);
  const isRegisteringRef = useRef(isRegistering);
  const loadingRef = useRef(loading);
  const userRef = useRef(user);
  const livenessActiveRef = useRef(livenessActive);
  const gestureActiveRef = useRef(gestureActive);
  const registerStepRef = useRef(registerStep);
  const regTypeRef = useRef(regType);

  useEffect(() => { usernameRef.current = username; }, [username]);
  useEffect(() => { authModeRef.current = authMode; }, [authMode]);
  useEffect(() => { isRegisteringRef.current = isRegistering; }, [isRegistering]);
  useEffect(() => { loadingRef.current = loading; }, [loading]);
  useEffect(() => { userRef.current = user; }, [user]);
  useEffect(() => { livenessActiveRef.current = livenessActive; }, [livenessActive]);
  useEffect(() => { gestureActiveRef.current = gestureActive; }, [gestureActive]);
  useEffect(() => { registerStepRef.current = registerStep; }, [registerStep]);
  useEffect(() => { regTypeRef.current = regType; }, [regType]);

  // Sync / Reset states on mode changes
  useEffect(() => {
    setLivenessActive(false);
    setGestureActive(false);
    resetLivenessState();
    capturedHandFrames.current = [];
  }, [authMode, username]);

  const showToast = (message, isError = true) => {
    setToast({ show: true, message, isError });
    setTimeout(() => {
      setToast({ show: false, message: '', isError: true });
    }, 5000);
  };

  const resetLivenessState = () => {
    patternStepRef.current = 0;
    setPatternStep(0);
    setPatternProgressText(getDefaultProgressText());
    eyeStateRef.current = { left: 'OPEN', right: 'OPEN' };
    rollingFramesRef.current = [];
    closedFrameRef.current = null;
    leftCloseTimeRef.current = 0;
    setCurrentEAR({ left: 0.0, right: 0.0 });
  };

  // Load MediaPipe vision models from CDN FilesetResolver
  useEffect(() => {
    let active = true;
    async function initVisionEngines() {
      try {
        console.log("Loading Vision FilesetResolver...");
        const vision = await FilesetResolver.forVisionTasks(
          "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm"
        );
        if (!active) return;
        
        console.log("Initializing FaceLandmarker...");
        const faceInstance = await FaceLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
            delegate: "GPU"
          },
          runningMode: "VIDEO",
          numFaces: 1
        });
        if (!active) return;
        setLandmarker(faceInstance);
        setEngineLoading(false);

        console.log("Initializing HandLandmarker...");
        const handInstance = await HandLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
            delegate: "GPU"
          },
          runningMode: "VIDEO",
          numHands: 1
        });
        if (!active) return;
        setHandLandmarker(handInstance);
        setHandEngineLoading(false);
        console.log("Vision engines ready.");
      } catch (err) {
        console.error("Failed to load Vision engines:", err);
        setToast({ show: true, message: "Biometric vision models failed to load.", isError: true });
        setEngineLoading(false);
        setHandEngineLoading(false);
      }
    }
    initVisionEngines();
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
    currentHandLandmarksRef.current = null;
  };

  // Start/stop camera based on auth mode / registration mode
  useEffect(() => {
    const needCamera = ((authMode === 'face' || authMode === 'liveness' || authMode === 'gesture') && !user) || (isRegistering && registerStep !== 'auth' && registerStep !== 'saving' && registerStep !== 'done');
    if (needCamera) {
      startCamera();
    } else {
      stopCamera();
    }
    return () => stopCamera();
  }, [authMode, user, isRegistering, registerStep]);

  // Real-time detection loop
  useEffect(() => {
    if (!streamActive || !videoRef.current) {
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
          const perfNow = performance.now();

          // Global Timeouts (runs even if face or hand is not detected by MediaPipe)
          if (livenessActiveRef.current && !isRegisteringRef.current && !loadingRef.current && !userRef.current) {
            if (perfNow - lastPatternActionTimeRef.current > 5500) {
              patternStepRef.current = 0;
              setPatternStep(0);
              setLivenessActive(false);
              setPatternProgressText("Invalid password");
              showToast("Invalid password", true);
            }
          }

          if (gestureActiveRef.current && !isRegisteringRef.current && !loadingRef.current && !userRef.current) {
            if (perfNow - lastPatternActionTimeRef.current > 5500) {
              setGestureActive(false);
              showToast("Invalid password", true);
            }
          }
          
          const needFaceMesh = (authModeRef.current === 'face' || authModeRef.current === 'liveness') || (isRegisteringRef.current && regTypeRef.current === 'face' && (registerStepRef.current === 'face-record' || registerStepRef.current === 'face-ready'));
          const needHandMesh = (authModeRef.current === 'gesture') || (isRegisteringRef.current && regTypeRef.current === 'gesture' && (registerStepRef.current === 'gesture-record' || registerStepRef.current === 'gesture-intro' || registerStepRef.current === 'gesture-ready'));
          
          let results = null;
          let handResults = null;
          
          if (needFaceMesh && landmarker) {
            results = landmarker.detectForVideo(video, now);
          }
          if (needHandMesh && handLandmarker) {
            handResults = handLandmarker.detectForVideo(video, now);
          }
          
          if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;
          }

          ctx.clearRect(0, 0, canvas.width, canvas.height);

          // Render & process Face mesh
          if (needFaceMesh && results && results.faceLandmarks && results.faceLandmarks.length > 0) {
            const landmarks = results.faceLandmarks[0];
            currentLandmarksRef.current = landmarks;
            drawNeonFaceMesh(ctx, landmarks, canvas.width, canvas.height);

            // Compute Eye Aspect Ratio (EAR)
            const leftEAR = calculateEAR(landmarks, [33, 160, 158, 133, 153, 145]);
            const rightEAR = calculateEAR(landmarks, [362, 385, 387, 263, 373, 380]);

            // Throttle UI update of current EAR state to prevent lagging
            if (perfNow - lastStateUpdateRef.current > 80) {
              setCurrentEAR({ left: leftEAR, right: rightEAR });
              lastStateUpdateRef.current = perfNow;
            }

            // PATTERN ENGINE STATE MACHINE
            const isEligibleForLiveness = (
              authModeRef.current === 'liveness' &&
              livenessActiveRef.current &&
              !isRegisteringRef.current &&
              usernameRef.current &&
              !loadingRef.current &&
              !userRef.current
            );

            if (isEligibleForLiveness) {
              // Map continuous EAR values into binary eye states with hysteresis
              const leftState = (leftEAR < 0.22) ? 'CLOSED' : (leftEAR >= 0.24 ? 'OPEN' : eyeStateRef.current.left);
              const rightState = (rightEAR < 0.22) ? 'CLOSED' : (rightEAR >= 0.24 ? 'OPEN' : eyeStateRef.current.right);
              
              const prevLeftState = eyeStateRef.current.left;
              
              // Detect state changes and record closure timestamps
              if (leftState === 'CLOSED' && prevLeftState === 'OPEN') {
                leftCloseTimeRef.current = perfNow;
              }
              
              // Keep rolling buffer of active open-eye frames for authenticating snapshots
              if (leftState === 'OPEN' && rightState === 'OPEN') {
                if (rollingFramesRef.current.length >= 3) {
                  rollingFramesRef.current.shift();
                }
                const b64 = captureFrame(video);
                if (b64) rollingFramesRef.current.push(b64);
              }
              
              // HARDCODED DOUBLE EYE BLINK STATE MACHINE
              if (patternStepRef.current === 0) {
                // Step 0: Waiting for both eyes to close
                if (leftEAR < 0.22 && rightEAR < 0.22) {
                  patternStepRef.current = 1;
                  setPatternStep(1);
                  setPatternProgressText("Blink 1 in progress...");
                  leftCloseTimeRef.current = perfNow;
                  closedFrameRef.current = captureFrame(video);
                }
              } else if (patternStepRef.current === 1) {
                // Step 1: Waiting for both eyes to open
                const duration = perfNow - leftCloseTimeRef.current;
                if (leftEAR >= 0.24 && rightEAR >= 0.24) {
                  if (duration >= 50 && duration <= 800) {
                    patternStepRef.current = 2;
                    setPatternStep(2);
                    setPatternProgressText("Blink 1/2 complete. Blink again.");
                    // Reset action timer for Step 2 so we don't instantly timeout
                    lastPatternActionTimeRef.current = perfNow;
                  } else {
                    patternStepRef.current = 0;
                    setPatternStep(0);
                    setLivenessActive(false);
                    setPatternProgressText("Invalid password");
                    showToast("Invalid password", true);
                  }
                }
              } else if (patternStepRef.current === 2) {
                // Step 2: Waiting for second closure
                if (leftEAR < 0.22 && rightEAR < 0.22) {
                  patternStepRef.current = 3;
                  setPatternStep(3);
                  setPatternProgressText("Blink 2 in progress...");
                  leftCloseTimeRef.current = perfNow;
                }
              } else if (patternStepRef.current === 3) {
                // Step 3: Waiting for second open
                const duration = perfNow - leftCloseTimeRef.current;
                if (leftEAR >= 0.24 && rightEAR >= 0.24) {
                  if (duration >= 50 && duration <= 800) {
                    patternStepRef.current = 4;
                    setPatternStep(4);
                    setLivenessActive(false);
                    setPatternProgressText("Liveness verified! Checking biometrics...");
                    
                    const openFrame = captureFrame(video);
                    const closedFrame = closedFrameRef.current || openFrame;
                    const preBlinkFrame = rollingFramesRef.current[0] || openFrame;
                    
                    triggerFaceLoginWithLiveness(usernameRef.current, [preBlinkFrame, closedFrame, openFrame]);
                  } else {
                    patternStepRef.current = 0;
                    setPatternStep(0);
                    setLivenessActive(false);
                    setPatternProgressText("Invalid password");
                    showToast("Invalid password", true);
                  }
                }
              }
              
              // Update state tracker
              eyeStateRef.current.left = leftState;
              eyeStateRef.current.right = rightState;
            }
          } else {
            currentLandmarksRef.current = null;
          }

          // Render & process Hand mesh
          if (needHandMesh && handResults && handResults.landmarks && handResults.landmarks.length > 0) {
            const handLandmarks = handResults.landmarks[0];
            const handednessObj = (handResults.handedness && handResults.handedness[0] && handResults.handedness[0][0]) || {};
            const handLabel = handednessObj.categoryName || handednessObj.label || handednessObj.displayName || "";
            
            currentHandLandmarksRef.current = { landmarks: handLandmarks, label: handLabel };
            if (isRegisteringRef.current) {
              drawNeonHandMesh(ctx, handLandmarks, canvas.width, canvas.height);
            }

            // Real-time capturing during active gesture challenge
            const isEligibleForGesture = (
              authModeRef.current === 'gesture' &&
              gestureActiveRef.current &&
              !isRegisteringRef.current &&
              usernameRef.current &&
              !loadingRef.current &&
              !userRef.current
            );

            if (isEligibleForGesture) {
              if (handLabel.toLowerCase() !== 'right') {
                consecutiveLeftHandFrames.current += 1;
                if (consecutiveLeftHandFrames.current >= 5) {
                  setGestureActive(false);
                  showToast("Invalid password", true);
                }
              } else {
                consecutiveLeftHandFrames.current = 0;
                const data = extractHandData(handLandmarks);
                if (data) {
                  if (capturedHandFrames.current.length < 5) {
                    capturedHandFrames.current.push(data);
                    
                    if (capturedHandFrames.current.length >= 5) {
                      setGestureActive(false);
                      processGestureAndLogin();
                    }
                  }
                }
              }
            }
          } else {
            currentHandLandmarksRef.current = null;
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
  }, [streamActive, landmarker, handLandmarker]);

  const handlePasswordLogin = async (e) => {
    e.preventDefault();
    if (!username || !password) {
      showToast('Please enter both username and password.');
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
      showToast('Cannot connect to auth server.');
      setLoading(false);
    }
  };

  // STEP 2: Direct Face Login (no blink needed)
  const handleDirectFaceLogin = async () => {
    if (!username) {
      showToast('Please enter your username to log in with Face Lock.');
      return;
    }

    if (!videoRef.current || !streamActive) {
      showToast('Webcam is not active.');
      return;
    }

    setLoading(true);
    showToast('Scanning face snapshot...', false);

    // Capture 3 frames spaced 100ms apart for robustness
    const images = [];
    const captureCanvas = document.createElement('canvas');
    captureCanvas.width = 320;
    captureCanvas.height = 240;
    const captureCtx = captureCanvas.getContext('2d');

    const captureNext = (idx) => {
      if (idx >= 3) {
        sendDirectFaceLogin(images);
        return;
      }
      if (videoRef.current) {
        captureCtx.drawImage(videoRef.current, 0, 0, captureCanvas.width, captureCanvas.height);
        const b64 = captureCanvas.toDataURL('image/jpeg', 0.6);
        images.push(b64);
      }
      setTimeout(() => captureNext(idx + 1), 100);
    };

    captureNext(0);
  };

  const sendDirectFaceLogin = async (images) => {
    try {
      const response = await fetch(`${API_BASE_URL}/api/auth/face-login`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ 
          username: username, 
          images,
          liveness_verified: true // Step 2 directly authenticates face matching
        }),
      });

      const data = await response.json();

      if (response.ok) {
        showToast('Access Granted: Face match verified!', false);
        setLoginMethod('face');
        stopCamera();
        setTimeout(() => {
          setUser(data.user);
          setLoading(false);
        }, 500);
      } else {
        showToast(data.detail || 'Biometric mismatch');
        setLoading(false);
      }
    } catch (err) {
      showToast('Face authentication request failed.');
      setLoading(false);
    }
  };

  // STEP 3: Liveness Pattern Auth trigger
  const triggerFaceLoginWithLiveness = async (targetUsername, images) => {
    setLoading(true);
    
    try {
      const response = await fetch(`${API_BASE_URL}/api/auth/face-login`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ 
          username: targetUsername, 
          images,
          liveness_verified: true
        }),
      });

      const data = await response.json();

      if (response.ok) {
        showToast('Access Granted: Face & liveness verified!', false);
        setLoginMethod('liveness');
        stopCamera();
        setTimeout(() => {
          setUser(data.user);
          setLoading(false);
        }, 500);
      } else {
        showToast("Invalid password", true);
        setLoading(false);
        setLivenessActive(false);
        resetLivenessState();
      }
    } catch (err) {
      showToast("Invalid password", true);
      setLoading(false);
      setLivenessActive(false);
      resetLivenessState();
    }
  };

  // Trigger Liveness challenge manually on click
  const handleStartLivenessChallenge = () => {
    if (!username) {
      showToast('Please enter your username to start the challenge.');
      return;
    }
    if (!videoRef.current || !streamActive) {
      showToast('Camera is not active.');
      return;
    }
    const perfNow = performance.now();
    lastPatternActionTimeRef.current = perfNow;
    setLivenessActive(true);
    resetLivenessState();
    showToast('Liveness challenge active. Perform eye pattern now.', false);
  };

  // STEP 4: Trigger Gesture challenge manually on click
  const handleStartGestureChallenge = () => {
    if (!username) {
      showToast('Please enter your username to start the challenge.');
      return;
    }
    if (!videoRef.current || !streamActive) {
      showToast('Camera is not active.');
      return;
    }
    const perfNow = performance.now();
    lastPatternActionTimeRef.current = perfNow;
    capturedHandFrames.current = [];
    consecutiveLeftHandFrames.current = 0;
    setGestureActive(true);
    showToast('Gesture challenge active. Present hand pattern.', false);
  };

  const processGestureAndLogin = () => {
    const frames = capturedHandFrames.current;
    if (frames.length === 0) return;

    // Majority vote pattern
    const patternsMap = {};
    frames.forEach(f => {
      const key = f.pattern.join(',');
      patternsMap[key] = (patternsMap[key] || 0) + 1;
    });
    const bestPatternStr = Object.keys(patternsMap).reduce((a, b) => patternsMap[a] > patternsMap[b] ? a : b);
    const finalPattern = bestPatternStr.split(',').map(Number);
    
    // Average geometry ratios for majority pattern frames
    const avgGeometry = Array(9).fill(0);
    let count = 0;
    frames.forEach(f => {
      if (f.pattern.join(',') === bestPatternStr) {
        for (let i = 0; i < 9; i++) {
          avgGeometry[i] += f.geometry[i];
        }
        count++;
      }
    });
    for (let i = 0; i < 9; i++) {
      avgGeometry[i] /= count;
    }

    console.log("Captured gesture pattern:", finalPattern, "ratios:", avgGeometry);
    triggerGestureLogin(usernameRef.current, finalPattern, avgGeometry);
  };

  const triggerGestureLogin = async (targetUsername, pattern, geometry) => {
    setLoading(true);
    
    try {
      const response = await fetch(`${API_BASE_URL}/api/auth/gesture-login`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ 
          username: targetUsername, 
          pattern, 
          geometry
        }),
      });

      const data = await response.json();

      if (response.ok) {
        showToast('Access Granted: Gesture verified!', false);
        setLoginMethod('gesture');
        stopCamera();
        setTimeout(() => {
          setUser(data.user);
          setLoading(false);
        }, 500);
      } else {
        console.warn("Gesture authentication rejected by backend:", data.detail);
        console.warn(`Detected: [${pattern.join(', ')}], Expected: [${regGesturePattern && regGesturePattern.length > 0 ? regGesturePattern.join(', ') : 'unknown'}]`);
        showToast("Invalid password", true);
        setLoading(false);
        setGestureActive(false);
      }
    } catch (err) {
      console.error("Gesture login communication error:", err);
      showToast("Invalid password", true);
      setLoading(false);
      setGestureActive(false);
    }
  };

  // Face/Gesture Registration Flow
  const handleRegAuth = async (e) => {
    e.preventDefault();
    if (!regUsername || !regPassword) {
      showToast('Please enter both credentials to proceed.');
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
          if (regType === 'face') {
            setRegisterStep('face-record');
          } else {
            setRegisterStep('gesture-intro');
          }
          setLoading(false);
        }, 500);
      } else {
        const data = await response.json();
        showToast(data.detail || 'Access Denied: Invalid credentials');
        setLoading(false);
      }
    } catch (err) {
      showToast('Cannot connect to auth server.');
      setLoading(false);
    }
  };

  const getDynamicPrompt = () => {
    if (recordProgress <= 20) return "Look STRAIGHT at the camera 🧑‍💼";
    if (recordProgress <= 40) return "Slowly turn your head to the LEFT ⬅️";
    if (recordProgress <= 60) return "Slowly turn your head to the RIGHT ➡️";
    if (recordProgress <= 80) return "Slowly tilt your head UP ⬆️";
    return "Slowly tilt your head DOWN ⬇️";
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
        setRegisterStep('face-ready');
      }
    }, intervalTime);
  };

  const startRecordingGesture = () => {
    if (isCapturingGesture) return;
    if (!handLandmarker) {
      showToast('Hand tracking engine is not ready.');
      return;
    }

    setIsCapturingGesture(true);
    setRecordProgress(0);
    
    let frames = [];
    let count = 0;
    const totalFrames = 20;
    const intervalTime = 100; // 100ms interval (2 seconds total)

    const gestureInterval = setInterval(() => {
      const currentHand = currentHandLandmarksRef.current;
      if (currentHand && currentHand.landmarks) {
        if (currentHand.label.toLowerCase() !== 'right') {
          // Send explicit user warning during training if they show the wrong hand
          showToast("Please use your RIGHT hand.", true);
        } else {
          const data = extractHandData(currentHand.landmarks);
          if (data) {
            frames.push(data);
          }
        }
      }

      count++;
      setRecordProgress(Math.min(100, Math.floor((count / totalFrames) * 100)));

      if (count >= totalFrames) {
        clearInterval(gestureInterval);
        setIsCapturingGesture(false);

        if (frames.length < 5) {
          showToast('Failed to record stable right hand patterns. Try again.', true);
          return;
        }

        // Determine majority vote pattern
        const patternsMap = {};
        frames.forEach(f => {
          const key = f.pattern.join(',');
          patternsMap[key] = (patternsMap[key] || 0) + 1;
        });
        const bestPatternStr = Object.keys(patternsMap).reduce((a, b) => patternsMap[a] > patternsMap[b] ? a : b);
        const finalPattern = bestPatternStr.split(',').map(Number);
        
        // Average geometry ratios for majority pattern frames
        const avgGeometry = Array(9).fill(0);
        let validFramesCount = 0;
        frames.forEach(f => {
          if (f.pattern.join(',') === bestPatternStr) {
            for (let i = 0; i < 9; i++) {
              avgGeometry[i] += f.geometry[i];
            }
            validFramesCount++;
          }
        });
        for (let i = 0; i < 9; i++) {
          avgGeometry[i] /= validFramesCount;
        }

        setRegGesturePattern(finalPattern);
        setRegGestureGeometry(avgGeometry);
        console.log("Registered gesture pattern:", finalPattern, "ratios:", avgGeometry);
        showToast('Gesture pattern and ratios captured successfully!', false);
        setRegisterStep('gesture-ready');
      }
    }, intervalTime);
  };

  const handleRegSubmit = async () => {
    setLoading(true);
    setRegisterStep('saving');

    try {
      if (regType === 'face') {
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
          setRegisterStep('face-ready');
        }
      } else {
        // Submit Gesture Biometrics to backend
        const gestureRes = await fetch(`${API_BASE_URL}/api/auth/register-gesture`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            username: regUsername,
            password: regPassword,
            pattern: regGesturePattern,
            geometry: regGestureGeometry
          }),
        });

        if (gestureRes.ok) {
          showToast('Gesture lock biometric profile registered successfully!', false);
          setRegisterStep('done');
        } else {
          const err = await gestureRes.json();
          showToast(err.detail || 'Gesture training failed.');
          setRegisterStep('gesture-ready');
        }
      }
    } catch (err) {
      showToast('Biometric saving failed.');
      setRegisterStep(regType === 'face' ? 'face-ready' : 'gesture-ready');
    } finally {
      setLoading(false);
    }
  };

  const resetRegistration = () => {
    setIsRegistering(false);
    setRegisterStep('auth');
    setRegUsername('');
    setRegPassword('');
    setIsCapturingGesture(false);
    setRecordProgress(0);
    setRegGesturePattern([]);
    setRegGestureGeometry([]);
    setCapturedImages([]);
    setIsCapturingPose(false);
    setSecondsRemaining(15);
    resetLivenessState();
  };

  const handleLogout = () => {
    setUser(null);
    setUsername('');
    setPassword('');
    setAuthMode('password');
    resetRegistration();
  };

  // Login View
  const renderLogin = () => {
    const needMesh = authMode === 'face' || authMode === 'liveness' || authMode === 'gesture';
    
    return (
      <div className="container" style={{ height: needMesh ? '670px' : '580px' }}>
        <div className="logo-container">
          <div className="logo-icon">
            <svg fill="none" stroke="currentColor" strokeWidth="1.5" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
              <path strokeLinecap="round" strokeLinejoin="round" d="M16.5 10.5V6.75a4.5 4.5 0 10-9 0v3.75m-.75 11.25h10.5a2.25 2.25 0 002.25-2.25v-6.75a2.25 2.25 0 00-2.25-2.25H6.75a2.25 2.25 0 00-2.25 2.25v6.75a2.25 2.25 0 002.25 2.25z" />
            </svg>
          </div>
          <h1 className="title">AEGIS SYSTEM</h1>
          <p className="subtitle">Biometric access control interface</p>
        </div>

        {/* 4-Way Authentication Switch */}
        <div className="mode-switch-container" style={{ gap: '2px' }}>
          <button 
            type="button" 
            className={`mode-btn ${authMode === 'password' ? 'active' : ''}`}
            onClick={() => setAuthMode('password')}
            disabled={loading}
            style={{ fontSize: '10px', padding: '8px 2px' }}
          >
            Password
          </button>
          <button 
            type="button" 
            className={`mode-btn ${authMode === 'face' ? 'active' : ''}`}
            onClick={() => setAuthMode('face')}
            disabled={loading || engineLoading}
            style={{ fontSize: '10px', padding: '8px 2px' }}
          >
            Face Lock
          </button>
          <button 
            type="button" 
            className={`mode-btn ${authMode === 'liveness' ? 'active' : ''}`}
            onClick={() => setAuthMode('liveness')}
            disabled={loading || engineLoading}
            style={{ fontSize: '10px', padding: '8px 2px' }}
          >
            Liveness Lock
          </button>
          <button 
            type="button" 
            className={`mode-btn ${authMode === 'gesture' ? 'active' : ''}`}
            onClick={() => setAuthMode('gesture')}
            disabled={loading || handEngineLoading}
            style={{ fontSize: '10px', padding: '8px 2px' }}
          >
            {handEngineLoading ? 'Loading...' : 'Gesture Lock'}
          </button>
        </div>

        {authMode === 'password' && (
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
        )}

        {authMode === 'face' && (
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
                      <div className="hud-display" style={{
                        position: 'absolute',
                        bottom: '10px',
                        left: '10px',
                        right: '10px',
                        zIndex: 5,
                        background: 'rgba(15, 23, 42, 0.75)',
                        padding: '6px 10px',
                        borderRadius: '6px',
                        fontFamily: 'monospace',
                        fontSize: '11px',
                        color: 'var(--accent-hover)',
                        border: '1px solid rgba(255, 255, 255, 0.1)',
                        display: 'flex',
                        justifyContent: 'space-between',
                        pointerEvents: 'none'
                      }}>
                        <span>FACE RECOGNITION</span>
                        <span>READY</span>
                      </div>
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
              onClick={handleDirectFaceLogin}
              disabled={loading || !streamActive || !username}
            >
              {loading ? <div className="spinner"></div> : !username ? 'Enter Username First' : 'Scan Face to Unlock'}
            </button>
          </div>
        )}

        {authMode === 'liveness' && (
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

            <div className="camera-box" style={{ height: '240px', marginBottom: '15px' }}>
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
                      
                      {/* Advanced Dual EAR HUD Overlay */}
                      <div className="hud-display" style={{
                        position: 'absolute',
                        bottom: '8px',
                        left: '8px',
                        right: '8px',
                        zIndex: 5,
                        background: 'rgba(15, 23, 42, 0.85)',
                        padding: '6px 10px',
                        borderRadius: '6px',
                        fontFamily: 'monospace',
                        fontSize: '10px',
                        color: 'var(--accent-hover)',
                        border: '1px solid rgba(255, 255, 255, 0.1)',
                        display: 'flex',
                        flexDirection: 'column',
                        gap: '2px',
                        pointerEvents: 'none'
                      }}>
                        <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                          <span style={{ color: currentEAR.left < 0.22 ? 'var(--success-color)' : 'var(--text-secondary)' }}>
                            L-EAR: {currentEAR.left.toFixed(3)}
                          </span>
                          <span style={{ color: currentEAR.right < 0.22 ? 'var(--success-color)' : 'var(--text-secondary)' }}>
                            R-EAR: {currentEAR.right.toFixed(3)}
                          </span>
                          <span>THR: &lt; 0.22</span>
                        </div>
                        <div style={{ borderTop: '1px solid rgba(255, 255, 255, 0.05)', paddingTop: '2px', color: 'var(--text-primary)', fontWeight: 'bold' }}>
                          LIVENESS: {livenessActive ? patternProgressText : "Challenge Inactive"}
                        </div>
                      </div>
                    </>
                  ) : (
                    <div className="camera-placeholder">
                      <div className="spinner" style={{ borderColor: 'var(--text-secondary)' }}></div>
                      <p style={{ marginTop: '10px', fontSize: '12px', color: 'var(--text-secondary)' }}>
                        Initializing Mesh...
                      </p>
                    </div>
                  )}
                </>
              )}
            </div>

            <button 
              type="button" 
              className="submit-btn scan-btn" 
              style={{ background: 'linear-gradient(135deg, var(--accent-color) 0%, #7c3aed 100%)', boxShadow: '0 4px 12px rgba(139, 92, 246, 0.3)', cursor: 'pointer' }}
              onClick={handleStartLivenessChallenge}
              disabled={loading || !streamActive || !username}
            >
              {loading ? (
                <div className="spinner"></div>
              ) : !username ? (
                'Enter Username First'
              ) : livenessActive ? (
                'Challenge Active...'
              ) : (
                'Liveness Challenge Active'
              )}
            </button>
          </div>
        )}

        {authMode === 'gesture' && (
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

            <div className="camera-box" style={{ height: '240px', marginBottom: '15px', borderColor: 'var(--success-color)' }}>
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
                      <div className="camera-scan"></div>
                      
                      <div className="hud-display" style={{
                        position: 'absolute',
                        bottom: '8px',
                        left: '8px',
                        right: '8px',
                        zIndex: 5,
                        background: 'rgba(15, 23, 42, 0.85)',
                        padding: '6px 10px',
                        borderRadius: '6px',
                        fontFamily: 'monospace',
                        fontSize: '10px',
                        color: 'var(--accent-hover)',
                        border: '1px solid rgba(255, 255, 255, 0.1)',
                        display: 'flex',
                        flexDirection: 'column',
                        pointerEvents: 'none'
                      }}>
                        <div style={{ fontWeight: 'bold' }}>
                          GESTURE: {gestureActive ? "Challenge active. Show hand pattern." : "Challenge Inactive"}
                        </div>
                      </div>
                    </>
                  ) : (
                    <div className="camera-placeholder">
                      <div className="spinner" style={{ borderColor: 'var(--text-secondary)' }}></div>
                      <p style={{ marginTop: '10px', fontSize: '12px', color: 'var(--text-secondary)' }}>
                        Initializing Hand Mesh...
                      </p>
                    </div>
                  )}
                </>
              )}
            </div>

            <button 
              type="button" 
              className="submit-btn scan-btn" 
              style={{ background: 'linear-gradient(135deg, var(--accent-color) 0%, #7c3aed 100%)', boxShadow: '0 4px 12px rgba(139, 92, 246, 0.3)', cursor: 'pointer' }}
              onClick={handleStartGestureChallenge}
              disabled={loading || !streamActive || !username}
            >
              {loading ? (
                <div className="spinner"></div>
              ) : !username ? (
                'Enter Username First'
              ) : gestureActive ? (
                'Challenge Active...'
              ) : (
                'Gesture Challenge Active'
              )}
            </button>
          </div>
        )}

        {authMode === 'gesture' ? (
          <p 
            onClick={() => { setRegType('gesture'); setIsRegistering(true); setRegisterStep('auth'); }} 
            style={{ color: 'var(--accent-color)', cursor: 'pointer', fontSize: '13px', marginTop: '15px', fontWeight: 600 }}
          >
            Setup / Train Gesture Lock
          </p>
        ) : (
          <p 
            onClick={() => { setRegType('face'); setIsRegistering(true); setRegisterStep('auth'); }} 
            style={{ color: 'var(--accent-color)', cursor: 'pointer', fontSize: '13px', marginTop: '15px', fontWeight: 600 }}
          >
            Setup / Train Face Lock
          </p>
        )}

        {toast.show && (
          <div 
            className={`alert-toast ${toast.isError ? 'alert-error' : 'alert-success'}`}
            style={{ bottom: needMesh ? '20px' : '25px' }}
          >
            {toast.message}
          </div>
        )}
      </div>
    );
  };

  // Biometric Enrollment Wizard
  const renderRegisterBiometrics = () => {
    const isAuth = registerStep === 'auth';
    const isSaving = registerStep === 'saving';
    const isDone = registerStep === 'done';
    const isGestureRecord = registerStep === 'gesture-record';
    const isGestureIntro = registerStep === 'gesture-intro';
    const isGestureReady = registerStep === 'gesture-ready';
    const isFaceRecord = registerStep === 'face-record';
    const isFaceReady = registerStep === 'face-ready';

    let containerHeight = '580px';
    if (!isAuth && !isSaving && !isDone && !isGestureReady && !isFaceReady) {
      containerHeight = '680px';
    }

    return (
      <div className="container" style={{ height: containerHeight }}>
        <div className="logo-container" style={{ marginBottom: '15px' }}>
          <h1 className="title" style={{ fontSize: '20px' }}>
            {regType === 'face' ? 'FACE LOCK SETUP' : 'GESTURE LOCK SETUP'}
          </h1>
          <p className="subtitle">
            {regType === 'face' ? 'Real-time 3D landmark mesh capture' : 'Real-time landmark capture wizard'}
          </p>
        </div>

        {isAuth && (
          <form className="form-container" onSubmit={handleRegAuth} style={{ width: '100%' }}>
            <p style={{ fontSize: '13px', color: 'var(--text-secondary)', marginBottom: '20px', lineHeight: '1.4' }}>
              Confirm your system credentials to begin {regType === 'face' ? 'Face Lock' : 'Gesture Lock'} enrollment.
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

        {isFaceRecord && (
          <div className="face-auth-container" style={{ width: '100%', display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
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
                    <div className="camera-mask" style={{ border: '2px dashed var(--accent-color)' }}></div>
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

        {isFaceReady && (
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

        {isGestureIntro && (
          <div style={{ width: '100%', display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
            <p style={{ fontSize: '13px', color: 'var(--text-secondary)', marginBottom: '20px', lineHeight: '1.4' }}>
              Hold up your RIGHT hand in front of the camera and form your custom finger pattern (e.g. peace sign).
            </p>
            <div className="camera-box" style={{ borderColor: 'var(--success-color)' }}>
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
              {!streamActive && (
                <div className="camera-placeholder"><div className="spinner"></div></div>
              )}
            </div>
            <button className="submit-btn scan-btn" onClick={() => setRegisterStep('gesture-record')}>
              Continue to Capture
            </button>
          </div>
        )}

        {isGestureRecord && (
          <div style={{ width: '100%', display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
            <div style={{ minHeight: '50px', marginBottom: '10px' }}>
              <p style={{ fontSize: '14px', fontWeight: 700 }}>
                {isCapturingGesture ? "Analyzing hand geometry structure..." : "Hold your pattern steady inside the camera box"}
              </p>
            </div>
            {isCapturingGesture && (
              <div style={{ width: '100%', marginBottom: '15px' }}>
                <div style={{ width: '100%', height: '6px', backgroundColor: 'rgba(255,255,255,0.1)', borderRadius: '3px', overflow: 'hidden' }}>
                  <div style={{ width: `${recordProgress}%`, height: '100%', backgroundColor: 'var(--accent-color)', transition: 'width 0.1s linear' }} />
                </div>
              </div>
            )}
            <div className="camera-box" style={{ borderColor: 'var(--success-color)' }}>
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
              {!streamActive && (
                <div className="camera-placeholder"><div className="spinner"></div></div>
              )}
            </div>
            <button className="submit-btn" onClick={startRecordingGesture} disabled={!streamActive || isCapturingGesture}>
              {isCapturingGesture ? `Recording Hand (${recordProgress}%)` : 'Start 2s Gesture Recording'}
            </button>
          </div>
        )}

        {isGestureReady && (
          <div style={{ width: '100%', display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
            <div style={{ color: 'var(--success-color)', marginBottom: '15px' }}>
              <svg fill="none" stroke="currentColor" strokeWidth="2" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg" style={{ width: '60px', height: '60px' }}>
                <path strokeLinecap="round" strokeLinejoin="round" d="M9 12.75L11.25 15 15 9.75M21 12c0 1.268-.63 2.39-1.593 3.068a3.745 3.745 0 01-1.043 3.296 3.745 3.745 0 01-3.296 1.043A3.745 3.745 0 0110 21c-1.268 0-2.39-.63-3.068-1.593a3.746 3.746 0 01-3.296-1.043 3.745 3.745 0 01-1.043-3.296A3.745 3.745 0 013 12z" />
              </svg>
            </div>
            <h2 style={{ fontSize: '18px', fontWeight: 600, marginBottom: '10px' }}>Gesture Captured</h2>
            <p style={{ fontSize: '13px', color: 'var(--text-secondary)', marginBottom: '25px', lineHeight: '1.4' }}>
              Biometric mapping complete! Your custom right-hand finger pattern and structural ratios have been captured. Click below to compile and save your security credentials.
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
            <p style={{ fontSize: '14px', fontWeight: 600 }}>
              {regType === 'face' ? 'Tuning Face Recognition Engine...' : 'Tuning Security Engines...'}
            </p>
            <p style={{ fontSize: '12px', color: 'var(--text-secondary)', marginTop: '5px' }}>
              {regType === 'face' ? 'Extracting 128D SFace characteristic embeddings...' : 'Extracting physical characteristic embeddings...'}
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
            <h2 style={{ fontSize: '18px', fontWeight: 600, marginBottom: '10px' }}>
              {regType === 'face' ? 'Biometrics Registered' : 'Credentials Enrolled'}
            </h2>
            <p style={{ fontSize: '13px', color: 'var(--text-secondary)', marginBottom: '25px', lineHeight: '1.4' }}>
              {regType === 'face' 
                ? 'Face Lock profile compiled successfully! You can now log in securely using Face Lock with your username.'
                : 'Your Aegis biometric profile has been successfully compiled and stored. You can now use gesture lock to authenticate.'}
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
        Method: {loginMethod === 'gesture' ? 'Security Tier 4 (Gesture Biometric)' : loginMethod === 'liveness' ? 'Security Tier 3 (Pattern Liveness)' : loginMethod === 'face' ? 'Security Tier 2 (Face Biometric)' : 'Security Tier 1 (Password)'}
      </p>

      <div className="modules-box">
        <h2 className="modules-title">System Modules</h2>
        
        {/* Face Lock Status */}
        <div className={`module-row ${(loginMethod === 'face' || loginMethod === 'liveness' || loginMethod === 'gesture') ? 'active-module' : ''}`}>
          <div className="module-info">
            <svg fill="none" stroke="currentColor" strokeWidth="1.5" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
              <path strokeLinecap="round" strokeLinejoin="round" d="M15.182 15.182a4.5 4.5 0 01-6.364 0M21 12a9 9 0 11-18 0 9 9 0 0118 0zM9.75 9.75c0 .414-.168.75-.375.75S9 10.164 9 9.75 9.168 9 9.375 9s.375.336.375.75zm-.375 0h.008v.015h-.008V9.75zm5.625 0c0 .414-.168.75-.375.75s-.375-.336-.375-.75.168-.75.375-.75.375.336.375.75zm-.375 0h.008v.015h-.008V9.75z" />
            </svg>
            <span style={{ fontWeight: (loginMethod === 'face' || loginMethod === 'liveness' || loginMethod === 'gesture') ? 600 : 400, color: (loginMethod === 'face' || loginMethod === 'liveness' || loginMethod === 'gesture') ? 'var(--text-primary)' : 'var(--text-secondary)' }}>Face Lock</span>
          </div>
          <span className={`module-badge ${(loginMethod === 'face' || loginMethod === 'liveness' || loginMethod === 'gesture') ? 'active-badge' : ''}`}>
            {(loginMethod === 'face' || loginMethod === 'liveness' || loginMethod === 'gesture') ? 'Active' : 'Step 2'}
          </span>
        </div>

        {/* Eye Blink Liveness Status */}
        <div className={`module-row ${(loginMethod === 'liveness' || loginMethod === 'gesture') ? 'active-module' : ''}`}>
          <div className="module-info">
            <svg fill="none" stroke="currentColor" strokeWidth="1.5" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
              <path strokeLinecap="round" strokeLinejoin="round" d="M2.036 12.322a1.012 1.012 0 010-.639C3.423 7.51 7.36 4.5 12 4.5c4.638 0 8.573 3.007 9.963 7.178.07.207.07.431 0 .639C20.577 16.49 16.64 19.5 12 19.5c-4.638 0-8.573-3.007-9.963-7.178z" />
              <path strokeLinecap="round" strokeLinejoin="round" d="M15 12a3 3 0 11-6 0 3 3 0 016 0z" />
            </svg>
            <span style={{ fontWeight: (loginMethod === 'liveness' || loginMethod === 'gesture') ? 600 : 400, color: (loginMethod === 'liveness' || loginMethod === 'gesture') ? 'var(--text-primary)' : 'var(--text-secondary)' }}>Pattern Liveness</span>
          </div>
          <span className={`module-badge ${(loginMethod === 'liveness' || loginMethod === 'gesture') ? 'active-badge' : ''}`}>
            {(loginMethod === 'liveness' || loginMethod === 'gesture') ? 'Active' : 'Step 3'}
          </span>
        </div>

        {/* Gesture Lock Status */}
        <div className={`module-row ${loginMethod === 'gesture' ? 'active-module' : ''}`}>
          <div className="module-info">
            <svg fill="none" stroke="currentColor" strokeWidth="1.5" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
              <path strokeLinecap="round" strokeLinejoin="round" d="M10.05 4.575a1 1 0 01.83.94l-.046 2.014a2.776 2.776 0 00.785 1.9l1.637 1.637a2.776 2.776 0 001.9.785l2.014-.046a1 1 0 01.94.83l.52 3.125a1 1 0 01-.628 1.089l-2.94 1.176" />
              <path strokeLinecap="round" strokeLinejoin="round" d="M12 9V2m-3.5 7V4.5m7 4.5V3" />
            </svg>
            <span style={{ fontWeight: loginMethod === 'gesture' ? 600 : 400, color: loginMethod === 'gesture' ? 'var(--text-primary)' : 'var(--text-secondary)' }}>Gesture Lock</span>
          </div>
          <span className={`module-badge ${loginMethod === 'gesture' ? 'active-badge' : ''}`}>
            {loginMethod === 'gesture' ? 'Active' : 'Step 4'}
          </span>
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
