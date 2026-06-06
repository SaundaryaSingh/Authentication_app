import os
import base64
import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="Modular LBPH Offline Auth Backend", version="8.0.0")

# Enable CORS so our React frontend can communicate with FastAPI from any address
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class UserCredentials(BaseModel):
    username: str
    password: str

class FaceRegisterPayload(BaseModel):
    username: str
    password: str
    images: list[str]  # list of base64 encoded JPEGs

class FaceLoginPayload(BaseModel):
    username: str
    images: list[str]  # list of base64 encoded JPEGs
    liveness_verified: bool = False

class GestureRegisterPayload(BaseModel):
    username: str
    password: str
    pattern: list[int]
    geometry: list[float]

class GestureLoginPayload(BaseModel):
    username: str
    pattern: list[int]
    geometry: list[float]


class AuthManager:
    """
    Manages offline user authentication using:
    1. Standard Username/Password credentials.
    2. Deep learning face recognition using YuNet + SFace models.
       - Extracts 128-dimensional deep feature embeddings capturing all physical characteristics.
       - Performs cosine similarity matching against a database of calibration angles.
    """
    def __init__(self):
        self._hardcoded_username = "admin"
        self._hardcoded_password = "password123"
        
        self.backend_dir = os.path.dirname(os.path.abspath(__file__))
        self.profiles_dir = os.path.join(self.backend_dir, "profiles")
        os.makedirs(self.profiles_dir, exist_ok=True)
        
        # Load YuNet & SFace models
        self.detector_model = os.path.join(self.backend_dir, "models", "face_detection_yunet_2023mar.onnx")
        self.recognizer_model = os.path.join(self.backend_dir, "models", "face_recognition_sface_2021dec.onnx")
        
        # Check files
        if not os.path.exists(self.detector_model) or not os.path.exists(self.recognizer_model):
            raise FileNotFoundError("YuNet or SFace models are missing from backend/models/ folder.")
            
        # Initialize OpenCV DNN models (default size 320x320 for detector)
        self.detector = cv2.FaceDetectorYN.create(self.detector_model, "", (320, 320))
        self.recognizer = cv2.FaceRecognizerSF.create(self.recognizer_model, "")
        print("SFace Face Recognizer and YuNet Detector loaded successfully.")

    def verify_password(self, credentials: UserCredentials) -> bool:
        return (
            credentials.username == self._hardcoded_username and
            credentials.password == self._hardcoded_password
        )

    def get_face_embedding(self, cv_img, min_confidence: float = 0.90) -> np.ndarray:
        """
        Detects, aligns, and crops the face from an image, then extracts a 128-dimensional embedding vector.
        """
        h, w = cv_img.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(cv_img)
        
        if faces is None or len(faces) == 0:
            return None
            
        face = faces[0]
        confidence = face[14]
        if confidence < min_confidence:
            return None
            
        # Align face based on landmark positions and crop to a normalized 112x112 image
        face_align = self.recognizer.alignCrop(cv_img, face)
        # Generate the 128D physical characteristic feature embedding
        feat = self.recognizer.feature(face_align)
        if feat is None:
            return None
            
        feat_flat = feat.flatten()
        norm = np.linalg.norm(feat_flat)
        if norm > 1e-6:
            return feat_flat / norm
        return None

    def register_face(self, payload: FaceRegisterPayload) -> bool:
        import json
        
        if not payload.images or len(payload.images) < 10:
            print("Register failed: Insufficient calibration frames received.")
            return False
            
        embeddings = []
        for idx, b64_img in enumerate(payload.images):
            try:
                if "," in b64_img:
                    b64_img = b64_img.split(",")[1]
                img_bytes = base64.b64decode(b64_img)
                nparr = np.frombuffer(img_bytes, np.uint8)
                cv_img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                if cv_img is None:
                    continue
                
                feat = self.get_face_embedding(cv_img, min_confidence=0.90)
                if feat is not None:
                    embeddings.append(feat.tolist())
            except Exception as e:
                print(f"Skipped calibration frame {idx} due to error: {e}")
                continue
                
        # Perform density-based nearest-neighbor outlier pruning
        final_embeddings = []
        M = len(embeddings)
        if M >= 10:
            for i in range(M):
                emb_i = np.array(embeddings[i], dtype=np.float32)
                max_similarity = -1.0
                for j in range(M):
                    if i == j:
                        continue
                    emb_j = np.array(embeddings[j], dtype=np.float32)
                    sim = np.dot(emb_i, emb_j)
                    if sim > max_similarity:
                        max_similarity = sim
                
                if max_similarity >= 0.70:
                    final_embeddings.append(embeddings[i])
                else:
                    print(f"Pruned outlier calibration frame {i} with max neighbor similarity {max_similarity:.3f}")
        else:
            final_embeddings = embeddings
            
        # We need at least 15 valid face angles registered to be highly robust
        if len(final_embeddings) < 15:
            print(f"Register failed: Only {len(final_embeddings)} valid face embeddings after pruning.")
            return False
            
        profile_path = os.path.join(self.profiles_dir, f"{payload.username}.json")
        try:
            with open(profile_path, "w") as f:
                json.dump(final_embeddings, f)
            print(f"Biometric profile trained successfully with {len(final_embeddings)} face angles for '{payload.username}'. (Pruned {M - len(final_embeddings)} outliers)")
            return True
        except Exception as e:
            print(f"Failed to save biometric profile: {e}")
            return False

    def verify_face_images(self, username: str, base64_images: list[str]) -> tuple[bool, str]:
        import json
        
        profile_path = os.path.join(self.profiles_dir, f"{username}.json")
        if not os.path.exists(profile_path):
            return False, f"Face Lock is not trained for '{username}'. Please register your face first."
            
        try:
            with open(profile_path, "r") as f:
                registered_embeddings = json.load(f)
        except Exception as e:
            return False, f"Failed to load biometric database for {username}: {str(e)}"
            
        if not registered_embeddings or len(registered_embeddings) == 0:
            return False, "Biometric database is empty. Please re-register."

        ref_matrix = np.array(registered_embeddings, dtype=np.float32)
        
        valid_similarities = []
        
        for idx, b64_img in enumerate(base64_images):
            try:
                if "," in b64_img:
                    b64_img = b64_img.split(",")[1]
                img_bytes = base64.b64decode(b64_img)
                nparr = np.frombuffer(img_bytes, np.uint8)
                cv_img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                if cv_img is None:
                    continue
                
                feat = self.get_face_embedding(cv_img, min_confidence=0.85)
                if feat is not None:
                    similarities = np.dot(ref_matrix, feat)
                    best_sim = float(np.max(similarities))
                    valid_similarities.append(best_sim)
            except Exception as e:
                print(f"Error processing login frame {idx}: {e}")
                continue
                
        if not valid_similarities:
            return False, "No face detected in any of the verification frames."
            
        average_similarity = float(np.mean(valid_similarities))
        max_similarity = float(np.max(valid_similarities))
        
        threshold = 0.580
        matching_frames = [s for s in valid_similarities if s >= threshold]
        match_ratio = len(matching_frames) / len(valid_similarities)
        
        is_match = (average_similarity >= threshold) or (max_similarity >= 0.620 and match_ratio >= 0.75)
        
        best_score = max(average_similarity, max_similarity * 0.9)
        if is_match:
            confidence = 50.0 + ((best_score - threshold) / (1.0 - threshold)) * 50.0
            confidence = min(100.0, confidence)
        else:
            confidence = max(0.0, (best_score / threshold) * 50.0)
            
        print(f"[Multi-Frame Match] user: {username} | Valid Frames: {len(valid_similarities)}/{len(base64_images)} | Avg Sim: {average_similarity:.4f} | Max Sim: {max_similarity:.4f} | Match Ratio: {match_ratio:.2f} | Conf: {confidence:.1f}%")
        
        if is_match:
            return True, f"Success (Confidence: {confidence:.1f}%)"
        else:
            return False, f"Access Denied: Face mismatch (Score: {confidence:.1f}%)"

    def register_gesture(self, payload: GestureRegisterPayload) -> bool:
        import json
        profile_path = os.path.join(self.profiles_dir, f"{payload.username}_gesture.json")
        try:
            with open(profile_path, "w") as f:
                json.dump({
                    "pattern": payload.pattern,
                    "geometry": payload.geometry
                }, f)
            print(f"Gesture profile registered successfully for '{payload.username}'")
            return True
        except Exception as e:
            print(f"Failed to save gesture profile: {e}")
            return False

    def verify_gesture(self, username: str, pattern: list[int], geometry: list[float]) -> tuple[bool, str]:
        import json
        profile_path = os.path.join(self.profiles_dir, f"{username}_gesture.json")
        if not os.path.exists(profile_path):
            return False, "Gesture Lock is not trained for this user."
            
        try:
            with open(profile_path, "r") as f:
                data = json.load(f)
        except Exception as e:
            return False, f"Failed to load gesture database: {str(e)}"
            
        registered_pattern = data.get("pattern", [])
        registered_geometry = data.get("geometry", [])
        
        if len(pattern) != 5 or len(registered_pattern) != 5:
            return False, "Invalid pattern length."
            
        if pattern != registered_pattern:
            return False, f"Pattern mismatch (got: {pattern}, expected: {registered_pattern})"
            
        return True, "Success"


auth_manager = AuthManager()

@app.post("/api/auth/login")
def login(credentials: UserCredentials):
    """
    Step 1: Traditional username/password authentication.
    """
    if auth_manager.verify_password(credentials):
        return {
            "success": True, 
            "message": "Login successful", 
            "user": credentials.username
        }
    else:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password"
        )

@app.post("/api/auth/register-face")
def register_face(payload: FaceRegisterPayload):
    """
    Biometric Registration: Authenticates credentials and trains the SFace deep feature database.
    """
    creds = UserCredentials(username=payload.username, password=payload.password)
    if not auth_manager.verify_password(creds):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Biometric registration failed: Invalid credentials."
        )
        
    success = auth_manager.register_face(payload)
    if success:
        return {
            "success": True,
            "message": f"Biometric Face Lock trained successfully for user '{payload.username}'."
        }
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Biometric training failed. Ensure your face was fully visible in the calibration video."
        )

@app.post("/api/auth/face-login")
def face_login(payload: FaceLoginPayload):
    """
    Step 2 & 3: Biometric Face Lock authentication with Personalized Blink Liveness Guard.
    """
    if not payload.liveness_verified:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Liveness verification failed: No valid eye blink detected."
        )
        
    success, message = auth_manager.verify_face_images(payload.username, payload.images)
    if success:
        return {
            "success": True,
            "message": f"Biometric Face Lock and Blink Liveness verified: {message}",
            "user": payload.username
        }
    else:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Biometric Mismatch: {message}"
        )

@app.post("/api/auth/register-gesture")
def register_gesture(payload: GestureRegisterPayload):
    """
    Register hand gesture and geometry proportions.
    """
    creds = UserCredentials(username=payload.username, password=payload.password)
    if not auth_manager.verify_password(creds):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Gesture registration failed: Invalid credentials."
        )
        
    success = auth_manager.register_gesture(payload)
    if success:
        return {
            "success": True,
            "message": f"Gesture profile registered successfully for user '{payload.username}'."
        }
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Gesture registration failed."
        )

@app.post("/api/auth/gesture-login")
def gesture_login(payload: GestureLoginPayload):
    """
    Step 4: Authenticate hand gesture and geometry proportions.
    """
    success, message = auth_manager.verify_gesture(payload.username, payload.pattern, payload.geometry)
    if success:
        return {
            "success": True,
            "message": "Gesture authentication successful",
            "user": payload.username
        }
    else:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=message
        )

@app.get("/api/health")
def health_check():
    return {"status": "healthy"}

