from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="Modular Auth Backend", version="1.0.0")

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

class AuthManager:
    """
    Manages user authentication.
    Designed to easily support modular expansion for biometric methods (e.g., face, gestures) in future steps.
    """
    def __init__(self):
        # Hardcoded credentials for Step 1
        self._hardcoded_username = "admin"
        self._hardcoded_password = "password123"

    def verify_password(self, credentials: UserCredentials) -> bool:
        """
        Verify password credentials against the stored values.
        """
        return (
            credentials.username == self._hardcoded_username and
            credentials.password == self._hardcoded_password
        )

    # Future hooks can be added below for modularity:
    # def verify_face(self, face_image_base64: str) -> bool:
    #     ...
    #
    # def verify_gesture(self, gesture_sequence: list) -> bool:
    #     ...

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

@app.get("/api/health")
def health_check():
    return {"status": "healthy"}
