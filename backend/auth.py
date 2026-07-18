"""
SalesGenieAI - Authentication Module
Handles JWT creation/validation and Firebase Auth integration.
Roles: admin | sales_manager | sales_employee | marketing_team
"""

import logging
from datetime import datetime, timedelta, timezone
from typing import Optional, Dict, Any

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from jose import JWTError, jwt
from pydantic import BaseModel, EmailStr

from backend.config import settings
from backend.firebase_config import get_auth, get_collection, Collections

logger = logging.getLogger(__name__)

# ── Password hashing ──────────────────────────────────────────────────────────
security = HTTPBearer()

ROLES = ["admin", "sales_manager", "sales_employee", "marketing_team"]


# ── Pydantic models ───────────────────────────────────────────────────────────

class UserCreate(BaseModel):
    email: EmailStr
    password: str
    full_name: str
    role: str = "sales_employee"
    company: Optional[str] = None


class UserLogin(BaseModel):
    email: EmailStr
    password: str


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: Dict[str, Any]


class TokenData(BaseModel):
    uid: Optional[str] = None
    email: Optional[str] = None
    role: Optional[str] = None


# ── Helpers ───────────────────────────────────────────────────────────────────

import hashlib

def hash_password(password: str) -> str:
    """Hash password using SHA-256."""
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def verify_password(plain: str, hashed: str) -> bool:
    """Verify password against SHA-256 hash."""
    try:
        return hashlib.sha256(plain.encode("utf-8")).hexdigest() == hashed
    except Exception:
        return False


def create_access_token(data: Dict[str, Any], expires_delta: Optional[timedelta] = None) -> str:
    """Create a signed JWT token."""
    to_encode = data.copy()
    expire = datetime.now(timezone.utc) + (
        expires_delta or timedelta(minutes=settings.access_token_expire_minutes)
    )
    to_encode["exp"] = expire
    return jwt.encode(to_encode, settings.secret_key, algorithm=settings.algorithm)


def decode_token(token: str) -> TokenData:
    """Decode and validate a JWT token."""
    try:
        payload = jwt.decode(token, settings.secret_key, algorithms=[settings.algorithm])
        return TokenData(
            uid=payload.get("uid"),
            email=payload.get("email"),
            role=payload.get("role"),
        )
    except JWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


# ── FastAPI dependency ─────────────────────────────────────────────────────────

async def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security),
) -> Dict[str, Any]:
    """Dependency: extract and validate current user from Bearer token."""
    token_data = decode_token(credentials.credentials)
    if not token_data.uid:
        raise HTTPException(status_code=401, detail="Could not validate credentials")

    # Fetch user from Firestore for latest role/profile
    doc = get_collection(Collections.USERS).document(token_data.uid).get()
    if not doc.exists:
        raise HTTPException(status_code=404, detail="User not found")

    user = doc.to_dict()
    user["uid"] = token_data.uid
    return user


def require_role(*allowed_roles: str):
    """Dependency factory: restrict endpoint to specific roles."""
    async def checker(current_user: Dict = Depends(get_current_user)):
        if current_user.get("role") not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Access denied. Required roles: {allowed_roles}",
            )
        return current_user
    return checker


# ── Registration & Login ──────────────────────────────────────────────────────

async def register_user(user_data: UserCreate) -> Dict[str, Any]:
    """Register a new user in Firebase Auth + Firestore."""
    if user_data.role not in ROLES:
        raise HTTPException(status_code=400, detail=f"Invalid role. Choose from: {ROLES}")

    firebase_auth = get_auth()

    # Try Firebase Authentication first, fall back to Firestore-only if not configured
    try:
        fb_user = firebase_auth.create_user(
            email=user_data.email,
            password=user_data.password,
            display_name=user_data.full_name,
        )
        uid = fb_user.uid
    except Exception as exc:
        # Firebase Auth not configured - use email as UID and store in Firestore only
        logger.warning("Firebase Auth not available: %s. Using Firestore-only auth.", exc)
        uid = user_data.email.replace("@", "_at_").replace(".", "_")
        
        # Check if user already exists
        existing = get_collection(Collections.USERS).document(uid).get()
        if existing.exists:
            raise HTTPException(status_code=400, detail="User already exists")

    # Store profile in Firestore
    profile = {
        "uid": uid,
        "email": user_data.email,
        "full_name": user_data.full_name,
        "role": user_data.role,
        "company": user_data.company,
        "hashed_password": hash_password(user_data.password),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "is_active": True,
    }
    get_collection(Collections.USERS).document(uid).set(profile)
    logger.info("New user registered: %s (%s)", user_data.email, user_data.role)

    token = create_access_token({"uid": uid, "email": user_data.email, "role": user_data.role})
    return {"access_token": token, "token_type": "bearer", "user": profile}


async def login_user(login_data: UserLogin) -> Token:
    """Authenticate user via Firestore lookup + password verify."""
    # Find user by email
    docs = get_collection(Collections.USERS).where("email", "==", login_data.email).limit(1).stream()
    user_doc = next((d.to_dict() | {"uid": d.id} for d in docs), None)

    if not user_doc or not verify_password(login_data.password, user_doc.get("hashed_password", "")):
        raise HTTPException(status_code=401, detail="Invalid email or password")

    if not user_doc.get("is_active", True):
        raise HTTPException(status_code=403, detail="Account is deactivated")

    token = create_access_token({
        "uid": user_doc["uid"],
        "email": user_doc["email"],
        "role": user_doc.get("role", "sales_employee"),
    })
    return Token(access_token=token, token_type="bearer", user=user_doc)
