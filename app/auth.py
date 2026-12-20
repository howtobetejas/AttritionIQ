"""Organization authentication using stdlib PBKDF2 and signed bearer tokens."""
import base64, hashlib, hmac, json, os, secrets, time, re
from fastapi import Depends, Header, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session
from app.db import get_db
from app.models import Organization, User

SECRET = os.getenv("JWT_SECRET", "")
if len(SECRET) < 32:
    # Production must provide a stable secret; this fallback is only for local development.
    SECRET = SECRET or secrets.token_urlsafe(48)

def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 310000)
    return "pbkdf2_sha256$310000$%s$%s" % (base64.urlsafe_b64encode(salt).decode(), base64.urlsafe_b64encode(dk).decode())

def verify_password(password: str, encoded: str) -> bool:
    try:
        _, rounds, salt, expected = encoded.split("$")
        actual = hashlib.pbkdf2_hmac("sha256", password.encode(), base64.urlsafe_b64decode(salt), int(rounds))
        return hmac.compare_digest(base64.urlsafe_b64encode(actual).decode(), expected)
    except Exception:
        return False

def _b64(data: bytes) -> str: return base64.urlsafe_b64encode(data).decode().rstrip("=")
def issue_token(user: User) -> str:
    payload = _b64(json.dumps({"sub": user.id, "org": user.organization_id, "exp": int(time.time()) + 60*60*12}).encode())
    sig = _b64(hmac.new(SECRET.encode(), payload.encode(), hashlib.sha256).digest())
    return payload + "." + sig

def decode_token(token: str):
    try:
        payload, sig = token.split(".", 1)
        expected = _b64(hmac.new(SECRET.encode(), payload.encode(), hashlib.sha256).digest())
        if not hmac.compare_digest(sig, expected): raise ValueError()
        data = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
        if int(data["exp"]) < int(time.time()): raise ValueError()
        return data
    except Exception:
        raise HTTPException(401, "Session expired or invalid. Please sign in again.")

def current_user(authorization: str | None = Header(default=None), db: Session = Depends(get_db)):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, "Please sign in to continue.")
    claims = decode_token(authorization[7:])
    user = db.get(User, int(claims["sub"]))
    if not user or user.organization_id != int(claims["org"]): raise HTTPException(401, "Invalid account session.")
    return user

def org_id(user: User = Depends(current_user)) -> int: return user.organization_id
