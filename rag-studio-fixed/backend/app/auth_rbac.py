"""
9. AUTH & RBAC (hardened).

Changes vs the original:
  * Token secret: required when APP_ENV=prod; in dev a random per-process secret is used (no guessable default).
  * Header auth (X-User) is OFF unless ALLOW_HEADER_AUTH=1 (tests / local dev only).
  * Passwords: random per-user salt, 200k PBKDF2 iterations, constant-time compare, no user-enumeration timing gap.
  * Demo accounts only when SEED_DEMO_ACCOUNTS=1 (default on in dev, off in prod). In prod, bootstrap one admin
    from ADMIN_USERNAME / ADMIN_PASSWORD / ADMIN_COMPANY.
  * Signed, expiring asset URLs so figures from restricted PDFs are no longer public.
  * Upload permission check (UPLOAD_ROLES).
"""
import base64
import hashlib
import hmac
import json
import logging
import os
import secrets
import time

from .models import User

log = logging.getLogger("rag.auth")

APP_ENV = os.getenv("APP_ENV", "dev").lower()
PBKDF2_ITERS = 200_000
TOKEN_TTL = int(os.getenv("AUTH_TOKEN_TTL", "28800"))  # 8 hours

ROLE_INHERITANCE: dict[str, set[str]] = {
    "employee": {"employee"},
    "hr": {"hr", "employee"},
    "finance": {"finance", "employee"},
    "engineering": {"engineering", "employee"},
    "it": {"it", "employee"},
    "legal": {"legal", "employee"},
    "manager": {"manager", "hr", "finance", "engineering", "it", "legal", "employee"},
    "admin": {"admin", "manager", "hr", "finance", "engineering", "it", "legal", "employee"},
}


def _load_secret() -> bytes:
    raw = os.getenv("AUTH_TOKEN_SECRET", "").strip()
    if raw:
        if len(raw) < 16:
            raise RuntimeError("AUTH_TOKEN_SECRET must be at least 16 characters")
        return raw.encode()
    if APP_ENV == "prod":
        raise RuntimeError("AUTH_TOKEN_SECRET must be set when APP_ENV=prod")
    log.warning("AUTH_TOKEN_SECRET not set: using a random per-process secret (tokens reset on restart).")
    return secrets.token_bytes(32)


TOKEN_SECRET = _load_secret()


def header_auth_enabled() -> bool:
    return os.getenv("ALLOW_HEADER_AUTH", "0") == "1"


def demo_accounts_enabled() -> bool:
    return os.getenv("SEED_DEMO_ACCOUNTS", "0" if APP_ENV == "prod" else "1") == "1"


def upload_roles() -> set[str]:
    raw = os.getenv("UPLOAD_ROLES", "hr,finance,engineering,it,legal,manager,admin")
    return {r.strip().lower() for r in raw.split(",") if r.strip()}


def can_upload(user: User) -> bool:
    return bool(user.roles & upload_roles())


def expand_roles(roles: set[str]) -> set[str]:
    out: set[str] = set()
    for r in roles:
        key = r.strip().lower()
        out |= ROLE_INHERITANCE.get(key, {key})
    return out


def _hash_pw(pw: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", pw.encode(), salt.encode(), PBKDF2_ITERS).hex()


_DUMMY_SALT = secrets.token_hex(16)
_DUMMY_HASH = _hash_pw("dummy-password", _DUMMY_SALT)


class UserDirectory:
    def __init__(self):
        self.accounts: dict[str, dict] = {}
        if demo_accounts_enabled():
            seeds = [
                ("alice", "alice@acme.com", "Alice Chen", "acme", "employee", "acme123"),
                ("bob_hr", "bob@acme.com", "Bob Patel", "acme", "hr", "acme123"),
                ("maya_mgr", "maya@acme.com", "Maya Lin", "acme", "manager", "acme123"),
                ("carol_fin", "carol@acme.com", "Carol Diaz", "acme", "finance", "acme123"),
                ("dave_admin", "dave@acme.com", "Dave Miller", "acme", "admin", "acme123"),
                ("eva_emp", "eva@globex.com", "Eva Kim", "globex", "employee", "globex123"),
                ("grace_mgr", "grace@globex.com", "Grace Park", "globex", "manager", "globex123"),
                ("henry_admin", "henry@globex.com", "Henry Cole", "globex", "admin", "globex123"),
            ]
            for uid, email, name, co, role, pw in seeds:
                self.register(uid, email, name, co, role, pw, allow_overwrite=True)
        admin_user, admin_pw = os.getenv("ADMIN_USERNAME", ""), os.getenv("ADMIN_PASSWORD", "")
        if admin_user and admin_pw:
            co = os.getenv("ADMIN_COMPANY", "acme")
            self.register(admin_user, os.getenv("ADMIN_EMAIL", ""), admin_user, co, "admin", admin_pw, allow_overwrite=True)

    def register(self, username: str, email: str, display_name: str, company: str, primary_role: str, password: str, allow_overwrite: bool = False) -> User:
        uid = username.strip().lower()
        co = company.strip().lower() or "acme"
        role = primary_role.strip().lower() or "employee"
        if not allow_overwrite and uid in self.accounts:
            raise ValueError("Username already exists")
        salt = secrets.token_hex(16)
        self.accounts[uid] = {
            "id": uid,
            "email": email.strip().lower() or f"{uid}@{co}.com",
            "display_name": display_name.strip() or uid,
            "company": co,
            "primary_role": role,
            "salt": salt,
            "pw_hash": _hash_pw(password, salt),
        }
        return self.to_user(self.accounts[uid])

    def authenticate(self, username_or_email: str, password: str) -> User | None:
        key = username_or_email.strip().lower()
        rec = self.accounts.get(key) or next((a for a in self.accounts.values() if a["email"] == key), None)
        if rec is None:
            hmac.compare_digest(_DUMMY_HASH, _hash_pw(password, _DUMMY_SALT))  # same work, no timing leak
            return None
        if not hmac.compare_digest(rec["pw_hash"], _hash_pw(password, rec["salt"])):
            return None
        return self.to_user(rec)

    def get(self, user_id: str) -> User | None:
        rec = self.accounts.get(user_id.strip().lower())
        return self.to_user(rec) if rec else None

    def company_exists(self, company: str) -> bool:
        return any(a["company"] == company.strip().lower() for a in self.accounts.values())

    def to_user(self, rec: dict) -> User:
        return User(
            id=rec["id"],
            roles=expand_roles({rec["primary_role"]}),
            company=rec["company"],
            email=rec["email"],
            display_name=rec["display_name"],
            primary_role=rec["primary_role"],
        )

    def demo_accounts(self) -> list[dict]:
        if not demo_accounts_enabled():
            return []
        return [
            {
                "username": a["id"],
                "email": a["email"],
                "display_name": a["display_name"],
                "company": a["company"],
                "primary_role": a["primary_role"],
                "effective_roles": sorted(expand_roles({a["primary_role"]})),
            }
            for a in self.accounts.values()
        ]


directory = UserDirectory()


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode().rstrip("=")


def _sign(message: str) -> str:
    return _b64(hmac.new(TOKEN_SECRET, message.encode(), hashlib.sha256).digest())


def issue_token(user: User, ttl: int | None = None) -> str:
    payload = {
        "sub": user.id, "company": user.company, "primary_role": user.primary_role,
        "roles": sorted(user.roles), "display_name": user.display_name,
        "exp": int(time.time()) + (ttl if ttl is not None else TOKEN_TTL),
    }
    body = _b64(json.dumps(payload, separators=(",", ":")).encode())
    return f"{body}.{_sign(body)}"


def verify_token(token: str) -> User | None:
    try:
        body, sig = token.split(".", 1)
        if not hmac.compare_digest(sig, _sign(body)):
            return None
        claims = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
        if claims.get("exp", 0) < time.time():
            return None
        return User(
            id=claims["sub"],
            roles=expand_roles(set(claims.get("roles") or [claims.get("primary_role", "employee")])),
            company=claims.get("company", "acme"),
            display_name=claims.get("display_name", claims["sub"]),
            primary_role=claims.get("primary_role", "employee"),
        )
    except Exception:
        return None


def resolve_user(authorization: str | None, x_user: str | None) -> User | None:
    if authorization and authorization.lower().startswith("bearer "):
        return verify_token(authorization.split(" ", 1)[1].strip())
    if x_user and header_auth_enabled():       # dev/test only; never enable in production
        return directory.get(x_user)
    return None


# ---- signed, expiring links for extracted figures (img tags cannot send an Authorization header) ----
def sign_asset(filename: str, ttl: int = 900) -> str:
    exp = int(time.time()) + ttl
    return f"/assets/{filename}?exp={exp}&sig={_sign(f'asset|{filename}|{exp}')}"


def verify_asset_sig(filename: str, exp: int, sig: str) -> bool:
    if not sig or exp < time.time():
        return False
    return hmac.compare_digest(sig, _sign(f"asset|{filename}|{exp}"))
