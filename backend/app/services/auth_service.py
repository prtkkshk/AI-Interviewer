"""Auth service — password hashing and server-side session management.

Business rules:
- argon2id via passlib.  Never bcrypt, never home-rolled.
- Sessions are server-side rows in ``user_sessions``.
  Logout deletes the row; the cookie alone is not enough.
- Account deletion hard-deletes all user-owned rows in one transaction.

This module has **no FastAPI imports** — services are framework-free.
"""

from __future__ import annotations

import logging
import re
from datetime import UTC, datetime

from passlib.context import CryptContext
from sqlalchemy.orm import Session

from app.models.auth import UserSession
from app.models.evaluation import CompetencySnapshot, EvaluationJob, EvaluationResult, GuardrailFlag
from app.models.feedback import FeedbackSubmission
from app.models.profile import CandidateProfile
from app.models.session import InterviewSession
from app.models.user import User

logger = logging.getLogger("aic.auth")

_pwd_ctx = CryptContext(schemes=["argon2"], deprecated="auto")

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


# ---------------------------------------------------------------------------
# Password helpers
# ---------------------------------------------------------------------------


def hash_password(plain: str) -> str:
    return _pwd_ctx.hash(plain)


def verify_password(plain: str, hashed: str) -> bool:
    return _pwd_ctx.verify(plain, hashed)


# ---------------------------------------------------------------------------
# User CRUD
# ---------------------------------------------------------------------------


class AuthError(Exception):
    """Raised for auth-domain errors (wrong password, duplicate email, …)."""

    def __init__(self, message: str, code: str = "auth_error") -> None:
        super().__init__(message)
        self.code = code


def register_user(db: Session, email: str, password: str, display_name: str = "") -> User:
    """Create a new local account.  Raises AuthError on duplicate email."""
    if not _EMAIL_RE.match(email):
        raise AuthError("Invalid email address.", code="invalid_email")
    if len(password) < 8:
        raise AuthError("Password must be at least 8 characters.", code="password_too_short")
    email = email.lower().strip()
    existing = db.query(User).filter(User.email == email).first()
    if existing is not None:
        raise AuthError("An account with that email already exists.", code="email_taken")
    user = User(email=email, display_name=display_name, password_hash=hash_password(password))
    db.add(user)
    db.commit()
    db.refresh(user)
    logger.info("register user_id=%s", user.id)
    return user


def authenticate_user(db: Session, email: str, password: str) -> User:
    """Return the user if credentials are correct.  Raises AuthError otherwise."""
    email = email.lower().strip()
    user = db.query(User).filter(User.email == email).first()
    if user is None or user.password_hash is None:
        raise AuthError("Invalid email or password.", code="invalid_credentials")
    if not verify_password(password, user.password_hash):
        raise AuthError("Invalid email or password.", code="invalid_credentials")
    return user


# ---------------------------------------------------------------------------
# Session (token) management
# ---------------------------------------------------------------------------


def create_session(db: Session, user: User) -> str:
    """Create a server-side session row; return the opaque token."""
    session = UserSession(user_id=user.id)
    db.add(session)
    db.commit()
    return session.token


def get_user_from_token(db: Session, token: str) -> User | None:
    """Return the user for a valid, non-expired session token, or None."""
    row = db.query(UserSession).filter(UserSession.token == token).first()
    if row is None:
        return None
    now = datetime.now(UTC)
    # Normalise for SQLite (naive) vs Postgres (aware)
    expires = row.expires_at
    if expires.tzinfo is None:
        expires = expires.replace(tzinfo=UTC)
    if now > expires:
        db.delete(row)
        db.commit()
        return None
    return db.get(User, row.user_id)


def logout_session(db: Session, token: str) -> None:
    """Hard-delete the session row so the token is immediately invalid."""
    row = db.query(UserSession).filter(UserSession.token == token).first()
    if row is not None:
        db.delete(row)
        db.commit()


# ---------------------------------------------------------------------------
# Account deletion
# ---------------------------------------------------------------------------

_USER_SCOPED_TABLES_ORDER = [
    # Children first (FK dependencies), parent last.
    FeedbackSubmission,
    GuardrailFlag,
    EvaluationResult,
    EvaluationJob,
    # CompetencySnapshot.session_id cascades via InterviewSession's FK, but
    # session_id is nullable and the row also carries its own user_id — delete
    # it explicitly like every other user-scoped table rather than relying on
    # an FK cascade that only fires when a session happens to be attached.
    CompetencySnapshot,
    # session_turns and session_state are cascade-deleted via InterviewSession
    InterviewSession,
    CandidateProfile,
    UserSession,
    User,
]


def delete_account(db: Session, user_id: str) -> None:
    """Hard-delete all rows owned by *user_id* in a single transaction.

    Order matters: rows with FK dependencies on other user-owned rows must be
    deleted before their parents.  SQLAlchemy's cascade handles session_turns
    and session_state via the InterviewSession relationship.
    """
    for model in _USER_SCOPED_TABLES_ORDER:
        if model is User:
            user = db.get(User, user_id)
            if user:
                db.delete(user)
        else:
            db.query(model).filter(model.user_id == user_id).delete(  # type: ignore[attr-defined]
                synchronize_session="fetch"
            )
    db.commit()
    logger.info("account_deleted user_id=%s", user_id)
