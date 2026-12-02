from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from slowapi import Limiter
from slowapi.util import get_remote_address
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db import get_db
from app.deps import get_current_user
from app.models.user import User
from app.schemas.auth import LoginRequest, RegisterRequest, UserResponse
from app.services.auth_service import (
    AuthError,
    authenticate_user,
    create_session,
    delete_account,
    logout_session,
    register_user,
)

limiter = Limiter(key_func=get_remote_address)

router = APIRouter(prefix="/api/auth", tags=["auth"])


@router.post("/register", response_model=UserResponse)
@limiter.limit("5/minute")
def register(
    request: Request, data: RegisterRequest, response: Response, db: Session = Depends(get_db)
):
    expected = get_settings().invite_code
    if expected and (data.invite_code or "").strip() != expected:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={"code": "invite_required", "message": "A valid invite code is required to sign up."},
        )
    try:
        user = register_user(db, data.email, data.password, data.display_name)
        token = create_session(db, user)
        response.set_cookie(
            "session_token", token, httponly=True, samesite="lax", secure=get_settings().cookie_secure,
            max_age=14 * 24 * 60 * 60
        )
        return user
    except AuthError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e


@router.post("/login", response_model=UserResponse)
@limiter.limit("5/minute")
def login(request: Request, data: LoginRequest, response: Response, db: Session = Depends(get_db)):
    try:
        user = authenticate_user(db, data.email, data.password)
        token = create_session(db, user)
        response.set_cookie(
            "session_token", token, httponly=True, samesite="lax", secure=get_settings().cookie_secure,
            max_age=14 * 24 * 60 * 60
        )
        return user
    except AuthError as e:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(e)) from e


@router.post("/logout")
@limiter.limit("5/minute")
def logout(request: Request, response: Response, db: Session = Depends(get_db)):
    token = request.cookies.get("session_token")
    if token:
        logout_session(db, token)
    response.delete_cookie("session_token")
    return {"ok": True}


@router.delete("/account")
@limiter.limit("5/minute")
def delete_user_account(
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    delete_account(db, current_user.id)
    response.delete_cookie("session_token")
    return {"ok": True}
