"""
ADAPTIVE Portal V3 — Backend
FastAPI + SQLAlchemy + SQLite

Run locally:
    pip install -r requirements.txt
    uvicorn main:app --reload --port 8000
"""

import os
import re
import io
import json
import math
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, Depends, HTTPException, UploadFile, File, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from sqlalchemy import create_engine, Column, Integer, String, Float, Boolean, DateTime, ForeignKey, JSON
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session, relationship
from passlib.context import CryptContext
from jose import JWTError, jwt
from pydantic import BaseModel

# ============================================================
#  CONFIG
# ============================================================
DATABASE_URL = "sqlite:///./adaptive.db"
SECRET_KEY = "adaptive-secret-key-change-in-production"
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 480

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

# ============================================================
#  MODELS
# ============================================================

class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    email = Column(String, unique=True, index=True, nullable=False)
    password_hash = Column(String, nullable=False)
    role = Column(String, default="client")
    display_name = Column(String, default="")
    created_at = Column(DateTime, default=datetime.utcnow)


class Client(Base):
    __tablename__ = "clients"
    id = Column(Integer, primary_key=True, index=True)
    client_name = Column(String, nullable=False)
    project_code = Column(String, default="")
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    # Client-editable contact + notification preferences
    contact_name = Column(String, default="")
    contact_email = Column(String, default="")
    contact_phone = Column(String, default="")
    notification_channel = Column(String, default="email")   # email | sms | both | none
    notifications_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    user = relationship("User")
    sites = relationship("Site", back_populates="client", cascade="all, delete-orphan")


class Site(Base):
    __tablename__ = "sites"
    id = Column(Integer, primary_key=True, index=True)
    site_name = Column(String, nullable=False)
    video_url = Column(String, default="")
    alert_email = Column(String, default="")
    alert_phone = Column(String, default="")
    client_id = Column(Integer, ForeignKey("clients.id"), nullable=False)
    # Geographic coordinates for the map view
    latitude = Column(Float, nullable=True)
    longitude = Column(Float, nullable=True)
    # Demo streaming. Two-phase mode:
    #   demo_started_at         → leftmost point on the chart
    #   demo_history_end_at     → boundary between "pre-history" and "live"
    #                             (null = single-phase mode, falls back to demo_interval_seconds)
    #   demo_history_interval_s → spacing between points BEFORE demo_history_end_at
    #   demo_interval_seconds   → spacing between points AFTER demo_history_end_at (the "live" rate)
    demo_started_at = Column(DateTime, nullable=True)
    demo_history_end_at = Column(DateTime, nullable=True)
    demo_history_interval_seconds = Column(Integer, default=30)
    demo_interval_seconds = Column(Integer, default=5)
    created_at = Column(DateTime, default=datetime.utcnow)
    client = relationship("Client", back_populates="sites")
    sensors = relationship("Sensor", back_populates="site", cascade="all, delete-orphan")
    dashboard_views = relationship("DashboardView", back_populates="site", cascade="all, delete-orphan")
    thresholds = relationship("Threshold", back_populates="site", cascade="all, delete-orphan")


class Sensor(Base):
    __tablename__ = "sensors"
    id = Column(Integer, primary_key=True, index=True)
    sensor_name = Column(String, nullable=False)
    unit = Column(String, default="")
    site_id = Column(Integer, ForeignKey("sites.id"), nullable=False)
    site = relationship("Site", back_populates="sensors")
    data_points = relationship("SensorData", back_populates="sensor", cascade="all, delete-orphan")


class SensorData(Base):
    __tablename__ = "sensor_data"
    id = Column(Integer, primary_key=True, index=True)
    sensor_id = Column(Integer, ForeignKey("sensors.id"), nullable=False)
    timestamp = Column(DateTime, nullable=False)
    value = Column(Float, nullable=True)
    is_outlier = Column(Boolean, default=False)
    sensor = relationship("Sensor", back_populates="data_points")


class DashboardView(Base):
    __tablename__ = "dashboard_views"
    id = Column(Integer, primary_key=True, index=True)
    site_id = Column(Integer, ForeignKey("sites.id"), nullable=False)
    view_title = Column(String, default="")
    left_axis_sensors = Column(JSON, default=[])
    right_axis_sensors = Column(JSON, default=[])
    left_min = Column(Float, nullable=True)
    left_max = Column(Float, nullable=True)
    right_min = Column(Float, nullable=True)
    right_max = Column(Float, nullable=True)
    auto_scale = Column(Boolean, default=True)
    exclude_outliers = Column(Boolean, default=False)
    view_order = Column(Integer, default=0)
    site = relationship("Site", back_populates="dashboard_views")


class Threshold(Base):
    __tablename__ = "thresholds"
    id = Column(Integer, primary_key=True, index=True)
    site_id = Column(Integer, ForeignKey("sites.id"), nullable=False)
    sensor_name = Column(String, nullable=False)
    sensor_unit = Column(String, default="")
    condition = Column(String, default=">")
    threshold_value = Column(Float, nullable=True)
    threshold_max = Column(Float, nullable=True)
    alert_message = Column(String, default="")
    created_at = Column(DateTime, default=datetime.utcnow)
    site = relationship("Site", back_populates="thresholds")


Base.metadata.create_all(bind=engine)

# ============================================================
#  APP INIT
# ============================================================

app = FastAPI(title="ADAPTIVE Portal API", version="3.1")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================
#  DEPENDENCIES & HELPERS
# ============================================================

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def create_access_token(data: dict):
    to_encode = data.copy()
    expire = datetime.utcnow() + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)


def get_current_user(token: str = Query(None, alias="token"), db: Session = Depends(get_db)):
    if not token:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        email = payload.get("sub")
        if email is None:
            raise HTTPException(status_code=401, detail="Invalid token")
    except JWTError:
        raise HTTPException(status_code=401, detail="Invalid token")
    user = db.query(User).filter(User.email == email).first()
    if not user:
        raise HTTPException(status_code=401, detail="User not found")
    return user


def get_client_for_user(user: User, db: Session):
    if user.role == "admin":
        return None
    return db.query(Client).filter(Client.user_id == user.id).first()


def user_can_access_site(user: User, site, db: Session) -> bool:
    if user.role == "admin":
        return True
    client = get_client_for_user(user, db)
    return client is not None and site.client_id == client.id


def user_can_access_threshold(user: User, threshold, db: Session) -> bool:
    if user.role == "admin":
        return True
    client = get_client_for_user(user, db)
    if not client:
        return False
    return threshold.site.client_id == client.id


def extract_unit(sensor_name: str) -> str:
    m = re.search(r'\(([^)]+)\)', sensor_name)
    return m.group(1) if m else ""


def detect_outliers_iqr(values: list, multiplier: float = 3.0):
    clean = [(i, v) for i, v in enumerate(values) if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if len(clean) < 4:
        return set()
    vals = np.array([v for _, v in clean])
    q1 = np.percentile(vals, 25)
    q3 = np.percentile(vals, 75)
    iqr = q3 - q1
    lower = q1 - multiplier * iqr
    upper = q3 + multiplier * iqr
    outliers = set()
    for idx, val in clean:
        if val < lower or val > upper:
            outliers.add(idx)
    return outliers

# ============================================================
#  SCHEMAS
# ============================================================

class LoginRequest(BaseModel):
    email: str
    password: str

class ClientCreate(BaseModel):
    client_name: str
    project_code: str = ""
    email: str
    password: str

class ClientUpdate(BaseModel):
    client_name: Optional[str] = None
    project_code: Optional[str] = None
    email: Optional[str] = None

class PasswordReset(BaseModel):
    new_password: str

class SiteCreate(BaseModel):
    site_name: str
    video_url: str = ""
    alert_email: str = ""
    alert_phone: str = ""
    latitude: Optional[float] = None
    longitude: Optional[float] = None

class SiteUpdate(BaseModel):
    site_name: Optional[str] = None
    video_url: Optional[str] = None
    alert_email: Optional[str] = None
    alert_phone: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None

class DemoControl(BaseModel):
    demo_started_at: Optional[str] = None
    demo_interval_seconds: Optional[int] = None
    demo_history_end_at: Optional[str] = None
    demo_history_interval_seconds: Optional[int] = None

class ViewCreate(BaseModel):
    view_title: str = ""
    left_axis_sensors: list = []
    right_axis_sensors: list = []
    left_min: Optional[float] = None
    left_max: Optional[float] = None
    right_min: Optional[float] = None
    right_max: Optional[float] = None
    auto_scale: bool = True
    exclude_outliers: bool = False

class ViewUpdate(BaseModel):
    view_title: Optional[str] = None
    left_axis_sensors: Optional[list] = None
    right_axis_sensors: Optional[list] = None
    left_min: Optional[float] = None
    left_max: Optional[float] = None
    right_min: Optional[float] = None
    right_max: Optional[float] = None
    auto_scale: Optional[bool] = None
    exclude_outliers: Optional[bool] = None

class ThresholdCreate(BaseModel):
    sensor_name: str
    sensor_unit: str = ""
    condition: str = ">"
    threshold_value: Optional[float] = None
    threshold_max: Optional[float] = None
    alert_message: str = ""

class ThresholdUpdate(BaseModel):
    sensor_name: Optional[str] = None
    sensor_unit: Optional[str] = None
    condition: Optional[str] = None
    threshold_value: Optional[float] = None
    threshold_max: Optional[float] = None
    alert_message: Optional[str] = None

class ContactUpdate(BaseModel):
    contact_name: Optional[str] = None
    contact_email: Optional[str] = None
    contact_phone: Optional[str] = None

class NotificationUpdate(BaseModel):
    notification_channel: Optional[str] = None
    notifications_active: Optional[bool] = None

# ============================================================
#  AUTH
# ============================================================

@app.post("/auth/login")
def login(req: LoginRequest, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == req.email).first()
    if not user or not pwd_context.verify(req.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    token = create_access_token({"sub": user.email, "role": user.role, "user_id": user.id})
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {"id": user.id, "email": user.email, "role": user.role, "display_name": user.display_name},
    }

@app.get("/auth/me")
def get_me(user: User = Depends(get_current_user)):
    return {"id": user.id, "email": user.email, "role": user.role, "display_name": user.display_name}

# ============================================================
#  CLIENTS (admin)
# ============================================================

@app.get("/clients")
def list_clients(search: str = "", page: int = 1, per_page: int = 10,
                 user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if user.role != "admin":
        raise HTTPException(status_code=403, detail="Admin only")
    q = db.query(Client)
    if search:
        q = q.filter((Client.client_name.ilike(f"%{search}%")) | (Client.project_code.ilike(f"%{search}%")))
    total = q.count()
    clients = q.order_by(Client.created_at.desc()).offset((page - 1) * per_page).limit(per_page).all()
    return {
        "clients": [{
            "id": c.id, "client_name": c.client_name, "project_code": c.project_code,
            "email": c.user.email if c.user else "",
            "created_at": c.created_at.isoformat() if c.created_at else "",
            "site_count": len(c.sites),
        } for c in clients],
        "total": total, "page": page, "per_page": per_page,
    }

@app.post("/clients")
def create_client(req: ClientCreate, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if user.role != "admin":
        raise HTTPException(status_code=403, detail="Admin only")
    if db.query(User).filter(User.email == req.email).first():
        raise HTTPException(status_code=400, detail="Email already exists")
    client_user = User(email=req.email, password_hash=pwd_context.hash(req.password),
                       role="client", display_name=req.client_name)
    db.add(client_user); db.flush()
    client = Client(client_name=req.client_name, project_code=req.project_code, user_id=client_user.id)
    db.add(client); db.commit(); db.refresh(client)
    return {"id": client.id, "client_name": client.client_name, "message": "Client created"}

@app.put("/clients/{client_id}")
def update_client(client_id: int, req: ClientUpdate, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if user.role != "admin":
        raise HTTPException(status_code=403, detail="Admin only")
    client = db.query(Client).filter(Client.id == client_id).first()
    if not client:
        raise HTTPException(status_code=404, detail="Client not found")
    if req.client_name is not None:
        client.client_name = req.client_name
        client.user.display_name = req.client_name
    if req.project_code is not None: client.project_code = req.project_code
    if req.email is not None:
        if db.query(User).filter(User.email == req.email, User.id != client.user_id).first():
            raise HTTPException(status_code=400, detail="Email already in use")
        client.user.email = req.email
    db.commit()
    return {"message": "Client updated"}

@app.delete("/clients/{client_id}")
def delete_client(client_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if user.role != "admin":
        raise HTTPException(status_code=403, detail="Admin only")
    client = db.query(Client).filter(Client.id == client_id).first()
    if not client:
        raise HTTPException(status_code=404, detail="Client not found")
    u = client.user
    db.delete(client)
    if u: db.delete(u)
    db.commit()
    return {"message": "Client deleted"}

@app.post("/clients/{client_id}/reset-password")
def reset_client_password(client_id: int, req: PasswordReset, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if user.role != "admin":
        raise HTTPException(status_code=403, detail="Admin only")
    client = db.query(Client).filter(Client.id == client_id).first()
    if not client:
        raise HTTPException(status_code=404, detail="Client not found")
    client.user.password_hash = pwd_context.hash(req.new_password)
    db.commit()
    return {"message": "Password reset"}

@app.get("/clients/{client_id}")
def get_client(client_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    client = db.query(Client).filter(Client.id == client_id).first()
    if not client:
        raise HTTPException(status_code=404, detail="Client not found")
    return {
        "id": client.id, "client_name": client.client_name, "project_code": client.project_code,
        "email": client.user.email if client.user else "",
        "site_count": len(client.sites),
    }

# Client view
@app.get("/my-client")
def get_my_client(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    client = db.query(Client).filter(Client.user_id == user.id).first()
    if not client:
        raise HTTPException(status_code=404, detail="No client record found")
    return {
        "id": client.id, "client_name": client.client_name, "project_code": client.project_code,
        "contact_name": client.contact_name or "",
        "contact_email": client.contact_email or "",
        "contact_phone": client.contact_phone or "",
        "notification_channel": client.notification_channel or "email",
        "notifications_active": bool(client.notifications_active),
        "sites": [{
            "id": s.id, "site_name": s.site_name,
            "sensor_count": len(s.sensors), "video_url": s.video_url,
            "demo_active": s.demo_started_at is not None,
        } for s in client.sites],
    }

@app.put("/my-contact")
def update_my_contact(req: ContactUpdate, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    client = db.query(Client).filter(Client.user_id == user.id).first()
    if not client:
        raise HTTPException(status_code=404, detail="No client record found")
    if req.contact_name is not None: client.contact_name = req.contact_name
    if req.contact_email is not None: client.contact_email = req.contact_email
    if req.contact_phone is not None: client.contact_phone = req.contact_phone
    db.commit()
    return {"message": "Contact updated"}

@app.put("/my-notifications")
def update_my_notifications(req: NotificationUpdate, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    client = db.query(Client).filter(Client.user_id == user.id).first()
    if not client:
        raise HTTPException(status_code=404, detail="No client record found")
    if req.notification_channel is not None:
        if req.notification_channel not in ("email", "sms", "both", "none"):
            raise HTTPException(status_code=400, detail="Invalid channel")
        client.notification_channel = req.notification_channel
    if req.notifications_active is not None:
        client.notifications_active = req.notifications_active
    db.commit()
    return {"message": "Notification preferences updated"}

# ============================================================
#  SITES
# ============================================================

@app.get("/clients/{client_id}/sites")
def list_sites(client_id: int, search: str = "", page: int = 1, per_page: int = 10,
               user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    q = db.query(Site).filter(Site.client_id == client_id)
    if search: q = q.filter(Site.site_name.ilike(f"%{search}%"))
    total = q.count()
    sites = q.order_by(Site.created_at.desc()).offset((page - 1) * per_page).limit(per_page).all()
    return {
        "sites": [{
            "id": s.id, "site_name": s.site_name,
            "sensor_count": len(s.sensors), "video_url": s.video_url,
            "alert_email": s.alert_email, "alert_phone": s.alert_phone,
            "demo_active": s.demo_started_at is not None,
            "demo_started_at": s.demo_started_at.isoformat() if s.demo_started_at else None,
            "demo_interval_seconds": s.demo_interval_seconds,
            "created_at": s.created_at.isoformat() if s.created_at else "",
            "view_count": len(s.dashboard_views), "threshold_count": len(s.thresholds),
        } for s in sites],
        "total": total, "page": page, "per_page": per_page,
    }

@app.post("/clients/{client_id}/sites")
def create_site(client_id: int, req: SiteCreate, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if user.role != "admin":
        raise HTTPException(status_code=403, detail="Admin only")
    site = Site(site_name=req.site_name, video_url=req.video_url,
                alert_email=req.alert_email, alert_phone=req.alert_phone,
                latitude=req.latitude, longitude=req.longitude,
                client_id=client_id)
    db.add(site); db.commit(); db.refresh(site)
    return {"id": site.id, "site_name": site.site_name, "message": "Site created"}

@app.get("/sites/{site_id}")
def get_site(site_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    site = db.query(Site).filter(Site.id == site_id).first()
    if not site:
        raise HTTPException(status_code=404, detail="Site not found")
    if not user_can_access_site(user, site, db):
        raise HTTPException(status_code=403, detail="Not authorized")
    return {
        "id": site.id, "site_name": site.site_name, "video_url": site.video_url,
        "alert_email": site.alert_email, "alert_phone": site.alert_phone,
        "latitude": site.latitude, "longitude": site.longitude,
        "client_id": site.client_id,
        "client_name": site.client.client_name if site.client else "",
        "sensor_count": len(site.sensors),
        "sensors": [{"id": s.id, "sensor_name": s.sensor_name, "unit": s.unit} for s in site.sensors],
        "demo_active": site.demo_started_at is not None,
        "demo_started_at": site.demo_started_at.isoformat() if site.demo_started_at else None,
        "demo_history_end_at": site.demo_history_end_at.isoformat() if site.demo_history_end_at else None,
        "demo_interval_seconds": site.demo_interval_seconds,
        "demo_history_interval_seconds": site.demo_history_interval_seconds,
    }

@app.put("/sites/{site_id}")
def update_site(site_id: int, req: SiteUpdate, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if user.role != "admin":
        raise HTTPException(status_code=403, detail="Admin only")
    site = db.query(Site).filter(Site.id == site_id).first()
    if not site: raise HTTPException(status_code=404, detail="Site not found")
    if req.site_name is not None: site.site_name = req.site_name
    if req.video_url is not None: site.video_url = req.video_url
    if req.alert_email is not None: site.alert_email = req.alert_email
    if req.alert_phone is not None: site.alert_phone = req.alert_phone
    if req.latitude is not None: site.latitude = req.latitude
    if req.longitude is not None: site.longitude = req.longitude
    db.commit()
    return {"message": "Site updated"}

@app.delete("/sites/{site_id}")
def delete_site(site_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if user.role != "admin":
        raise HTTPException(status_code=403, detail="Admin only")
    site = db.query(Site).filter(Site.id == site_id).first()
    if not site: raise HTTPException(status_code=404, detail="Site not found")
    db.delete(site); db.commit()
    return {"message": "Site deleted"}

@app.put("/sites/{site_id}/demo")
def update_site_demo(site_id: int, req: DemoControl, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Admin-only: configure demo streaming, including two-phase (history + live) mode."""
    if user.role != "admin":
        raise HTTPException(status_code=403, detail="Admin only")
    site = db.query(Site).filter(Site.id == site_id).first()
    if not site: raise HTTPException(status_code=404, detail="Site not found")

    def parse_iso(s):
        v = s.strip().lower()
        if v in ("", "null", "none"): return None
        try:
            return datetime.fromisoformat(s.replace("Z", "+00:00"))
        except ValueError:
            raise HTTPException(status_code=400, detail=f"Invalid ISO 8601 timestamp: {s}")

    if req.demo_started_at is not None:
        site.demo_started_at = parse_iso(req.demo_started_at)
    if req.demo_history_end_at is not None:
        site.demo_history_end_at = parse_iso(req.demo_history_end_at)
    if req.demo_interval_seconds is not None:
        if req.demo_interval_seconds < 1:
            raise HTTPException(status_code=400, detail="Interval must be >= 1 second")
        site.demo_interval_seconds = req.demo_interval_seconds
    if req.demo_history_interval_seconds is not None:
        if req.demo_history_interval_seconds < 1:
            raise HTTPException(status_code=400, detail="History interval must be >= 1 second")
        site.demo_history_interval_seconds = req.demo_history_interval_seconds

    db.commit()
    return {
        "message": "Demo settings updated",
        "demo_started_at": site.demo_started_at.isoformat() if site.demo_started_at else None,
        "demo_history_end_at": site.demo_history_end_at.isoformat() if site.demo_history_end_at else None,
        "demo_interval_seconds": site.demo_interval_seconds,
        "demo_history_interval_seconds": site.demo_history_interval_seconds,
    }

# ============================================================
#  DATA UPLOAD
# ============================================================

@app.post("/sites/{site_id}/upload-data")
async def upload_data(site_id: int, file: UploadFile = File(...),
                      user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if user.role != "admin":
        raise HTTPException(status_code=403, detail="Admin only")
    site = db.query(Site).filter(Site.id == site_id).first()
    if not site: raise HTTPException(status_code=404, detail="Site not found")

    contents = await file.read()
    try:
        if file.filename.endswith('.csv'):
            df = pd.read_csv(io.BytesIO(contents))
        else:
            df = pd.read_excel(io.BytesIO(contents))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error reading file: {e}")

    timestamp_col = None
    if 'Date (m/d/y)' in df.columns and 'Time (hour)' in df.columns:
        df['Timestamp'] = pd.to_datetime(df['Date (m/d/y)'].astype(str) + ' ' + df['Time (hour)'].astype(str), errors='coerce')
        timestamp_col = 'Timestamp'
    elif 'Timestamp' in df.columns:
        df['Timestamp'] = pd.to_datetime(df['Timestamp'], errors='coerce')
        timestamp_col = 'Timestamp'
    else:
        for col in df.columns:
            if 'date' in col.lower() or 'time' in col.lower():
                try:
                    df[col] = pd.to_datetime(df[col], errors='coerce')
                    timestamp_col = col
                    break
                except Exception:
                    continue

    if not timestamp_col:
        raise HTTPException(status_code=400, detail="No valid timestamp column found")

    exclude = {timestamp_col, 'Date (m/d/y)', 'Time (hour)', 'Logger Name', 'Array #',
               'Year', 'Month', 'Day', 'Hours and Minutes', 'Seconds'}
    sensor_cols = [c for c in df.columns
                   if c not in exclude and 'Unnamed' not in c
                   and df[c].dtype in ['float64', 'int64', 'float32', 'int32']]

    if not sensor_cols:
        raise HTTPException(status_code=400, detail="No numeric sensor columns found")

    for old in db.query(Sensor).filter(Sensor.site_id == site_id).all():
        db.query(SensorData).filter(SensorData.sensor_id == old.id).delete()
        db.delete(old)
    db.flush()

    outlier_report = {}
    sensors_created = []
    for col in sensor_cols:
        unit = extract_unit(col)
        sensor = Sensor(sensor_name=col, unit=unit, site_id=site_id)
        db.add(sensor); db.flush()
        sensors_created.append({"name": col, "unit": unit})

        values = df[col].tolist()
        outliers = detect_outliers_iqr(values)
        if outliers:
            outlier_report[col] = {"count": len(outliers)}

        for i, row in df.iterrows():
            ts = row[timestamp_col]
            val = row[col]
            if pd.isna(ts): continue
            db.add(SensorData(
                sensor_id=sensor.id, timestamp=ts,
                value=float(val) if not pd.isna(val) else None,
                is_outlier=(i in outliers),
            ))
    db.commit()
    return {"message": "Data uploaded successfully", "sensors": sensors_created,
            "row_count": len(df), "outlier_report": outlier_report}

# ============================================================
#  SENSORS & CHART DATA
# ============================================================

@app.get("/sites/{site_id}/sensors")
def list_sensors(site_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    site = db.query(Site).filter(Site.id == site_id).first()
    if not site: raise HTTPException(status_code=404, detail="Site not found")
    if not user_can_access_site(user, site, db):
        raise HTTPException(status_code=403, detail="Not authorized")
    sensors = db.query(Sensor).filter(Sensor.site_id == site_id).all()
    return [{
        "id": s.id, "sensor_name": s.sensor_name, "unit": s.unit,
        "data_count": db.query(SensorData).filter(SensorData.sensor_id == s.id).count(),
    } for s in sensors]


@app.get("/sites/{site_id}/chart-data")
def get_chart_data(site_id: int, sensor_names: str = "", exclude_outliers: bool = False,
                   user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Chart-ready time series. Demo streaming has two phases:
       - History phase: points 0..N_history at history_interval spacing,
         spanning [demo_started_at, demo_history_end_at]
       - Live phase: points N_history+ at live interval spacing,
         spanning [demo_history_end_at, now]
       If demo_history_end_at is null, falls back to single-interval mode.
    """
    if not sensor_names:
        return {"data": [], "sensors": {}}

    site = db.query(Site).filter(Site.id == site_id).first()
    if not site: raise HTTPException(status_code=404, detail="Site not found")
    if not user_can_access_site(user, site, db):
        raise HTTPException(status_code=403, detail="Not authorized")

    names = [n.strip() for n in sensor_names.split(",") if n.strip()]
    sensors = db.query(Sensor).filter(Sensor.site_id == site_id, Sensor.sensor_name.in_(names)).all()
    if not sensors:
        return {"data": [], "sensors": {}}

    demo_mode = site.demo_started_at is not None
    n_visible = None
    history_count = 0
    has_history_phase = False
    live_interval_s = max(1, site.demo_interval_seconds or 5)
    history_interval_s = max(1, site.demo_history_interval_seconds or 30)

    if demo_mode:
        now = datetime.utcnow()
        has_history_phase = site.demo_history_end_at is not None and site.demo_history_end_at > site.demo_started_at

        if has_history_phase:
            history_duration_s = (site.demo_history_end_at - site.demo_started_at).total_seconds()
            history_count = max(0, int(history_duration_s // history_interval_s))

            if now <= site.demo_started_at:
                return {"data": [], "sensors": {s.sensor_name: s.unit for s in sensors},
                        "streaming": True, "n_visible": 0}
            elif now <= site.demo_history_end_at:
                # Still inside history phase — only partial pre-history visible
                history_elapsed_s = (now - site.demo_started_at).total_seconds()
                n_visible = int(history_elapsed_s // history_interval_s) + 1
            else:
                # Past history end → all of history + live-phase points
                live_elapsed_s = (now - site.demo_history_end_at).total_seconds()
                n_visible = history_count + int(live_elapsed_s // live_interval_s) + 1
        else:
            # Single-phase fallback (backward compatible)
            elapsed_s = (now - site.demo_started_at).total_seconds()
            if elapsed_s < 0:
                return {"data": [], "sensors": {s.sensor_name: s.unit for s in sensors},
                        "streaming": True, "n_visible": 0}
            n_visible = int(elapsed_s // live_interval_s) + 1

    all_data = {}
    sensor_info = {}
    for sensor in sensors:
        sensor_info[sensor.sensor_name] = sensor.unit
        q = db.query(SensorData).filter(SensorData.sensor_id == sensor.id)
        if exclude_outliers:
            q = q.filter(SensorData.is_outlier == False)
        q = q.order_by(SensorData.timestamp.asc())
        if demo_mode and n_visible is not None:
            q = q.limit(n_visible)
        rows = q.all()
        for i, dp in enumerate(rows):
            if demo_mode:
                if has_history_phase and i < history_count:
                    shifted = site.demo_started_at + timedelta(seconds=i * history_interval_s)
                elif has_history_phase:
                    shifted = site.demo_history_end_at + timedelta(seconds=(i - history_count) * live_interval_s)
                else:
                    shifted = site.demo_started_at + timedelta(seconds=i * live_interval_s)
                ts_key = shifted.isoformat()
            else:
                ts_key = dp.timestamp.isoformat()
            if ts_key not in all_data:
                all_data[ts_key] = {"timestamp": ts_key}
            all_data[ts_key][sensor.sensor_name] = dp.value

    sorted_data = sorted(all_data.values(), key=lambda x: x["timestamp"])
    payload = {"data": sorted_data, "sensors": sensor_info}
    if demo_mode:
        payload["streaming"] = True
        payload["n_visible"] = n_visible
        payload["demo_started_at"] = site.demo_started_at.isoformat()
        payload["demo_interval_seconds"] = site.demo_interval_seconds
        if has_history_phase:
            payload["demo_history_end_at"] = site.demo_history_end_at.isoformat()
            payload["demo_history_interval_seconds"] = site.demo_history_interval_seconds
            payload["history_count"] = history_count
    return payload

# ============================================================
#  DASHBOARD VIEWS
# ============================================================

@app.get("/sites/{site_id}/views")
def list_views(site_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    views = db.query(DashboardView).filter(DashboardView.site_id == site_id).order_by(DashboardView.view_order).all()
    return [{
        "id": v.id, "view_title": v.view_title,
        "left_axis_sensors": v.left_axis_sensors or [],
        "right_axis_sensors": v.right_axis_sensors or [],
        "left_min": v.left_min, "left_max": v.left_max,
        "right_min": v.right_min, "right_max": v.right_max,
        "auto_scale": v.auto_scale, "exclude_outliers": v.exclude_outliers,
        "view_order": v.view_order,
    } for v in views]

@app.post("/sites/{site_id}/views")
def create_view(site_id: int, req: ViewCreate, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if user.role != "admin":
        raise HTTPException(status_code=403, detail="Admin only")
    count = db.query(DashboardView).filter(DashboardView.site_id == site_id).count()
    v = DashboardView(
        site_id=site_id, view_title=req.view_title,
        left_axis_sensors=req.left_axis_sensors, right_axis_sensors=req.right_axis_sensors,
        left_min=req.left_min, left_max=req.left_max,
        right_min=req.right_min, right_max=req.right_max,
        auto_scale=req.auto_scale, exclude_outliers=req.exclude_outliers,
        view_order=count,
    )
    db.add(v); db.commit(); db.refresh(v)
    return {"id": v.id, "message": "View created"}

@app.put("/views/{view_id}")
def update_view(view_id: int, req: ViewUpdate, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if user.role != "admin":
        raise HTTPException(status_code=403, detail="Admin only")
    v = db.query(DashboardView).filter(DashboardView.id == view_id).first()
    if not v: raise HTTPException(status_code=404, detail="View not found")
    for f in ['view_title', 'left_axis_sensors', 'right_axis_sensors',
              'left_min', 'left_max', 'right_min', 'right_max',
              'auto_scale', 'exclude_outliers']:
        val = getattr(req, f)
        if val is not None: setattr(v, f, val)
    db.commit()
    return {"message": "View updated"}

@app.delete("/views/{view_id}")
def delete_view(view_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if user.role != "admin":
        raise HTTPException(status_code=403, detail="Admin only")
    v = db.query(DashboardView).filter(DashboardView.id == view_id).first()
    if not v: raise HTTPException(status_code=404, detail="View not found")
    db.delete(v); db.commit()
    return {"message": "View deleted"}

# ============================================================
#  THRESHOLDS  (client-editable for their own sites)
# ============================================================

@app.get("/sites/{site_id}/thresholds")
def list_thresholds(site_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    site = db.query(Site).filter(Site.id == site_id).first()
    if not site: raise HTTPException(status_code=404, detail="Site not found")
    if not user_can_access_site(user, site, db):
        raise HTTPException(status_code=403, detail="Not authorized")
    thresholds = db.query(Threshold).filter(Threshold.site_id == site_id).all()
    return [{
        "id": t.id, "sensor_name": t.sensor_name, "sensor_unit": t.sensor_unit,
        "condition": t.condition, "threshold_value": t.threshold_value,
        "threshold_max": t.threshold_max, "alert_message": t.alert_message,
    } for t in thresholds]

@app.post("/sites/{site_id}/thresholds")
def create_threshold(site_id: int, req: ThresholdCreate, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    site = db.query(Site).filter(Site.id == site_id).first()
    if not site: raise HTTPException(status_code=404, detail="Site not found")
    if not user_can_access_site(user, site, db):
        raise HTTPException(status_code=403, detail="Not authorized")
    t = Threshold(site_id=site_id, sensor_name=req.sensor_name, sensor_unit=req.sensor_unit,
                  condition=req.condition, threshold_value=req.threshold_value,
                  threshold_max=req.threshold_max, alert_message=req.alert_message)
    db.add(t); db.commit(); db.refresh(t)
    return {"id": t.id, "message": "Threshold created"}

@app.put("/thresholds/{threshold_id}")
def update_threshold(threshold_id: int, req: ThresholdUpdate, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    t = db.query(Threshold).filter(Threshold.id == threshold_id).first()
    if not t: raise HTTPException(status_code=404, detail="Threshold not found")
    if not user_can_access_threshold(user, t, db):
        raise HTTPException(status_code=403, detail="Not authorized")
    for f in ['sensor_name', 'sensor_unit', 'condition', 'threshold_value', 'threshold_max', 'alert_message']:
        val = getattr(req, f)
        if val is not None: setattr(t, f, val)
    db.commit()
    return {"message": "Threshold updated"}

@app.delete("/thresholds/{threshold_id}")
def delete_threshold(threshold_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    t = db.query(Threshold).filter(Threshold.id == threshold_id).first()
    if not t: raise HTTPException(status_code=404, detail="Threshold not found")
    if not user_can_access_threshold(user, t, db):
        raise HTTPException(status_code=403, detail="Not authorized")
    db.delete(t); db.commit()
    return {"message": "Threshold deleted"}

# ============================================================
#  EXPORT
# ============================================================

@app.get("/sites/{site_id}/export-csv")
def export_csv(site_id: int, sensor_names: str = "", exclude_outliers: bool = False,
               user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    site = db.query(Site).filter(Site.id == site_id).first()
    if not site: raise HTTPException(status_code=404, detail="Site not found")
    if not user_can_access_site(user, site, db):
        raise HTTPException(status_code=403, detail="Not authorized")
    sensors = db.query(Sensor).filter(Sensor.site_id == site_id).all()
    if sensor_names:
        names = [n.strip() for n in sensor_names.split(",")]
        sensors = [s for s in sensors if s.sensor_name in names]
    if not sensors:
        raise HTTPException(status_code=400, detail="No sensors found")

    all_data = {}
    for sensor in sensors:
        q = db.query(SensorData).filter(SensorData.sensor_id == sensor.id)
        if exclude_outliers:
            q = q.filter(SensorData.is_outlier == False)
        for dp in q.order_by(SensorData.timestamp).all():
            ts_key = dp.timestamp.isoformat()
            if ts_key not in all_data: all_data[ts_key] = {"Timestamp": ts_key}
            all_data[ts_key][sensor.sensor_name] = dp.value

    df = pd.DataFrame(sorted(all_data.values(), key=lambda x: x["Timestamp"]))
    output = io.StringIO()
    df.to_csv(output, index=False)
    output.seek(0)
    filename = f"{site.site_name.replace(' ', '_')}_export.csv"
    return StreamingResponse(io.BytesIO(output.getvalue().encode()), media_type="text/csv",
                             headers={"Content-Disposition": f"attachment; filename={filename}"})

# ============================================================
#  STARTUP — auto-seed admin + demo data
# ============================================================

@app.on_event("startup")
def startup():
    from seed_demo_data import seed_all
    db = SessionLocal()
    try:
        seed_all(db, pwd_context)
    finally:
        db.close()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
