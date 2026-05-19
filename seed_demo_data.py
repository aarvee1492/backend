"""
Auto-seed admin + a demo client + the BTLS-2 site with sample sensor data.
Idempotent — checks for existing records before creating.

Runs on app startup via main.py.
"""

import json
import os
from datetime import datetime, timedelta


def seed_all(db, pwd_context):
    # Import models inside function to avoid circular imports
    from main import User, Client, Site, Sensor, SensorData

    # ── 1) Admin user ──────────────────────────────────────
    admin = db.query(User).filter(User.email == "admin@adaptive.com").first()
    if not admin:
        admin = User(
            email="admin@adaptive.com",
            password_hash=pwd_context.hash("admin123"),
            role="admin",
            display_name="Admin",
        )
        db.add(admin)
        db.commit()
        print("✓ Admin created: admin@adaptive.com / admin123")

    # ── 2) Demo client user + Client record ─────────────────
    demo_user = db.query(User).filter(User.email == "client@demo.com").first()
    if not demo_user:
        demo_user = User(
            email="client@demo.com",
            password_hash=pwd_context.hash("demo123"),
            role="client",
            display_name="AME Demo Client",
        )
        db.add(demo_user)
        db.flush()

    demo_client = db.query(Client).filter(Client.user_id == demo_user.id).first()
    if not demo_client:
        demo_client = Client(
            client_name="AME Demo",
            project_code="DEMO-1",
            user_id=demo_user.id,
            contact_name="Venu Tammineni",
            contact_email="contactvenu@gmail.com",
            contact_phone="+1 555-0100",
            notification_channel="email",
            notifications_active=True,
        )
        db.add(demo_client)
        db.commit()
        print("✓ Demo client created: client@demo.com / demo123")

    # ── 3) BTLS-2 site ─────────────────────────────────────
    site = db.query(Site).filter(
        Site.client_id == demo_client.id,
        Site.site_name == "BTLS-2 · Live Site Monitoring",
    ).first()
    if not site:
        # Two-phase demo streaming:
        #   - History: 1 day of pre-history at 30s intervals (2,880 points consumed)
        #   - Live:    new points every 5 seconds going forward
        # With 6,241 total readings, that leaves 3,361 points × 5s = ~4.7 hours
        # of live streaming runway after history.
        now = datetime.utcnow()
        site = Site(
            site_name="BTLS-2 · Live Site Monitoring",
            video_url="",
            client_id=demo_client.id,
            latitude=30.363030,
            longitude=-91.031987,
            demo_started_at=now - timedelta(days=1),
            demo_history_end_at=now,
            demo_history_interval_seconds=30,
            demo_interval_seconds=5,
        )
        db.add(site)
        db.commit()
        db.refresh(site)
        print(f"✓ BTLS-2 site created (id={site.id}) with demo streaming pre-enabled")

    # ── 4) Sensors + data points ────────────────────────────
    existing_data_count = db.query(SensorData).join(Sensor).filter(Sensor.site_id == site.id).count()
    if existing_data_count > 0:
        print(f"✓ BTLS-2 already has {existing_data_count:,} data points (skipping seed)")
        return

    seed_path = os.path.join(os.path.dirname(__file__), "btls2_seed_data.json")
    if not os.path.exists(seed_path):
        print(f"⚠ Seed data file not found at {seed_path} — skipping data seed")
        return

    with open(seed_path) as f:
        raw_rows = json.load(f)
    # Format: [["2024-06-13 00:00:00", pz_value, tpc_value], ...]

    # Create two sensors
    pz_sensor = Sensor(sensor_name="PZ-Base", unit="psf", site_id=site.id)
    tpc_sensor = Sensor(sensor_name="TPC", unit="psf", site_id=site.id)
    db.add_all([pz_sensor, tpc_sensor])
    db.commit()
    db.refresh(pz_sensor)
    db.refresh(tpc_sensor)

    # Insert data points. Timestamps stay as-is from CSV; the chart-data endpoint
    # will re-stamp them to be evenly spaced from demo_started_at when streaming.
    bulk = []
    for r in raw_rows:
        try:
            ts = datetime.fromisoformat(r[0])
            bulk.append(SensorData(sensor_id=pz_sensor.id, timestamp=ts, value=float(r[1])))
            bulk.append(SensorData(sensor_id=tpc_sensor.id, timestamp=ts, value=float(r[2])))
        except (ValueError, TypeError):
            continue
    db.bulk_save_objects(bulk)
    db.commit()
    print(f"✓ Seeded {len(raw_rows):,} readings into BTLS-2 (PZ-Base + TPC)")
