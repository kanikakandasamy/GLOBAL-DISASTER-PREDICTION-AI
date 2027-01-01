"""Initial schema for Global Disaster Prediction and Early Warning System.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2027-01-01 00:00:00.000000
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0001_initial_schema"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Create initial tables."""
    op.create_table(
        "monitored_locations",
        sa.Column("location_id", sa.String(length=64), primary_key=True),
        sa.Column("name", sa.String(length=120), nullable=False),
        sa.Column("country", sa.String(length=120), nullable=False),
        sa.Column("region", sa.String(length=80), nullable=False),
        sa.Column("climate_zone", sa.String(length=160), nullable=False),
        sa.Column("latitude", sa.Float(), nullable=False),
        sa.Column("longitude", sa.Float(), nullable=False),
        sa.Column("elevation_m", sa.Float(), nullable=True),
        sa.Column("ghcn_station_id", sa.String(length=32), nullable=True),
        sa.Column("geo_holdout", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("active", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        sa.Column("baseline_summary_json", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "risk_assessments",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column(
            "location_id",
            sa.String(length=64),
            sa.ForeignKey("monitored_locations.location_id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("location_name", sa.String(length=160), nullable=False),
        sa.Column("latitude", sa.Float(), nullable=False),
        sa.Column("longitude", sa.Float(), nullable=False),
        sa.Column("mode", sa.String(length=48), nullable=False),
        sa.Column("flood_probability", sa.Float(), nullable=False),
        sa.Column("flood_risk_level", sa.String(length=24), nullable=False),
        sa.Column("rainfall_probability", sa.Float(), nullable=False),
        sa.Column("rainfall_risk_level", sa.String(length=24), nullable=False),
        sa.Column("heatwave_probability", sa.Float(), nullable=False),
        sa.Column("heatwave_risk_level", sa.String(length=24), nullable=False),
        sa.Column("composite_risk_score", sa.Float(), nullable=False),
        sa.Column("composite_risk_level", sa.String(length=24), nullable=False),
        sa.Column("model_is_prototype", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("observation_timestamp", sa.String(length=64), nullable=True),
        sa.Column("data_sources_json", sa.JSON(), nullable=False),
        sa.Column("input_features_json", sa.JSON(), nullable=False),
        sa.Column("hazard_details_json", sa.JSON(), nullable=False),
    )
    op.create_index("ix_risk_assessments_created_at", "risk_assessments", ["created_at"])

    op.create_table(
        "alert_events",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column(
            "assessment_id",
            sa.Integer(),
            sa.ForeignKey("risk_assessments.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("location_id", sa.String(length=64), nullable=True),
        sa.Column("location_name", sa.String(length=160), nullable=False),
        sa.Column("latitude", sa.Float(), nullable=False),
        sa.Column("longitude", sa.Float(), nullable=False),
        sa.Column("hazard_type", sa.String(length=32), nullable=False),
        sa.Column("severity", sa.String(length=24), nullable=False),
        sa.Column("status", sa.String(length=24), nullable=False),
        sa.Column("probability_score", sa.Float(), nullable=True),
        sa.Column("title", sa.String(length=240), nullable=False),
        sa.Column("message", sa.Text(), nullable=False),
        sa.Column("source_name", sa.String(length=120), nullable=False),
        sa.Column("is_experimental_project_advisory", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        sa.Column("acknowledged_note", sa.Text(), nullable=True),
    )
    op.create_index("ix_alert_events_created_at", "alert_events", ["created_at"])
    op.create_index("ix_alert_events_hazard_type", "alert_events", ["hazard_type"])
    op.create_index("ix_alert_events_severity", "alert_events", ["severity"])
    op.create_index("ix_alert_events_status", "alert_events", ["status"])

    op.create_table(
        "cyclone_snapshots",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("fetched_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("external_id", sa.String(length=120), nullable=False),
        sa.Column("source", sa.String(length=32), nullable=False),
        sa.Column("title", sa.String(length=240), nullable=False),
        sa.Column("alert_level", sa.String(length=32), nullable=False),
        sa.Column("latitude", sa.Float(), nullable=True),
        sa.Column("longitude", sa.Float(), nullable=True),
        sa.Column("event_timestamp", sa.String(length=64), nullable=True),
        sa.Column("source_url", sa.String(length=500), nullable=True),
        sa.Column("metadata_json", sa.JSON(), nullable=False),
    )
    op.create_index("ix_cyclone_snapshots_fetched_at", "cyclone_snapshots", ["fetched_at"])
    op.create_index("ix_cyclone_snapshots_external_id", "cyclone_snapshots", ["external_id"])


def downgrade() -> None:
    """Drop initial tables."""
    op.drop_table("cyclone_snapshots")
    op.drop_table("alert_events")
    op.drop_table("risk_assessments")
    op.drop_table("monitored_locations")
