"""Cross-module features: everything here combines at least two of the three parts.

    pre-fire risk (fire_engine)  --event date / location-->  burn severity (burn_severity)
                                 --burn scar / location-->   post-fire recovery (post_fire_recovery)
"""
from .lifecycle import event_lifecycle, prefire_risk, risk_vs_severity, study_area_coverage

__all__ = ["event_lifecycle", "prefire_risk", "risk_vs_severity", "study_area_coverage"]
