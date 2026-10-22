"""Deterministic prototype rules, independent of any UI or work-order storage."""

from copy import deepcopy
from dataclasses import asdict, dataclass
from math import isfinite
from numbers import Real

from src.data_validation import positive_integer


SEVERITIES = ("NORMAL", "WATCH", "HIGH", "CRITICAL")
ACTIONS = {
    "NORMAL": "Continue monitoring; no actionable concern detected by the prototype.",
    "WATCH": "Increase monitoring and review telemetry reliability and model evidence.",
    "HIGH": "Request human maintenance inspection and planning; review the draft work order.",
    "CRITICAL": "Request urgent human maintenance review; verify the low-RUL estimate.",
}


@dataclass(frozen=True)
class TriagePolicy:
    """Engineering assumptions, not certified aerospace thresholds."""

    critical_rul: float = 15.0
    high_rul: float = 30.0
    watch_rul: float = 60.0
    persistence_cycles: int = 3
    max_unavailable_fraction: float = 0.25

    def __post_init__(self):
        thresholds = (self.critical_rul, self.high_rul, self.watch_rul)
        if (any(isinstance(v, bool) or not isinstance(v, Real) or not isfinite(v) for v in thresholds)
                or not 0 <= self.critical_rul < self.high_rul < self.watch_rul):
            raise ValueError("RUL thresholds must be finite, nonnegative and strictly increasing")
        positive_integer(self.persistence_cycles, "persistence_cycles")
        if not isinstance(self.persistence_cycles, int) or isinstance(self.persistence_cycles, bool):
            raise ValueError("persistence_cycles must be an integer")
        if (isinstance(self.max_unavailable_fraction, bool)
                or not isinstance(self.max_unavailable_fraction, Real)
                or not isfinite(self.max_unavailable_fraction)
                or not 0 <= self.max_unavailable_fraction < 1):
            raise ValueError("max_unavailable_fraction must be in [0, 1)")


class TriageAgent:
    def __init__(self, policy=None):
        self.policy = policy or TriagePolicy()
        self.state = {}

    def evaluate(self, evidence):
        """Consume complete evidence, not partially failed inference results.

        A missing/nonfinite/negative RUL cannot support a RUL rule. Poor
        telemetry marks data insufficient even if imputation yields a number.
        Finite low-RUL evidence still escalates for human verification.
        """
        if not isinstance(evidence, dict):
            raise ValueError("Triage evidence must be a dictionary")
        engine = positive_integer(evidence.get("engine_id"), "engine_id")
        cycle = positive_integer(evidence.get("cycle"), "cycle")
        previous = self.state.get(engine)
        if previous and cycle != previous["cycle"] + 1:
            raise ValueError("Triage cycles must increase consecutively; reset explicitly for a new segment")
        score = evidence.get("anomaly_score")
        threshold = evidence.get("anomaly_threshold")
        flag = evidence.get("anomaly_flag")
        if (any(isinstance(v, bool) or not isinstance(v, Real) or not isfinite(v)
                for v in (score, threshold)) or not isinstance(flag, bool)
                or flag != (score >= threshold)):
            raise ValueError("Complete, finite and consistent anomaly evidence is required")
        if evidence.get("warmup_status") not in ("WARMUP", "READY"):
            raise ValueError("warmup_status must be WARMUP or READY")
        quality = evidence.get("data_quality_summary")
        if not isinstance(quality, dict):
            raise ValueError("data_quality_summary is required")
        fraction = quality.get("unavailable_required_fraction")
        if (isinstance(fraction, bool) or not isinstance(fraction, Real)
                or not isfinite(fraction) or not 0 <= fraction <= 1
                or not isinstance(quality.get("rolling_ready"), bool)
                or not isinstance(quality.get("required_invalid_readings"), list)):
            raise ValueError("Invalid data-quality evidence")
        rul = evidence.get("predicted_rul")
        valid_rul = (not isinstance(rul, bool) and isinstance(rul, Real)
                     and isfinite(rul) and rul >= 0)
        insufficient = not valid_rul or fraction > self.policy.max_unavailable_fraction
        concerns = bool(quality["required_invalid_readings"]) or fraction > 0
        eligible = (evidence["warmup_status"] == "READY" and quality["rolling_ready"]
                    and fraction == 0 and not insufficient)
        streak = (previous["anomaly_streak"] if previous else 0) + 1 if eligible and flag else 0
        persistent = streak >= self.policy.persistence_cycles
        rules, reasons = [], []
        severity = "NORMAL"

        if valid_rul and rul <= self.policy.critical_rul:
            severity = "CRITICAL"
            rules.append("RUL_CRITICAL")
            reasons.append(f"Predicted RUL {rul:g} cycles is at or below the prototype {self.policy.critical_rul:g}-cycle critical threshold.")
        elif valid_rul and rul <= self.policy.high_rul:
            severity = "HIGH"
            rules.append("RUL_HIGH")
            reasons.append(f"Predicted RUL {rul:g} cycles is at or below the prototype {self.policy.high_rul:g}-cycle inspection threshold.")
        elif valid_rul and rul <= self.policy.watch_rul and persistent:
            severity = "HIGH"
            rules.append("PERSISTENT_ANOMALY_LOW_RUL")
            reasons.append(f"Anomaly score exceeds threshold for {streak} consecutive eligible cycles and RUL is at most {self.policy.watch_rul:g} cycles.")
        elif valid_rul and rul <= self.policy.watch_rul:
            severity = "WATCH"
            rules.append("RUL_WATCH")
            reasons.append(f"Predicted RUL {rul:g} cycles is at or below the prototype {self.policy.watch_rul:g}-cycle monitoring threshold.")

        if flag and eligible:
            if severity == "NORMAL":
                severity = "WATCH"
            rules.append("ANOMALY_PERSISTENT" if persistent else "ANOMALY_ISOLATED")
            reasons.append(f"Model-detected deviation on {streak} consecutive eligible cycle(s); this is not a physical-fault diagnosis.")
        elif flag and evidence["warmup_status"] == "WARMUP":
            rules.append("ANOMALY_WARMUP_PROVISIONAL")
            reasons.append("Startup anomaly is provisional and does not independently increase severity.")

        if insufficient:
            rules.append("INSUFFICIENT_DATA")
            reasons.append("RUL evidence is missing/invalid or too many required readings are unavailable; inspect telemetry before relying on estimates.")
        if concerns:
            rules.append("DATA_QUALITY_CONCERN")
            reasons.append("Required readings are invalid, repaired or unavailable; verify telemetry reliability.")
        if evidence["warmup_status"] == "READY" and not quality["rolling_ready"]:
            concerns = True
            rules.append("ROLLING_WINDOW_INCOMPLETE")
            reasons.append("The rolling buffer has insufficient available sensor values after startup.")
        if (insufficient or concerns) and severity == "NORMAL":
            severity = "WATCH"
        if not rules:
            rules.append("NO_ACTIONABLE_CONCERN")
            reasons.append("No configured RUL, eligible anomaly or telemetry concern was detected.")
        action = ACTIONS[severity]
        if insufficient:
            action += " Arrange a telemetry-quality inspection; the evidence status is INSUFFICIENT_DATA."
        result = {
            "engine_id": engine, "cycle": cycle, "severity": severity,
            "decision_status": "INSUFFICIENT_DATA" if insufficient else "SUFFICIENT_DATA",
            "rule_ids": rules, "reasons": reasons, "recommended_action": action,
            "human_review_required": severity != "NORMAL" or insufficient,
            "anomaly_streak": streak, "persistent_anomaly": persistent,
            "anomaly_eligible": eligible,
            "evidence": deepcopy({**evidence, "predicted_rul": float(rul) if valid_rul else None}),
            "policy": asdict(self.policy),
        }
        self.state[engine] = {"cycle": cycle, "anomaly_streak": streak, "last_severity": severity}
        return result

    def reset(self, engine_id=None):
        if engine_id is None:
            self.state.clear()
        else:
            self.state.pop(positive_integer(engine_id, "engine_id"), None)

    def export_state(self):
        return {"version": 1, "policy": asdict(self.policy),
                "engines": {str(k): deepcopy(v) for k, v in self.state.items()}}

    def import_state(self, snapshot):
        if (not isinstance(snapshot, dict) or snapshot.get("version") != 1
                or snapshot.get("policy") != asdict(self.policy)
                or not isinstance(snapshot.get("engines"), dict)):
            raise ValueError("Triage snapshot or policy does not match")
        restored = {}
        for key, value in snapshot["engines"].items():
            if not isinstance(key, str) or not key.isdecimal() or str(int(key)) != key:
                raise ValueError("Invalid triage engine ID")
            engine = positive_integer(int(key), "engine_id")
            if not isinstance(value, dict) or value.get("last_severity") not in SEVERITIES:
                raise ValueError("Invalid triage engine state")
            cycle = positive_integer(value.get("cycle"), "cycle")
            streak = value.get("anomaly_streak")
            if type(streak) is not int or not 0 <= streak <= cycle:
                raise ValueError("Invalid anomaly streak")
            restored[engine] = {"cycle": cycle, "anomaly_streak": streak,
                                "last_severity": value["last_severity"]}
        self.state = restored
