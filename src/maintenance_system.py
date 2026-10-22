"""Single-threaded, in-memory observation transaction across the whole pipeline."""

from copy import deepcopy

from src.fleet_inference import FleetPredictor
from src.feature_engineering import StreamingFeatures
from src.triage_agent import TriageAgent
from src.work_orders import WorkOrderManager


class MaintenanceSystem:
    def __init__(self, rul_model_path, anomaly_model_path, *, triage_policy=None,
                 work_order_policy=None, clock=None):
        self.fleet = FleetPredictor(rul_model_path, anomaly_model_path)
        self.triage = TriageAgent(triage_policy)
        self.work_orders = WorkOrderManager(work_order_policy, clock)

    def process(self, row):
        """Commit all components or restore all, including order IDs and audit.

        Failed observations can be retried. Successfully consumed cycles are
        rejected as duplicates; callers should keep the returned result.
        """
        before = self.export_state()
        try:
            evidence = self.fleet.predict(row)
            decision = self.triage.evaluate(evidence)
            work_order = self.work_orders.handle(decision)
            return {"inference": evidence, "triage": decision, "work_order": work_order}
        except Exception:
            # Internal snapshots are trusted and known compatible. Restore directly
            # so even an injected failing public method cannot block recovery.
            self.fleet.import_state(before["fleet"])
            self.triage.state = {int(k): deepcopy(v) for k, v in before["triage"]["engines"].items()}
            self.work_orders.orders = deepcopy(before["work_orders"]["orders"])
            self.work_orders.next_id = before["work_orders"]["next_id"]
            self.work_orders.ledger_id = before["work_orders"]["ledger_id"]
            raise

    def reset(self, engine_id=None):
        """Reset observation/alert histories, preserving orders and their audit.

        A reset is a new telemetry segment, not an order closure. For a clean
        independent demonstration run, create a new MaintenanceSystem instance.
        """
        self.fleet.reset(engine_id)
        self.triage.reset(engine_id)

    def export_state(self):
        return {"version": 1, "fleet": self.fleet.export_state(),
                "triage": self.triage.export_state(),
                "work_orders": self.work_orders.export_state()}

    def import_state(self, snapshot):
        """Validate every component before mutating any live component."""
        if not isinstance(snapshot, dict) or snapshot.get("version") != 1:
            raise ValueError("Unsupported maintenance-system snapshot")
        # Temporary history containers share only immutable model identity/config.
        fleet_snapshot = snapshot.get("fleet")
        if (not isinstance(fleet_snapshot, dict) or fleet_snapshot.get("version") != 1
                or fleet_snapshot.get("models") != self.fleet.model_identity):
            raise ValueError("Fleet snapshot does not match the loaded model bundles")
        config = self.fleet.feature_config
        stream = StreamingFeatures(config["sensors"], config["window"], config["fill_age"])
        stream.import_state(fleet_snapshot.get("stream"))
        triage = TriageAgent(self.triage.policy)
        triage.import_state(snapshot.get("triage"))
        orders = WorkOrderManager(self.work_orders.policy, self.work_orders.clock)
        orders.import_state(snapshot.get("work_orders"))
        if set(stream.state) != set(triage.state):
            raise ValueError("Fleet and triage engine histories disagree")
        for engine, state in stream.state.items():
            if state["cycle"] != triage.state[engine]["cycle"]:
                raise ValueError("Fleet and triage cycles disagree")
        self.fleet.stream.state = stream.state
        self.triage.state = triage.state
        self.work_orders.orders, self.work_orders.next_id = orders.orders, orders.next_id
        self.work_orders.ledger_id = orders.ledger_id
