"""FedDMS: Federated Distributed Memory Stewardship (built on GenReplayServer).

Every mechanism is one config switch. With all of them off this server is the A01
baseline exactly (tests/test_feddms_methods.py::test_feddms_all_off_equals_a01).

  feddms_assignment     none | uniform (A2-U) | random (A2-R) | conflict (A2-C)
  feddms_projection     none | margin (M) | kl (K)
  feddms_personalized_sync   false | true    (client k receives W_g + delta_k)
  feddms_replay         uniform | partitioned  (assignment-proportional matched replay)
  feddms_transfer       uploads | steward      (C1 teachers)
"""

from flcore.servers.server_genreplay import GenReplayServer

SWITCHES = {
    "feddms_assignment": ("none", "uniform", "random", "conflict"),
    "feddms_projection": ("none", "margin", "kl"),
    "feddms_personalized_sync": (False, True),
    "feddms_replay": ("uniform", "partitioned"),
    "feddms_transfer": ("uploads", "steward"),
}
OFF = {name: values[0] for name, values in SWITCHES.items()}


class FedDMSServer(GenReplayServer):
    def __init__(self, args, times):
        self.feddms = {name: getattr(args, name, OFF[name]) for name in SWITCHES}
        for name, value in self.feddms.items():
            if value not in SWITCHES[name]:
                raise ValueError(f"{name} must be one of {SWITCHES[name]}, got {value!r}")
        active = {k: v for k, v in self.feddms.items() if v != OFF[k]}
        if active:
            # shortcut: mechanisms land in Phase 6 (needs the Round-3 design); fail loudly until then.
            raise NotImplementedError(f"FedDMS mechanisms not implemented yet: {sorted(active)}")
        super().__init__(args, times)
