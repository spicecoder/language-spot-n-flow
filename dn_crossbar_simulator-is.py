"""
Intention Space (SDK 0.6.10 Model) -> Analog Memristor Crossbar Runtime Simulator
==================================================================================
Maps the exact declarative Intention Space architecture onto a hybrid analog-digital
neuromorphic crossbar system:

  1. Signal (S1 / S2): Carries one declared `Intention` + a set of `Pulses`.
  2. Pulse: Identifiable observation `Phrase` + Trivalent state (`TV`: YES, NO, UNKNOWN)
     + `Response` array.
  3. Analog Memristor Crossbar = CPUX Shared Field (`FIS` + `FPS`) & `IC synctest`:
     - Trivalent `TV` maps directly to physical differential read voltages:
         YES     -> +V_read (+0.25 V)
         NO      -> -V_read (-0.25 V)
         UNKNOWN ->  0.00 V (high-impedance / zero current flow)
     - `IC synctest` predicates compile into pre-latched memristor conductance columns
       (`Spot [Grab]`).
     - Ohm's Law (I = V * G) & Kirchhoff's Current Law pool currents (`Flow`) down
       each IC column simultaneously.
     - Crossing the IC readiness threshold triggers a `Stop [Reset]` claim pulse that
       wakes the native black-box Design Node (`DN`).
  4. Design Node (`DN`): Remains a bounded, native black-box actor that absorbs S1,
     performs its atomic work, and emits designated S2 back to FieldBoard.

Author: IntentixLab / Pronab Pal
"""

import json
import numpy as np


# ==============================================================================
# 1. DECLARATIVE ARCHITECTURE (intention-space.json SUBSET - COMMERCE SCENARIO)
# ==============================================================================
INTENTION_SPACE_JSON = {
    "cpux_id": "CPUX_CRM",
    "intentions": [
        "I_StartCustomer",
        "I_RecommendProducts"
    ],
    "pulses": [
        "customer_id",
        "customer_profile",
        "stock_assessed",
        "order_submitted"
    ],
    "intention_containers": [
        {
            "ic_id": "IC_CRMStart",
            "dn_id": "DN_CRMStart",
            "requires_intention": "I_StartCustomer",
            # synctest predicates: +1.0 = requires YES, -1.0 = requires NO, 0.0 = don't care
            "synctest_pulses": {
                "customer_id": 1.0,
                "customer_profile": 0.0,
                "stock_assessed": 0.0,
                "order_submitted": 0.0
            },
            # Number of required matching predicates that must be satisfied to claim DN
            "required_matches": 2,  # (1 Intention + 1 Pulse = 2 active predicates)
            "emits_s2_intention": "I_CustomerContextReady"
        },
        {
            "ic_id": "IC_CRMRecommend",
            "dn_id": "DN_CRMRecommend",
            "requires_intention": "I_RecommendProducts",
            "synctest_pulses": {
                "customer_id": 1.0,
                "customer_profile": 1.0,
                "stock_assessed": 1.0,
                "order_submitted": -1.0  # Must NOT already be submitted (TV == NO)
            },
            "required_matches": 5,  # (1 Intention + 4 Pulse predicates)
            "emits_s2_intention": "I_RecommendationsReady"
        }
    ]
}


# ==============================================================================
# 2. TRIVALENT SIGNAL & PULSE DATA STRUCTURES
# ==============================================================================
TV_TO_VOLTAGE = {
    "YES": +0.25,      # Excitatory analog voltage (+V_read)
    "NO": -0.25,       # Inhibitory analog voltage (-V_read)
    "UNKNOWN": 0.0     # Zero potential (no current flows; leaves synctest suspended)
}


def make_pulse(phrase, tv="UNKNOWN", response=None):
    assert tv in TV_TO_VOLTAGE, f"Invalid TV state: {tv}"
    return {
        "phrase": phrase,
        "tv": tv,
        "response": response if response is not None else []
    }


def make_signal(signal_id, intention, pulses):
    return {
        "signal_id": signal_id,
        "intention": intention,
        "pulses": pulses
    }


# ==============================================================================
# 3. COMPILER: intention-space.json -> MEMRISTOR CROSSBAR CONDUCTANCE MATRIX
# ==============================================================================
class IntentionSpaceCrossbarCompiler:
    def __init__(self, g_min_uS=5.0, g_max_uS=100.0, bit_precision=4):
        self.g_min = g_min_uS
        self.g_max = g_max_uS
        self.levels = (2 ** bit_precision) - 1

    def _quantize(self, g_ideal):
        norm = np.clip((g_ideal - self.g_min) / (self.g_max - self.g_min), 0.0, 1.0)
        return self.g_min + (np.round(norm * self.levels) / self.levels) * (self.g_max - self.g_min)

    def compile_cpux(self, arch_json):
        """
        Compiles FIS (Intentions) + FPS (Pulses) rows against IC synctest columns.
        Each IC column latches its required predicates as physical conductance states.
        """
        intentions = arch_json["intentions"]
        pulses = arch_json["pulses"]
        ics = arch_json["intention_containers"]

        row_labels = [f"FIS:{i}" for i in intentions] + [f"FPS:{p}" for p in pulses]
        num_rows = len(row_labels)
        num_cols = len(ics)

        w_matrix = np.zeros((num_rows, num_cols), dtype=float)
        thresholds_uA = np.zeros(num_cols, dtype=float)

        v_read = TV_TO_VOLTAGE["YES"]  # 0.25 V
        # Current generated by a single fully matched predicate (YES * G_max - YES * G_min)
        unit_match_current_uA = v_read * (self.g_max - self.g_min)

        for col_idx, ic in enumerate(ics):
            # Map FIS Intention row
            for r_idx, intent_name in enumerate(intentions):
                if ic["requires_intention"] == intent_name:
                    w_matrix[r_idx, col_idx] = 1.0

            # Map FPS Pulse rows
            offset = len(intentions)
            for p_idx, pulse_name in enumerate(pulses):
                w_matrix[offset + p_idx, col_idx] = ic["synctest_pulses"].get(pulse_name, 0.0)

            # Set Stop/Reset readiness threshold at 88% of full predicate match current
            # (provides clean noise margin against analog filament drift)
            thresholds_uA[col_idx] = (ic["required_matches"] - 0.35) * unit_match_current_uA

        g_pos = self._quantize(np.where(w_matrix > 0, self.g_max, self.g_min))
        g_neg = self._quantize(np.where(w_matrix < 0, self.g_max, self.g_min))

        return {
            "cpux_id": arch_json["cpux_id"],
            "intentions": intentions,
            "pulses": pulses,
            "row_labels": row_labels,
            "ics": ics,
            "g_pos_uS": g_pos,
            "g_neg_uS": g_neg,
            "thresholds_uA": thresholds_uA
        }


# ==============================================================================
# 4. BLACK-BOX DESIGN NODES (NATIVE COMPUTE ACTORS)
# ==============================================================================
def dn_crm_start(s1_signal, fps_state):
    """Black-box DN_CRMStart: absorbs S_StartCustomer, emits S_CustomerContext."""
    cust_resp = fps_state["customer_id"]["response"]
    cust_id = cust_resp[0] if cust_resp else "UNKNOWN_CUST"
    return make_signal(
        signal_id="S_CustomerContext",
        intention="I_CustomerContextReady",
        pulses=[
            make_pulse("customer_id", "YES", [cust_id]),
            make_pulse("customer_profile", "YES", ["Harbour Cafe", "Tier-Gold"])
        ]
    )


def dn_crm_recommend(s1_signal, fps_state):
    """Black-box DN_CRMRecommend: absorbs context + stock, emits recommendations."""
    profile = fps_state["customer_profile"]["response"]
    stock = fps_state["stock_assessed"]["response"]
    return make_signal(
        signal_id="S_Recommendations",
        intention="I_RecommendationsReady",
        pulses=[
            make_pulse("recommendations", "YES", [f"Match({profile[0]} -> {stock[0]})"])
        ]
    )


DN_REGISTRY = {
    "DN_CRMStart": dn_crm_start,
    "DN_CRMRecommend": dn_crm_recommend
}


# ==============================================================================
# 5. HYBRID CPUX RUNTIME (ANALOG FIELD + DIGITAL BLACK-BOX DNs)
# ==============================================================================
class HybridCPUXRuntime:
    def __init__(self, compiled_tile, noise_std_pct=0.05):
        self.tile = compiled_tile
        self.noise_std_pct = noise_std_pct
        self.rng = np.random.default_rng(seed=7)

        # CPUX Shared Field State: FIS (purposes) and FPS (observations + Response arrays)
        self.fis = {name: "UNKNOWN" for name in compiled_tile["intentions"]}
        self.fps = {name: make_pulse(name, "UNKNOWN", []) for name in compiled_tile["pulses"]}

    def admit_signal(self, signal):
        """FieldBoard admits a complete Signal into CPUX Field (separating FIS & FPS)."""
        intent = signal["intention"]
        if intent in self.fis:
            self.fis[intent] = "YES"

        for p in signal["pulses"]:
            phrase = p["phrase"]
            if phrase in self.fps:
                self.fps[phrase] = p

    def evaluate_analog_synctest(self):
        """
        Converts current FIS + FPS trivalent states into analog voltages,
        flows current through the memristor crossbar, and checks IC readiness thresholds.
        """
        v_fis = [TV_TO_VOLTAGE[self.fis[name]] for name in self.tile["intentions"]]
        v_fps = [TV_TO_VOLTAGE[self.fps[name]["tv"]] for name in self.tile["pulses"]]
        v_in = np.array(v_fis + v_fps, dtype=float)

        g_pos = self.tile["g_pos_uS"]
        g_neg = self.tile["g_neg_uS"]

        # Simulate cycle-to-cycle analog filament noise
        span = 95.0
        g_pos_noisy = np.clip(g_pos + self.rng.normal(0, self.noise_std_pct * span, g_pos.shape), 1.0, 120.0)
        g_neg_noisy = np.clip(g_neg + self.rng.normal(0, self.noise_std_pct * span, g_neg.shape), 1.0, 120.0)

        # Ohm's Law + Kirchhoff's Current Law
        i_net_uA = (v_in @ g_pos_noisy) - (v_in @ g_neg_noisy)

        claims = []
        for idx, ic in enumerate(self.tile["ics"]):
            current = float(i_net_uA[idx])
            thresh = float(self.tile["thresholds_uA"][idx])
            ready = current >= thresh
            claims.append({
                "ic_id": ic["ic_id"],
                "dn_id": ic["dn_id"],
                "pooled_current_uA": round(current, 2),
                "threshold_uA": round(thresh, 2),
                "ready": ready
            })
        return v_in, claims

    def step_fieldboard_cycle(self, incoming_signal):
        print(f"\n>>> FieldBoard Admits Signal: {incoming_signal['signal_id']} (Intention={incoming_signal['intention']})")
        for p in incoming_signal["pulses"]:
            print(f"    Pulse: {p['phrase']} | TV={p['tv']} | Response={p['response']}")

        self.admit_signal(incoming_signal)
        v_in, claims = self.evaluate_analog_synctest()

        print(f"  [Analog Field Voltages (V)]: {dict(zip(self.tile['row_labels'], v_in))}")
        for c in claims:
            status = "CLAIMED -> WAKE DN (Stop/Reset Discharge)" if c["ready"] else "SUSPENDED (Below Threshold)"
            print(f"  [IC synctest: {c['ic_id']}] I_pool={c['pooled_current_uA']:6.2f} uA / Thresh={c['threshold_uA']:6.2f} uA -> {status}")

            if c["ready"]:
                # Invoke native black-box DN
                dn_fn = DN_REGISTRY[c["dn_id"]]
                s2 = dn_fn(incoming_signal, self.fps)
                # Clear claimed FIS intention (Stop/Reset after participation)
                for ic_def in self.tile["ics"]:
                    if ic_def["ic_id"] == c["ic_id"]:
                        self.fis[ic_def["requires_intention"]] = "UNKNOWN"
                print(f"  <<< Black-Box {c['dn_id']} Emits Designated S2: {s2['signal_id']} -> Pulses={s2['pulses']}")
                return s2
        return None


# ==============================================================================
# 6. RUN END-TO-END INTENTION SPACE CROSSBAR SIMULATION
# ==============================================================================
if __name__ == "__main__":
    print("=" * 82)
    print("INTENTION SPACE SDK 0.6.10 -> HYBRID ANALOG MEMRISTOR CROSSBAR RUNTIME")
    print("=" * 82)

    compiler = IntentionSpaceCrossbarCompiler(bit_precision=4)
    compiled_cpux = compiler.compile_cpux(INTENTION_SPACE_JSON)
    runtime = HybridCPUXRuntime(compiled_cpux, noise_std_pct=0.05)

    # Step 1: First Contact Signal arrives (S_StartCustomer)
    s1_start = make_signal(
        signal_id="S_StartCustomer",
        intention="I_StartCustomer",
        pulses=[make_pulse("customer_id", "YES", ["CUST-101"])]
    )
    s2_context = runtime.step_fieldboard_cycle(s1_start)
    if s2_context:
        runtime.admit_signal(s2_context)

    # Step 2: Recommend requested BEFORE stock is assessed (stock_assessed is still UNKNOWN = 0V)
    s1_premature = make_signal(
        signal_id="S_RequestRec_Early",
        intention="I_RecommendProducts",
        pulses=[make_pulse("order_submitted", "NO", [])]
    )
    runtime.step_fieldboard_cycle(s1_premature)

    # Step 3: Inventory returns S_StockAssessed (TV=YES, Response=["SKU-COFFEE"]) -> IC_CRMRecommend fires!
    s1_stock_ready = make_signal(
        signal_id="S_StockAssessed",
        intention="I_RecommendProducts",
        pulses=[
            make_pulse("stock_assessed", "YES", ["SKU-COFFEE"]),
            make_pulse("order_submitted", "NO", [])
        ]
    )
    runtime.step_fieldboard_cycle(s1_stock_ready)
