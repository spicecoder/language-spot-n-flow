"""
Intention Space -> Analog Memristor Crossbar Simulator (DN-to-Crossbar Compiler)
===============================================================================
Demonstrates how pre-calculated digital Design/Data Nodes (DNs) compile into
physical memristor conductance states (Spot [Grab]), propagate live voltage signals
via Ohm's & Kirchhoff's Laws (Flow), and clear at threshold discharges (Stop [Reset]).

Tests resilience against real-world analog hardware imperfections:
  1. Conductance Quantization (e.g., 4-bit / 16 discrete oxide filament states)
  2. Cycle-to-Cycle & Device-to-Device Conductance Noise (Gaussian drift)
  3. Sneak-Path / Parasitic Wire Leakage

Author: IntentixLab / Pronab Pal
"""

import json
import numpy as np


# ==============================================================================
# 1. DIGITAL STAGE: PRE-CALCULATED INTENTION SPACE DNs (IMMUTABLE INVARIANTS)
# ==============================================================================
SAMPLE_INTENTION_SPACE_SPEC = {
    "pulse_id": "PULSE-01-HAZARD-ASSESSMENT",
    "description": "Evaluates environmental obstacle trajectory and triggers action.",
    "input_channels": ["mass_density", "overhead_tension", "wind_gust"],
    "output_intentions": [
        "SAFE_PASSAGE",       # Intention 0: Maintain baseline scan
        "ALERT_HOLD",         # Intention 1: Pause and track trajectory
        "EVASIVE_DISCHARGE"   # Intention 2: Immediate avoidance action
    ],
    # Pre-calculated digital DN coupling weights (Rows = Input Channels, Cols = Intentions)
    # Positive weights excite an intention; negative weights inhibit via differential pairs.
    "precalculated_dn_matrix": [
        [ 0.15,  0.65,  0.80],   # DN-1: mass_density ("a heavy branch")
        [-0.20,  0.75,  0.60],   # DN-2: overhead_tension ("hangs over the path")
        [-0.85,  0.25,  0.95]    # DN-3: wind_gust ("the wind blows hard")
    ],
    "stop_reset_threshold_uA": 45.0  # Threshold current (microamps) that triggers Stop/Reset
}


# ==============================================================================
# 2. COMPILER STAGE: TRANSLATE DIGITAL DNs -> PHYSICAL MEMRISTOR CONDUCTANCES
# ==============================================================================
class MemristorCrossbarCompiler:
    def __init__(
        self,
        g_min_uS=5.0,       # Minimum conductance (microsiemens) - High Resistance State (HRS)
        g_max_uS=100.0,     # Maximum conductance (microsiemens) - Low Resistance State (LRS)
        bit_precision=4,    # 4-bit = 16 discrete conductance levels (typical HfO2 RRAM)
        v_read_max=0.25     # Max read voltage (Volts) kept low to prevent accidental rewrite
    ):
        self.g_min = g_min_uS
        self.g_max = g_max_uS
        self.bit_precision = bit_precision
        self.num_levels = (2 ** bit_precision) - 1
        self.v_read_max = v_read_max

    def quantize_conductance(self, g_ideal):
        """Snaps ideal continuous conductance onto discrete hardware filament levels."""
        norm = np.clip((g_ideal - self.g_min) / (self.g_max - self.g_min), 0.0, 1.0)
        step = np.round(norm * self.num_levels) / self.num_levels
        return self.g_min + step * (self.g_max - self.g_min)

    def compile_dns(self, dn_weights):
        """
        Uses a Differential Memristor Pair (G_pos - G_neg) per DN synapse so both
        excitatory (+) and inhibitory (-) cognitive vectors map to physical positive conductance.
        """
        w = np.array(dn_weights, dtype=float)
        w_abs_max = np.max(np.abs(w))
        w_norm = w / (w_abs_max if w_abs_max > 0 else 1.0)

        g_span = self.g_max - self.g_min
        g_pos_ideal = np.where(w_norm > 0, self.g_min + w_norm * g_span, self.g_min)
        g_neg_ideal = np.where(w_norm < 0, self.g_min + np.abs(w_norm) * g_span, self.g_min)

        g_pos_quant = self.quantize_conductance(g_pos_ideal)
        g_neg_quant = self.quantize_conductance(g_neg_ideal)

        return {
            "w_abs_max": w_abs_max,
            "g_pos_quant_uS": g_pos_quant,
            "g_neg_quant_uS": g_neg_quant,
            "g_effective_uS": g_pos_quant - g_neg_quant,
        }


# ==============================================================================
# 3. ANALOG RUNTIME: OHM'S LAW (FLOW) & KIRCHHOFF SUMMATION + STOP DISCHARGE
# ==============================================================================
class AnalogCrossbarChip:
    def __init__(self, compiled_netlist, v_read_max=0.25, noise_std_pct=0.08, sneak_leakage=0.015):
        self.netlist = compiled_netlist
        self.v_read_max = v_read_max
        self.noise_std_pct = noise_std_pct      # e.g., 8% analog filament conductance drift
        self.sneak_leakage = sneak_leakage      # 1.5% parasitic crossbar leakage
        self.rng = np.random.default_rng(seed=42)

    def run_pulse(self, input_signals, threshold_uA=45.0):
        """
        Executes a live perceptive pulse:
          - Inputs convert to continuous analog voltages (V)
          - Current flows through latched memristors via Ohm's Law (I = V * G)
          - Output wires sum currents via Kirchhoff's Law
          - Diffusive threshold comparator triggers Stop [Reset] once energy resolves
        """
        x = np.clip(np.array(input_signals, dtype=float), 0.0, 1.0)
        v_in = x * self.v_read_max  # Analog DAC voltage vector (Volts)

        # Inject physical analog noise onto programmed conductances
        g_pos = self.netlist["g_pos_quant_uS"]
        g_neg = self.netlist["g_neg_quant_uS"]

        noise_pos = self.rng.normal(0.0, self.noise_std_pct * (np.max(g_pos) - np.min(g_pos) + 1e-6), g_pos.shape)
        noise_neg = self.rng.normal(0.0, self.noise_std_pct * (np.max(g_neg) - np.min(g_neg) + 1e-6), g_neg.shape)

        g_pos_noisy = np.clip(g_pos + noise_pos, 1.0, 150.0)
        g_neg_noisy = np.clip(g_neg + noise_neg, 1.0, 150.0)

        # Ohm's Law + Kirchhoff's Current Law (I in microamps = V * uS)
        i_pos_uA = v_in @ g_pos_noisy
        i_neg_uA = v_in @ g_neg_noisy

        # Add minor parasitic sneak-path current across columns
        sneak_uA = self.sneak_leakage * np.sum(v_in) * np.mean(g_pos_noisy)
        i_net_uA = (i_pos_uA - i_neg_uA) + sneak_uA

        winner_idx = int(np.argmax(i_net_uA))
        peak_current = float(i_net_uA[winner_idx])
        stop_reset_triggered = peak_current >= threshold_uA

        return {
            "input_voltages_V": np.round(v_in, 4).tolist(),
            "pooled_currents_uA": np.round(i_net_uA, 2).tolist(),
            "winner_idx": winner_idx,
            "stop_reset_triggered": stop_reset_triggered,
        }


# ==============================================================================
# 4. BENCHMARK EXPERIMENT: DIGITAL REFERENCE VS. NOISY ANALOG CROSSBAR
# ==============================================================================
def run_experiment():
    spec = SAMPLE_INTENTION_SPACE_SPEC
    digital_weights = np.array(spec["precalculated_dn_matrix"])
    intentions = spec["output_intentions"]

    print("=" * 76)
    print(f"INTENTION SPACE -> ANALOG MEMRISTOR COMPILER BENCHMARK")
    print(f"Pulse ID: {spec['pulse_id']}")
    print("=" * 76)

    # Compile DNs into 4-bit quantized conductance states
    compiler = MemristorCrossbarCompiler(bit_precision=4, v_read_max=0.25)
    compiled = compiler.compile_dns(digital_weights)

    print("\n[1] SPOT [GRAB]: Pre-Calculated DNs -> Quantized Conductance Matrix (uS):")
    print(np.round(compiled["g_effective_uS"], 2))

    # Test scenarios representing different real-world sensory pulses
    test_scenarios = [
        ("Calm Breeze, Light Twig",       [0.10, 0.15, 0.05]),
        ("Heavy Branch, Still Air",       [0.85, 0.80, 0.10]),
        ("Heavy Branch + Sudden Wind",    [0.90, 0.85, 0.95]),
        ("Moderate Load + Moderate Gust", [0.55, 0.60, 0.55]),
    ]

    # Instantiate noisy analog chip (8% filament drift + 1.5% sneak path)
    chip = AnalogCrossbarChip(compiled, v_read_max=0.25, noise_std_pct=0.08, sneak_leakage=0.015)

    print("\n[2] FLOW & STOP [RESET]: Digital Ground Truth vs. Noisy 4-Bit Analog Chip:")
    print("-" * 76)

    digital_matches = 0
    for label, stimulus in test_scenarios:
        # Digital exact reference
        digital_scores = np.array(stimulus) @ digital_weights
        digital_winner = intentions[int(np.argmax(digital_scores))]

        # Analog physical current execution
        analog_out = chip.run_pulse(stimulus, threshold_uA=spec["stop_reset_threshold_uA"])
        analog_winner = intentions[analog_out["winner_idx"]]
        if analog_winner == digital_winner:
            digital_matches += 1

        print(f"Scenario : {label} | Input={stimulus}")
        print(f"  Digital Reference : {digital_winner} (scores={np.round(digital_scores, 3)})")
        print(f"  Analog Crossbar   : {analog_winner} (I_net={analog_out['pooled_currents_uA']} uA)")
        print(f"  Stop [Reset] Gate : {'DISCHARGED (Trajectory Resolved)' if analog_out['stop_reset_triggered'] else 'OPEN (Tracking)'}")
        print("-" * 76)

    # Monte Carlo Stress Test: 1,000 noisy analog runs across noise levels
    print("\n[3] MONTE CARLO RESILIENCE SWEEP (1,000 Runs per Noise Level):")
    for noise_pct in [0.02, 0.05, 0.10, 0.15, 0.20]:
        stress_chip = AnalogCrossbarChip(compiled, noise_std_pct=noise_pct)
        correct = 0
        total = 0
        for _, stimulus in test_scenarios:
            dig_win = int(np.argmax(np.array(stimulus) @ digital_weights))
            for _ in range(250):
                res = stress_chip.run_pulse(stimulus)
                if res["winner_idx"] == dig_win:
                    correct += 1
                total += 1
        accuracy = (correct / total) * 100.0
        print(f"  Filament Noise = {int(noise_pct*100):2d}% | Analog Resolution Accuracy = {accuracy:6.2f}%")


if __name__ == "__main__":
    run_experiment()
