import numpy as np
from scipy.linalg import expm
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit.library import StatePreparation
from qiskit.primitives import StatevectorSampler
from qiskit_algorithms import IterativeAmplitudeEstimation, EstimationProblem

# Table 2 compound Poisson rates (per year) from the ADB brief
LAM_KG = np.array([0.016147, 0.005498, 0.006215, 0.011743], dtype=float)
RATE_KG = 0.039604
LAM_TJ = np.array([0.022711, 0.004020, 0.002915, 0.010395], dtype=float)
RATE_TJ = 0.040041


def annual_eq_dist(m: float = 1.0) -> np.ndarray:
    c = m * 0.5 * (0.075 * RATE_KG + 0.074 * RATE_TJ)
    w1, w2 = LAM_KG / RATE_KG, LAM_TJ / RATE_TJ
    G = np.zeros((25, 25), dtype=float)
    r1_only, r2_only = max(RATE_KG - c, 0.0), max(RATE_TJ - c, 0.0)

    for a in range(5):
        for b in range(5):
            u = 5 * a + b
            outflow = 0.0
            for k in range(1, 5):
                r = r1_only * w1[k - 1]
                v = 5 * min(a + k, 4) + b
                if v != u:
                    G[u, v] += r
                outflow += r
            for j in range(1, 5):
                r = r2_only * w2[j - 1]
                v = 5 * a + min(b + j, 4)
                if v != u:
                    G[u, v] += r
                outflow += r
            for k in range(1, 5):
                for j in range(1, 5):
                    r = c * w1[k - 1] * w2[j - 1]
                    v = 5 * min(a + k, 4) + min(b + j, 4)
                    if v != u:
                        G[u, v] += r
                    outflow += r
            G[u, u] = -outflow

    return expm(G)[0, :].reshape(5, 5)


def annual_rain_dist(rain_mult: float = 1.0, shared_share: float = 0.25) -> np.ndarray:
    q = 0.02
    mu_base = -np.log(1.0 - q)
    mu1, mu2 = rain_mult * mu_base, rain_mult * mu_base
    cr = shared_share * min(mu1, mu2)
    p00 = np.exp(-(mu1 + mu2 - cr))
    p01 = np.exp(-mu1) - p00
    p10 = np.exp(-mu2) - p00
    p11 = max(1.0 - p00 - p10 - p01, 0.0)
    return np.array([[p00, p01], [p10, p11]], dtype=float)


def convolve_3yr_capped(P_ann: np.ndarray) -> np.ndarray:
    P_term = P_ann.copy()
    nonzero_ann = [(*idx, float(P_ann[idx])) for idx in np.ndindex(P_ann.shape) if P_ann[idx] > 0.0]
    for _ in range(2):
        P_next = np.zeros_like(P_term)
        for idx1 in np.ndindex(P_term.shape):
            p1 = float(P_term[idx1])
            if p1 == 0.0:
                continue
            a1, b1, r1_1, r2_1 = idx1
            for a2, b2, r1_2, r2_2, p2 in nonzero_ann:
                P_next[min(a1 + a2, 4), min(b1 + b2, 4), max(r1_1, r1_2), max(r2_1, r2_2)] += p1 * p2
        P_term = P_next
    return P_term


def build_iqae_circuit(probs_100: np.ndarray, good_indices: list[int]):
    """Encode 100 states into 7 data qubits (128 padded) and mark good states on 1 objective qubit."""
    n_data = 7  # 2^7 = 128 >= 100
    padded = np.zeros(2 ** n_data, dtype=float)
    padded[: len(probs_100)] = probs_100
    padded /= np.sum(padded)
    amplitudes = np.sqrt(padded)

    data_reg = QuantumRegister(n_data, "state")
    obj_reg = QuantumRegister(1, "obj")
    qc = QuantumCircuit(data_reg, obj_reg)

    # State preparation A on data qubits
    state_prep = StatePreparation(amplitudes)
    qc.append(state_prep, data_reg)

    # Oracle marking target basis states |idx> on objective qubit |1>
    for idx in good_indices:
        bits = format(idx, f"0{n_data}b")
        # Qiskit uses little-endian bit ordering: qubit q corresponds to bit from right
        zero_qubits = [data_reg[n_data - 1 - pos] for pos, bit in enumerate(bits) if bit == "0"]
        if zero_qubits:
            qc.x(zero_qubits)
        qc.mcx(list(data_reg), obj_reg[0])
        if zero_qubits:
            qc.x(zero_qubits)

    return qc, obj_reg[0]


def main():
    P_eq = annual_eq_dist(m=1.0)
    P_rain = annual_rain_dist(rain_mult=1.0, shared_share=0.25)
    P_ann = P_eq[:, :, None, None] * P_rain[None, None, :, :]
    P_term = convolve_3yr_capped(P_ann)

    # Flatten 100 states in C-order: idx = 0..99
    flat_probs = P_term.ravel()
    a_idx, b_idx, r1_idx, r2_idx = np.indices((5, 5, 2, 2))
    L1 = 70e6 * (a_idx / 4.0) + 10e6 * r1_idx
    L2 = 70e6 * (b_idx / 4.0) + 10e6 * r2_idx
    L = (L1 + L2).ravel()

    # Target: Pr(L > $80m)
    good_mask = L > 80e6
    good_indices = np.where(good_mask)[0].tolist()
    exact_prob = float(np.sum(flat_probs[good_mask]))

    qc, obj_qubit = build_iqae_circuit(flat_probs, good_indices)
    sampler = StatevectorSampler()

    problem = EstimationProblem(
        state_preparation=qc,
        objective_qubits=[qc.find_bit(obj_qubit).index],
    )
    iqae = IterativeAmplitudeEstimation(
        epsilon_target=0.005,  # target half-width error
        alpha=0.05,          # 95% confidence level
        sampler=sampler,
    )
    result = iqae.estimate(problem)

    print(f"Target: Pr(L > $80m)")
    print(f"Exact probability : {exact_prob:.6f} ({exact_prob*100:.3f}%)")
    print(f"IQAE estimate     : {result.estimation:.6f} ({result.estimation*100:.3f}%)")
    print(f"Oracle calls      : {result.num_oracle_queries}")
    print(f"Circuit qubits    : {qc.num_qubits} | Decomposed depth: {qc.decompose().depth()}")


if __name__ == "__main__":
    main()