# ADB Quantum Innovation Challenge — Lightweight Phase 1 Prototype
**Team:** Selyado Quantum Risk (`Selyado Technologies`)  
**Solution:** IQAE Tail-Risk Estimation with Selyado Post-Quantum Provenance for Disaster Risk Financing  

---

## 1. Overview
This repository contains the Phase 1 lightweight prototype for the **ADB Quantum Innovation Challenge: Joint-Loss Modelling for Disaster Risk Financing**. It implements:
1. **`verify_adb_baseline_2.py`** — Exact discrete-state enumeration and classical Monte Carlo verification for the 2-country (Kyrgyz Republic & Tajikistan), 3-year capped catastrophe bond benchmark (`adb-base`).
2. **`iqae_prototype.py`** — A gate-based **Iterative Quantum Amplitude Estimation (IQAE)** prototype built in Qiskit (`qiskit` + `qiskit-algorithms`) that encodes the 100 capped 3-year joint states into 7 data qubits + 1 objective qubit (`8` logical qubits total) and estimates rare portfolio tail exceedance probabilities (`Pr(L > $80m)`).

*(Note: Selyado's post-quantum cryptographic provenance and audit wrapper is scoped strictly as an external verification layer in Phase 2 and is intentionally decoupled from the mathematical simulation scripts in Phase 1.)*

---

## 2. Repository Structure
```text
.
├── verify_adb_baseline_2.py   # Exact enumeration & classical Monte Carlo baseline verification
├── iqae_prototype.py          # Qiskit Iterative Quantum Amplitude Estimation (IQAE) prototype
├── requirements.txt           # Python package dependencies
└── README.md                  # Setup, execution, hardware details, sample outputs & AI disclosure
```

---

## 3. Environment Specifications & Dependencies
* **Python Version:** Python 3.11+ (tested on Python 3.13, Windows x64)
* **Core Dependencies (`requirements.txt`):**
  ```text
  numpy>=2.0.0
  scipy>=1.14.0
  qiskit>=2.0.0
  qiskit-algorithms>=0.4.0
  ```

---

## 4. Setup & Execution Instructions

### Step 1: Create and Activate a Virtual Environment
**Windows (Command Prompt / PowerShell):**
```bash
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 2: Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 3: Run the Classical Baseline Verification
```bash
python verify_adb_baseline_2.py
```

### Step 4: Run the Qiskit IQAE Prototype
```bash
python iqae_prototype.py
```

---

## 5. Hardware & Simulator Details
* **Execution Environment:** Local CPU execution (Windows 64-bit workstation)
* **Quantum Backend / Primitive:** `qiskit.primitives.StatevectorSampler` (exact noiseless statevector simulation) paired with `qiskit_algorithms.IterativeAmplitudeEstimation` (`epsilon_target=0.005`, `alpha=0.05`)
* **Circuit Architecture:**
  * `7` data qubits (`2^7 = 128` basis states encoding the `100` capped 3-year joint states, padded with `28` zero-amplitude states)
  * `1` objective qubit marked via multi-controlled X (`mcx`) gates for states satisfying `L > $80m`
  * `8` total logical qubits

---

## 6. Sample Results / Outputs
Running `python iqae_prototype.py` produces the following benchmark comparison on `adb-base`:

```text
Target: Pr(L > $80m)
Exact probability : 0.011812 (1.181%)
IQAE estimate     : 0.012177 (1.218%)
Oracle calls      : 4096
Circuit qubits    : 8 | Decomposed depth: 2036
```

* **Exact Probability (`Pr(L > $80m)`):** `0.011812` (`1.181%`)
* **IQAE Estimate:** `0.012177` (`1.218%`, absolute error `0.000365`)
* **Oracle Queries:** `4,096`
* **Logical Qubits / Decomposed Depth:** `8` qubits / `2,036` gates

---

## 7. Disclosure of AI Tools Used
In accordance with ADB Quantum Innovation Challenge guidelines:
* **AI Tool Used:** Google Gemini (Large Language Model)
* **Scope of Use:** Assisted with literature synthesis, Python/Qiskit boilerplate scaffolding, documentation formatting, and mathematical cross-checking during Phase 1.
* **Verification:** All mathematical equations, baseline scripts, and Qiskit IQAE simulations were independently executed, tested, and verified locally by the applicant (`Denis Ricamata Melchor, Selyado Technologies`).