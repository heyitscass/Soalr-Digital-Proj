# Architecture

## Purpose

This project builds a **generalizable predictive-maintenance agentic AI architecture** for forced-outage prediction and diagnosis in industrial equipment. Solar panel monitoring is the first use case and testbed — the architecture is designed from the outset so that the same pipeline can extend to other equipment domains (e.g. boilers, turbines) wherever known governing physics equations exist.

The system is explicitly designed to run on **constrained edge hardware with no dependency on cloud-hosted models** — every architectural decision downstream is shaped by that constraint.

---

## 1. General Architecture: The Predictive-Maintenance Pipeline

This is the domain-agnostic backbone that will eventually generalize beyond solar:

```
Knowledge Base (KB) / Knowledge Graph (KG)
        │   Structured domain knowledge: equipment specs, fault types,
        │   maintenance logs, governing physics equations, reference papers
        ▼
   RAG Retrieval Layer
        │   Retrieves relevant KB/KG context for a given diagnostic query
        ▼
Fine-Tuned Small Multimodal Edge Model
        │   Grounded by retrieved context, reasons about the fault
        ▼
   Edge Deployment
        │   Runs locally on-device, no cloud-model dependency
        ▼
   Field Test
        │   Validated against a real physical system (solar farm, first)
```

- **KB** = the raw, verified source-of-truth content (datasheets, fault logs, physics references).
- **KG** = a structured graph representation of that content (typed entities and relationships), enabling the RAG layer to retrieve precisely rather than search unstructured text.
- **RAG** grounds the edge model in real domain knowledge instead of relying on the model's own parametric knowledge — critical for a small model that must stay accurate despite its size.
- **Edge model** is intentionally small and fine-tuned (not a general-purpose cloud LLM), so it can run on-device, near-real-time, without network dependency.

---

## 2. Solar Testbed Architecture: Self-Sensing Digital Twin

Within the solar use case, the system is a **two-tier architecture**: a self-powered node on every panel, and a cloud twin coordinating the farm.

```
┌─────────────────────────────────────────────┐
│              CLOUD TWIN TIER                 │
│  Remote servers, unlimited compute           │
│  Runs full-fidelity farm-wide simulations    │
│  Trains and updates the master elastic net   │
└───────────────────┬───────────────────────────┘
                     │ pushes optimized parameters down
                     ▼
┌─────────────────────────────────────────────┐
│           SELF-POWERED PANEL NODE            │
│  Tiny chip mounted on each panel's rail      │
│  Self-powered by its own thin-film strip     │
│  Runs the local compressed digital twin      │
│  Whispers to neighboring panel nodes         │
└─────────────────────────────────────────────┘
```

### Panel Node — Local Workflow

Each node runs a tightly linked six-stage loop:

1. **Self-Sensing I-V Curve Tracing** — the panel itself is the sensor. The node sweeps the panel's Current-Voltage curve directly, with no external pyranometer or temperature probe needed.
2. **Physics-Informed Digital Twin (PINN)** — the measured I-V curve is compared against the single-diode circuit equation's expected output. Deviations reveal specific fault signatures (e.g. a flat downward shift = soiling; jagged steps = cracking or bypass diode failure).
3. **Weather Predictor (WCMA)** — a lightweight moving-average filter estimates near-term energy harvest by comparing real-time current against a historical clear-sky baseline, without running a heavy forecasting model.
4. **Local Job Scheduler** — the node's resource manager. Uses the WCMA forecast to plan tasks (diagnostics, data storage, comms) so the node stays energy-neutral (harvested ≥ consumed).
5. **Once-For-All (OFA) Elastic Brain** — a single trained "Supernet" containing many nested sub-networks. The scheduler shrinks or grows the active sub-network on the fly based on available power, without retraining.
6. **Intermittent Computing (FRAM)** — when power drops below a safe threshold (storms, night), the node freezes execution, writes state to non-volatile FRAM, and resumes in under a millisecond once power returns — no slow reboot.

### Distributed Coordination — GNN String Consensus

Adjacent panel nodes "whisper" readings to each other over a lightweight graph-based protocol. If several neighboring nodes see a matching drop in output, it's classified as a passing cloud and filtered locally. If only one node's curve drops while neighbors stay stable, it's flagged as a genuine localized fault and escalated to the Cloud Twin — this keeps false alarms and wireless communication overhead low.

---

## 3. Where the Two Layers Meet

The solar-specific PINN/OFA/GNN system above is the **field-testable instance** of the general predictive-maintenance pipeline:

| General Pipeline Layer | Solar Testbed Equivalent |
|---|---|
| Knowledge Base / Knowledge Graph | Panel specs, single-diode physics parameters, fault signatures, degradation data |
| RAG Retrieval | Retrieval grounding the PINN's expected-output baseline and fault classification |
| Fine-tuned edge model | The compressed OFA sub-network running on the panel node |
| Edge deployment | The self-powered panel node hardware |
| Field test | Real panel deployment with simulated and real faults |

Validating this mapping on solar is what proves the pipeline is generalizable — once it holds end-to-end here, the same KB/KG/RAG/edge structure should transfer to a second equipment domain with a different physics model in place of the single-diode equation.

---

## 4. Visualization Layer (NVIDIA Omniverse)

Omniverse (via `kit-app-template` / USD Composer) is used to build a 3D visual representation of the panel array and bind live telemetry to it, so faults and state changes can be observed spatially rather than only through raw data. It runs on the Ada HPC cluster; display is via X11 forwarding over SSH (Omniverse's native WebRTC streaming path is blocked by cluster network policy).

---

## 5. Infrastructure

- **Compute:** IIIT Ada HPC cluster, SLURM-managed, RTX 2080 Ti nodes.
- **Storage:** home directory for code/small files; `/share1` for large artifacts (model weights, USD scenes, datasets).
- **Graph DB:** Neo4j, hosting the Knowledge Graph and (planned) vector retrieval index.
- **Edge targets:** small multimodal models (e.g. Qwen-3B-VL, CLIP, Whisper-family) selected specifically for on-device inference feasibility.
