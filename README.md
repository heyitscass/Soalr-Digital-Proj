# Solar Digital Twin — Predictive Maintenance Agentic AI

## About This Project

This project develops a **generalizable predictive-maintenance agentic AI architecture** for forced-outage prediction and diagnosis in industrial equipment. Traditional monitoring for large-scale infrastructure like solar farms is manual, reactive, and expensive — faults are typically only caught once losses have already occurred.

We're building a system that can autonomously diagnose faults by grounding a small, edge-deployable AI model in structured domain knowledge (equipment specs, physics equations, fault signatures, maintenance history) — enabling accurate, real-time diagnosis without dependency on cloud infrastructure.

**Solar panel monitoring is our first use case and testbed.** The architecture is being designed from the ground up to generalize beyond solar to other equipment domains (e.g. boilers, turbines) once validated.

See [`docs/architecture.md`](docs/architecture.md) for the full system design.

---

## Repo Structure

- **`docs/`** — architecture documentation, meeting notes, and reference material (papers, proposals, datasheets used as sources)
- **`knowledge_base/`** — the raw, verified domain knowledge base (equipment specs, fault data)
- **`knowledge_graph/`** — the structured graph representation of the KB, and the scripts that build it
- **`rag_pipeline/`** — the retrieval layer connecting the knowledge graph to the edge model
- **`edge_deployment/`** — export, quantization, and runtime code for deploying the fine-tuned model on edge hardware
- **`omniverse/`** — 3D visualization/simulation assets and scripts for the digital twin

---

## Project Timeline & Checklist

Status is tracked per phase below. Update as work completes so the whole team stays aligned on where the project stands.

### Phase 1 — Knowledge Base
- [ ] Build initial KB covering core solar panel technologies (TOPCon, HJT, PERC, IBC, CdTe, Bifacial, Perovskite Tandem, thin-film)
- [ ] Finalize reference module for physics-model benchmarking
- [ ] Cross-check every KB entry against verified manufacturer datasheets
- [ ] Resolve flagged data discrepancies
- [ ] Lock KB schema ahead of KG conversion

### Phase 2 — Knowledge Graph
- [ ] Set up Neo4j instance
- [ ] Convert validated KB entries into KG triples
- [ ] Load and validate graph structure with test queries

### Phase 3 — RAG Pipeline
- [ ] Design retrieval layer architecture
- [ ] Implement embedding + retrieval approach
- [ ] Validate retrieval accuracy against real diagnostic queries
- [ ] Connect retrieval output to edge model input format

### Phase 4 — Edge Model & Deployment
- [ ] Select and fine-tune edge model (Qwen-3B-VL / CLIP / Whisper candidates)
- [ ] Quantize and export for target hardware
- [ ] Deploy and benchmark on-device

### Phase 5 — Field Testing
- [ ] Validate diagnostic accuracy against real and simulated faults on the solar testbed
- [ ] Document results and performance benchmarks

### Phase 6 — Generalization
- [ ] Identify and scope second equipment domain
- [ ] Extend KB/KG schema to be domain-agnostic
- [ ] Validate pipeline transfer to the new domain

### Ongoing
- [ ] Keep `docs/architecture.md` in sync with actual design decisions
- [ ] Log meeting notes under `docs/meeting-notes/` after each team/advisor sync

---

## Meeting Notes

All meeting notes are logged under `docs/meeting-notes/`, one file per date.
