# Meeting Notes — August 13, 2026

**Project:** Solar Panel Digital Twin → Predictive Maintenance Agentic AI
**Attendees:** Shriya, Kavya

---

## Objective

Building an AI-backed digital twin system for solar panels to enable predictive analytics, intelligent operations, and failure detection. Core components: a knowledge base of solar panel properties + ML models deployed on edge devices to process data locally.

---

## Key Discussion Points

### Data Collection & Modeling
- Start with a centralized knowledge base (GitHub or Google Docs) covering datasheets and metrics for different solar panel types (mono-crystalline, thin-film, poly-crystalline).
- Begin with a Proof of Concept using a simple 60–100 cell mono-crystalline panel before scaling up.
- Modeling should go beyond basic diode equations — include full analog/digital circuitry, physical properties, and heat endurance.

### Edge AI & Machine Learning
- Core challenge: optimizing ML models (SLMs, CNNs, Transformers) to run efficiently on edge devices instead of relying on cloud compute.
- Need an intelligent agent capable of data processing, knowledge retrieval, and predictive maintenance directly on hardware.
- Next step: explore PyTorch tutorials and existing model architectures.

### Power Management Architecture
- Edge devices will be powered by the solar panels themselves — needs a robust battery management system.
- Must handle day/night cycles: edge devices run on battery at night, fall back to flash memory if battery is fully depleted.

### Hardware & Software Ecosystem

| Category | Technologies Discussed |
|---|---|
| Edge Hardware | Qualcomm Snapdragon QIDK, NVIDIA Jetson Orin Nano, Lenovo Mini PC, Raspberry Pi (smaller modules) |
| Cloud/On-Premise | On-premise workstation towers, secure localized cloud (not AWS/GCP) |
| ML Frameworks | PyTorch, CNNs, Transformers |
| Models | CLIP, Qwen (0.5B–4B params), LLaMA |

---

## Action Items

| Owner | Item | Status |
|---|---|---|
| Team | Set up a shared repository for solar panel data sheets, physics papers, and module metrics | — |
| Team | Reach out to Anuradha (Smart City Research Center) to access data from panels deployed on campus | — |
| Team | Begin hands-on practice with PyTorch, model optimization, edge deployment tutorials | — |
| Team | Map out the tiered system architecture (Edge → Intermediate Compute → Main Processor) | — |
| Pravya, Shriya, Saharsh, Shashank | Reply to email with bank account details for stipend/Turing access processing | — |

---

## Mentor Notes & Advice

Professor emphasized the importance of mental health and avoiding burnout during this 3–4 month project sprint. Team advised to sleep 7–8 hours a night, stop comparing progress to peers on social media, and focus solely on consistent, step-by-step learning.
