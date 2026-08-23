# Reading List — Predictive Models & Panel Physics
### Solar Digital Twin / Predictive-Maintenance Agentic AI Project
*Compiled August 2026*

This list is split into two parts, matching the two work-streams: (1) predictive models for
the on-node ML stack (scheduling, energy forecasting, GNN whisper, weather prediction),
and (2) physics equations for the panel-agnostic PINN, organized by panel technology.

---

## Part 1 — Predictive Models (Scheduling / Forecasting / GNN Whisper)

### 1.1 Weather & Energy Forecasting (feeds the WCMA filter / energy budgeting)

1. Díaz-Bedoya, D., González-Rodríguez, M., Serrano-Guerrero, X., Clairand, J.-M. (2025).
   *Solar Irradiance Forecasting With Deep Learning and Ensemble Models: LSTM, Random
   Forest and Extra Trees With Multivariate Meteorological Data.* IET Smart Grid, 8, e70019.
   https://ietresearch.onlinelibrary.wiley.com/doi/10.1049/stg2.70019

2. *Neural Network-Based Solar Irradiance Forecast for Edge Computing Devices.* (2023).
   MDPI Information, 14(11), 617. — Lightweight RNN benchmarked on Raspberry Pi 4 and
   Raspberry Pi Zero 2W; directly relevant to node-tier compute constraints.
   https://doi.org/10.3390/info14110617

3. Kyi, S. et al. (2024). *IoT and Machine Learning Models for Multivariate Very
   Short-Term Time Series Solar Power Forecasting.* IET Wireless Sensor Systems.
   https://ietresearch.onlinelibrary.wiley.com/doi/full/10.1049/wss2.12088

4. *SolarTformer: A Transformer Based Deep Learning Approach for Short Term Solar Power
   Forecasting.* (2026). arXiv:2604.24306 — modern transformer baseline to benchmark
   WCMA against.
   https://arxiv.org/pdf/2604.24306

5. *Solar energy prediction in IoT system based optimized complex-valued spatio-temporal
   graph convolutional neural network.* (2024). ScienceDirect. — fuses forecasting and
   graph-based (whisper-like) node communication into one architecture.
   https://www.sciencedirect.com/science/article/abs/pii/S0950705124010347

6. Ansong, M., Huang, G., Nyang'onda, T.N., Musembi, R.J., Richards, B.S. (2025).
   *Very short-term solar irradiance forecasting based on open-source low-cost sky imager
   and hybrid deep-learning techniques.* Solar Energy, 294, 113516.

### 1.2 Job Scheduling / Energy-Neutral Operation (Local Job Scheduler + OFA shrink logic)

7. Basaklar, T., Tuncel, Y., Ogras, U.Y. (2022). *tinyMAN: Lightweight Energy Manager
   using Reinforcement Learning for Energy Harvesting Wearable IoT Devices.* arXiv:2202.09297.
   — closest existing analog to the project's scheduler; read first.
   https://arxiv.org/pdf/2202.09297

8. *Energy-aware dynamic programming scheduler for TinyML workloads on energy-harvesting
   CubeSat-IoT platforms: a comprehensive system modelling and performance analysis.*
   (2026). Discover Electronics (Springer Nature).
   https://link.springer.com/article/10.1007/s44291-026-00179-x

9. *Perpetual edge intelligence: adaptive hybrid energy harvesting and
   reinforcement-learning-based TinyML for autonomous IoT sensors.* (2026).
   Discover Electronics (Springer Nature).
   https://link.springer.com/article/10.1007/s44291-026-00186-y

10. Fraternali, F., Balaji, B., Gupta, R. (2018). *Scaling configuration of energy
    harvesting sensors with reinforcement learning.* Proceedings of the 6th International
    Workshop on Energy Harvesting & Energy-Neutral Sensing Systems, pp. 7–13. (ACM DL —
    foundational RL-for-energy-harvesting formulation, cited across this literature.)

### 1.3 Once-For-All / Elastic Sub-Networks + Intermittent Computing (OFA + FRAM tiers)

11. Cai, H., Gan, C., Wang, T., Zhang, Z., Han, S. (2020). *Once for All: Train One
    Network and Specialize it for Efficient Deployment.* ICLR 2020 / arXiv:1908.09791.
    — the original OFA paper the project's framework is named after; read directly.
    https://arxiv.org/abs/1908.09791

12. *Revisiting DNN Training for Intermittently-Powered Energy-Harvesting
    Micro-Computers* (NExUME). (2024). arXiv:2408.13696. — combines energy-variability-aware
    training (dynamic dropout/quantization) with an intermittency-aware inference scheduler;
    essentially "OFA + energy-aware scheduling" already unified.
    https://arxiv.org/pdf/2408.13696

13. *Intermittent Inference with Nonuniformly Compressed Multi-Exit Neural Network for
    Energy Harvesting Powered Devices.* arXiv:2004.11293. — multi-exit nets as an
    alternative to OFA-style shrinking.
    https://arxiv.org/pdf/2004.11293

14. Colin, A., Lucia, B. et al. — **SONIC / TAILS** (the systems named in the project
    proposal for FRAM checkpointing). Recommend locating and reading the original
    ASPLOS/PLDI papers directly rather than via secondary citations.

### 1.4 GNN Whisper / Distributed Consensus (fault vs. weather discrimination)

15. *Distributed Fault Detection in Sensor Networks using a Recurrent Neural Network.*
    arXiv:0906.4154. — detects sensor faults via spatio-temporal correlation between
    neighboring nodes without assuming identical measured variables; close analog to the
    "passing cloud vs. localized fault" problem.
    https://arxiv.org/pdf/0906.4154

16. *Graph Neural Networks with Trainable Adjacency Matrices for Fault Diagnosis on
    Multivariate Sensor Data.* arXiv:2210.11164. — useful for defining graph edges/adjacency
    between neighboring panel nodes.
    https://arxiv.org/abs/2210.11164

17. *Generalization of Graph Neural Network Models for Distribution Grid Fault Detection.*
    (2025). arXiv:2510.03571. — shows GNN models generalize better than pure RNNs to
    unseen sensor configurations; directly relevant to the project's cross-panel
    generalization goal.
    https://arxiv.org/html/2510.03571v1

18. *Graph Neural Networks for Fault Diagnosis in Photovoltaic-Integrated Distribution
    Networks with Weak Features.* (2025). PMC12473272. — PV-specific GNN fault diagnosis
    under low labeled-sample conditions.
    https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12473272/

19. *Distributed Change Detection via Average Consensus over Networks.* arXiv:1710.10378.
    — theoretical backbone for the whisper/consensus concept.
    https://arxiv.org/pdf/1710.10378

---

## Part 2 — Physics Equations for a Panel-Agnostic PINN

### 2.1 Foundation (read first)

20. Raissi, M., Perdikaris, P., Karniadakis, G.E. (2019). *Physics-Informed Neural
    Networks: A Deep Learning Framework for Solving Forward and Inverse Problems
    Involving Nonlinear Partial Differential Equations.* Journal of Computational
    Physics. — the foundational paper introducing the concept of embedding general
    nonlinear physical laws into the training process of a neural network; read this
    before any PV-specific PINN paper.

21. PVPMC / Sandia National Laboratories. *Single Diode Equivalent Circuit Models.*
    — canonical reference explainer for the 5-parameter single-diode model (SDM).
    https://pvpmc.sandia.gov/modeling-guide/2-dc-module-iv/single-diode-equivalent-circuit-models/

22. De Soto, W., Klein, S.A., Beckman, W.A. (2006). *Improvement and validation of a
    model for photovoltaic array performance.* Solar Energy, 80(1), 78–88.
    DOI: 10.1016/j.solener.2005.06.010 — the base model nearly all downstream PV
    equivalent-circuit papers (including the CIGS and bifacial papers below) build on.
    https://doi.org/10.1016/j.solener.2005.06.010

23. Bishop, J.W. (1988). *Computer simulation of the effects of electrical mismatches
    in photovoltaic cell interconnection circuits.* Solar Cells, 25(1), 73–89. —
    essential for modeling the avalanche breakdown effect under reverse bias; this is
    what governs the jagged, staircase-like steps caused by wafer cracks and hotspots
    in the diagnostic engine.

24. Holmgren, W.F., Hansen, C.W., Mikofski, M.A. (2018). *pvlib python: a python
    package for modeling solar energy systems.* Journal of Open Source Software, 3(29),
    884. — a phenomenal technical resource containing the exact code implementations of
    the Sandia, CEC, and PVsyst single-diode models.

### 2.2 Silicon: Mono, TOPCon, HJT, Bifacial (main-farm technologies, Options 5–7)

25. *Accurate performance modeling of bifacial and monofacial PV technologies: From
    laboratory validation to real-world deployment.* (2025). ScienceDirect. — **best single
    source**: validated on real bifacial HJT, TOPCon, and PERC modules plus monofacial
    mono-Si/poly-Si/PERC/CIS modules; derives analytical expressions and confidence-interval
    bounds for all five SDM parameters (Rs, Rsh, Iph, I0, n) directly from I-V curve points.
    https://www.sciencedirect.com/science/article/abs/pii/S0959652625014167

26. *TERIME: An improved RIME algorithm with enhanced exploration and exploitation for
    robust parameter extraction of photovoltaic models.* arXiv:2407.18986. — clean
    restatement of the core SDM equations (I = Iph − Id − Ish, Shockley diode term, thermal
    voltage).
    https://arxiv.org/pdf/2407.18986

27. Shamsmohammadi, N. et al. (2025). *Photovoltaic Module Single-Diode-Model
    Identification by a Physics-Informed Neural Network.* IEEE Conference Publication.
    — a PINN doing SDM parameter identification; closest existing precedent to this
    project's PINN diagnostic engine.
    https://ieeexplore.ieee.org/document/11227416/

### 2.3 Thin-Film: CdTe, CIGS (edge-tier candidates, Option 2)

28. Gloeckler, M., Fahrenbruch, A., Sites, J.R. (2003). *Numerical modeling of CIGS and
    CdTe solar cells: setting the baseline.* Proc. 3rd World Conference on Photovoltaic
    Energy Conversion (WCPEC-3), Osaka, pp. 491–494. — standard reference baseline
    parameter set for both CdTe and CIGS.
    https://ieeexplore.ieee.org/document/1305328

29. *Physics-based electrical modelling of CIGS thin-film photovoltaic modules for
    system-level energy yield simulations.* (2022). npj Flexible Electronics, 6, 82.
    — adapts c-Si-derived models for CIGS with added temperature/irradiance dependence;
    directly relevant to the "generalize equations across technologies" goal.
    https://www.nature.com/articles/s41528-022-00220-5

30. Parisi, A. et al. (2013). *Thin Film CIGS Solar Cells, Photovoltaic Modules, and the
    Problems of Modeling.* International Journal of Photoenergy, 2013, 817424.
    — gives the standard Shockley single-diode equation adapted for CIGS and the
    cell-to-module scaling step for series/parallel-connected identical cells.
    https://onlinelibrary.wiley.com/doi/10.1155/2013/817424

### 2.4 Perovskite-Silicon Tandem (node micro-power strip)

31. Hsieh, C.-H., Huang, J.-Y., Wu, Y.-R. (2024). *Analysis of two-terminal
    perovskite/silicon tandem solar cells with differing texture structure, perovskite
    carrier lifetime, and tunneling junction quality.* J. Appl. Phys., 135(11), 115002.
    https://arxiv.org/pdf/2312.12696

32. *Energy Yield Advantages of Three-Terminal Perovskite-Silicon Tandem Photovoltaics.*
    (2020). Joule. — works through the electrical equivalent circuit for the tandem
    architecture under current mismatch and spectral variation, relevant given the node
    strip will see different spectral conditions than the main array.
    https://www.cell.com/joule/fulltext/S2542-4351(20)30402-5

> **Note:** Two-terminal tandem modeling tends toward drift-diffusion/optoelectronic
> simulation rather than a clean closed-form SDM. For the PINN, treating the perovskite
> strip as its own simplified sub-circuit (rather than force-fitting the standard
> 5-parameter SDM) is likely the right call — flag this as an open modeling question for
> Priyesh.

### 2.5 Panel-Agnostic / Generalizable Extraction (directly relevant to the universal-model goal)

33. *Single-Diode Models of PV Modules: A Comparison of Conventional Approaches and
    Proposal of a Novel Model.* (2020). MDPI Energies, 13(6), 1296. — proposes a method
    where the three key SDM parameters self-revise across different PV module types,
    verified against NREL-measured data for three panel types. Closest existing precedent
    for a panel-agnostic, self-calibrating design.
    https://www.mdpi.com/1996-1073/13/6/1296

34. *Open and reproducible estimation of PV single-diode parameters from datasheet data.*
    (2026). ScienceDirect. — evaluated across thousands of modules sampled from the CEC
    database spanning diverse manufacturers, cell technologies, and ratings; useful both
    as a method and as a potential validation dataset source for the KB.
    https://www.sciencedirect.com/science/article/pii/S2352484726002490

---

## Suggested Reading Split

- **Track A (Scheduling / OFA / Energy):** §1.2, §1.3 — tinyMAN → CubeSat DP scheduler →
  Perpetual Edge Intelligence → OFA original → NExUME.
- **Track B (Whisper / Forecasting):** §1.1, §1.4 — irradiance forecasting papers →
  distributed fault detection RNN → GNN adjacency/generalization papers.
- **Both:** §2 (panel physics) should be split by technology across both of you, starting
  with #25 (bifacial HJT/TOPCon/PERC validation paper) and #33 (panel-agnostic SDM) since
  those two most directly inform the universal-model architecture question. Read #20
  (Raissi et al., the original PINN paper) together first — it underpins everything in
  Part 2.
