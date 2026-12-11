<div align="center">

<h1>DriveVerse: Agentic Driving World Modeling for Generation, Simulation and Evaluation</h1>

<p align="center">
  <a href="https://young-tianyi.github.io/" target="_blank">Tianyi Yang</a><sup>1,2*</sup>,
  Chenjin Wang<sup>1*</sup>,
  <a href="https://wen-wq.github.io/" target="_blank">Zexuan Wen</a><sup>3*</sup>,
  Tiangang Luo<sup>2*</sup>,<br>
  Tianle Chen<sup>1&dagger;</sup>,
  Zihan Zhou<sup>2</sup>,
  <a href="https://jun.engin.umich.edu/" target="_blank">Jun Gao</a><sup>4,5</sup>,
  <a href="https://wenzhengchen.github.io/" target="_blank">Wenzheng Chen</a><sup>1&ddagger;</sup>
</p>

<p align="center">
  <sup>1</sup> Peking University &nbsp;&middot;&nbsp;
  <sup>2</sup> Beijing University of Posts and Telecommunications &nbsp;&middot;&nbsp;
  <sup>3</sup> Sichuan University<br>
  <sup>4</sup> University of Michigan &nbsp;&middot;&nbsp;
  <sup>5</sup> NVIDIA<br>
  <sup>*</sup> Equal contribution &nbsp;&middot;&nbsp;
  <sup>&dagger;</sup> Project leader &nbsp;&middot;&nbsp;
  <sup>&ddagger;</sup> Corresponding author
</p>

<p align="center">
  <a href="https://young-tianyi.github.io/driveverse/" target="_blank"><img src="https://img.shields.io/badge/Project-Page-blue" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2612.17071" target="_blank"><img src="https://img.shields.io/badge/arXiv-2612.17071-b31b1b" alt="arXiv"></a>
  <a href="https://github.com/linghaiCTL/DriveForge" target="_blank"><img src="https://img.shields.io/badge/Sister%20Work-DriveForge-orange" alt="DriveForge"></a>
  <a href="https://huggingface.co/datasets/Young857/DriveVerse-Final90" target="_blank"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-DriveVerse--Final90-yellow" alt="Hugging Face Dataset"></a>
</p>

</div>

> **DriveVerse** is an **agentic driving world model** that couples executable traffic dynamics with controllable multi-view video generation for safety-critical scenario generation, closed-loop multi-agent simulation, and reference-grounded driving policy evaluation. A shared harness coordinates three VLM-based subagents—**Scenario Generation**, **Adversarial Simulation**, and **Solvability Assessment**—linking an *inner closed-loop interaction loop* with an *outer solvability-aware refinement loop*.

<p align="center">
<strong><big>If you find our work useful, please consider giving us a star 🌟</big></strong>
</p>

<img src="./assets/teaser.webp" alt="DriveVerse teaser" style="width: 100%;" />

---

## 🗓️ Release Timeline & Status

We are organizing and releasing the codebase in stages. Below is the current status of each component from the paper:

- [x] **Core Closed-Loop Simulation Harness & CLI** (`source/driveverse.py`, `design`, `develop`, `evaluate`, `score`, `smoke`)
- [x] **Subagent G — Scenario Generation (Director)** (`source/closed_loop/director/`): compound multi-event timeline composition and executable configuration compilation
- [x] **Subagent A — Adversarial Simulation (Online Actors)** (`source/closed_loop/actors/`, `source/vendor/harnessdrive/`): online closed-loop surrounding actor control under physical motion constraints
- [x] **Subagent E — Solvability Assessment & Reference Harness** (`source/closed_loop/harness_runtime/`, `source/closed_loop/evaluation/`): privileged reference-policy verification and six-metric closed-loop scoring
- [x] **Final90 Benchmark Data Pack (90 Scenarios & Reference Rollouts)** ([🤗 `Young857/DriveVerse-Final90`](https://huggingface.co/datasets/Young857/DriveVerse-Final90)): all 90 Waymo-grounded evaluation inputs (`data/cases/`), verified Reference Harness trajectories (`data/references/`), and SHA-256 checksums
- [x] **Final90 Benchmark Results & Table 2 Reproduction** (`data/results/`, `data/final90_index.json`, `data/coverage.json`): all 720 scored rollouts (8 policy configurations × 90 Waymo-grounded scenarios)
- [x] **Primary Benchmark World Model (OpenDWM)** (`source/closed_loop/model_adapters/opendwm_multiview.py`): 5-camera Waymo & nuScenes closed-loop rendering used for Final90 evaluation
- [x] **Modular Policy & World-Model Plugin Interfaces** (`source/benchmark_interfaces.py`, `source/docs/plugins.md`): built-in HTTP, VLM, and trajectory/waypoint policy adapters (`DriveMA-2B`, `Fast-dDrive`, etc.) + optional [DriveForge (`DriveForge-PAV-AR`)](https://github.com/linghaiCTL/DriveForge) adapter for PAV
- [ ] **Experience Memory & Outer Refinement Loop**: cross-iteration failure distillation, experience retrieval, and automated curriculum updates *(code cleanup in progress)*
- [x] **arXiv Paper Release** ([arXiv:2612.17071](https://arxiv.org/abs/2612.17071)): full manuscript and supplementary material

---

## 🔎 Overview & Framework

<img src="./assets/framework.png" alt="DriveVerse framework overview" style="width: 100%;" />

DriveVerse decouples structured traffic state evolution from multi-view visual synthesis through two coupled loops:

- **Inner Interaction Loop (Closed-Loop Execution).** At each step, the tested driving policy predicts an ego action $a_t^{\text{ego}}$ solely from synchronized multi-view camera observations $o_t$ and ego proprioception. Simultaneously, the **Adversarial Simulation Subagent** generates responsive controls $a_t^{\text{actor}}$ for designated surrounding participants. The traffic simulator advances the joint state $s_{t+1} = \mathcal{T}(s_t, a_t^{\text{ego}}, a_t^{\text{actor}}, m)$, and a modular multi-view video world model synthesizes the next visual observations $o_{t+1} = \mathcal{W}(o_{\le t}, s_{t+1}, m)$—using **OpenDWM** in the Final90 Waymo benchmark, or pluggable generators such as **DriveForge** on PAV.
- **Outer Refinement Loop (Solvability-Aware Curriculum).** For each generated scenario, the **Solvability Assessment Subagent** runs paired closed-loop rollouts of a privileged **Reference Harness** ($\pi_{\text{ref}}$) and the tested policy ($\pi_{\text{test}}$) under matched initial states and online actor missions. Successful reference rollouts provide empirical solvability guarantees, while verified capability gaps are distilled into **Experience Memory** *(release in progress)* to guide subsequent scenario design.

---

## 📊 DriveVerse Benchmark (Final90)

The **DriveVerse Benchmark** consists of **90 curated Waymo-grounded safety-critical scenarios** (80% containing compound multi-event interactions across perceptual, spatial, and behavioral risk factors), each verified solvable by an agentic reference rollout. Policies are evaluated in 5-camera closed-loop visual simulation with **OpenDWM** across **720 rollouts** (8 policy configurations × 90 scenarios):

| Policy | SR (%) &uarr; | CR (%) &darr; | IV (m/s) &darr; | C (%) &uarr; | E (%) &uarr; | OS &uarr; |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DriveMA-2B | 35.56 | 36.67 | 7.77 | 60.03 | **75.88** | 25.19 |
| dVLM-AD | 27.78 | 33.33 | 9.82 | 45.42 | 58.29 | 14.42 |
| Fast-dDrive | 31.11 | 24.44 | 10.80 | 53.82 | 55.63 | 18.26 |
| AnchorReasoning (Qwen3) | 37.78 | **8.89** | **3.07** | 42.15 | 43.90 | 17.10 |
| AnchorReasoning (Cosmos) | **50.00** | 21.11 | 4.68 | 16.89 | 65.40 | 19.52 |
| Qwen-Drive | 38.89 | 42.22 | 7.55 | 83.94 | 75.20 | 30.95 |
| **Qwen-Drive-R (SFT)** | 42.22 | 41.11 | 7.81 | **84.45** | 75.18 | **33.26** |
| Qwen-Drive-R (RL) | 20.00 | 55.56 | 8.18 | 79.80 | 75.24 | 14.70 |

> **Metrics:** **SR** = Success Rate, **CR** = Collision Rate, **IV** = Impact Velocity (on collision episodes), **C** = Comfort, **E** = Efficiency (progress relative to the successful reference rollout), **OS** = Overall Score in `[0, 100]`. See [`source/docs/paper_scores.md`](source/docs/paper_scores.md) for exact definitions.

---

## 🛠️ Installation & Quick Start

### 1. Environment Setup (CPU / Linux or WSL2)

Python 3.11+ and `ffmpeg` on `PATH` are recommended:

```bash
cd source
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-closed-loop.txt

# Verify installation with the built-in 5-camera CPU smoke test
python -m driveverse smoke --multiview-only --out output/smoke
```

### 2. Download Final90 Benchmark Data & Reproduce Table 2 (CPU)

Download the 90 Waymo-grounded scenario inputs and verified Reference Harness rollouts from [🤗 `Young857/DriveVerse-Final90`](https://huggingface.co/datasets/Young857/DriveVerse-Final90) into `data/`, then verify checksums and reproduce Table 2:

```bash
# Install Hugging Face CLI if not already available
pip install -U huggingface_hub

# Download Final90 cases (90 scenarios) and reference rollouts into data/
hf download Young857/DriveVerse-Final90 --repo-type dataset --local-dir data
cd data
shasum -a 256 -c SHA256SUMS.txt
tar -xzf DriveVerse-Final90-References.tar.gz
tar -xzf DriveVerse-Final90-Cases.tar.gz

# Verify benchmark data integrity and reproduce Table 2 (CPU)
cd ../source
python -m driveverse data-check --data-root ../data --inputs
python -m driveverse score \
  --index ../data/results/score_index.json \
  --runs ../data/results/scored_rollouts.jsonl \
  --out table2.json
```

### 3. Evaluate a Driving Policy on the 5-Camera Benchmark (OpenDWM, GPU)

Final90 closed-loop evaluation pairs your Ego policy adapter (`http`, `trajectory`, or `vlm`) with **OpenDWM** (primary benchmark 5-camera world model on Waymo) and an online Actor endpoint:

```bash
cd source
cp configs/deployment.example.json configs/my-evaluation.json
# Configure DRIVING_POLICY_URL, DRIVEVERSE_OPENDWM_ROOT, DV_ACTOR_BASE_URL, DV_ACTOR_API_KEY

python -m driveverse evaluate \
  --data-root ../data --case-id <CASE_ID> \
  --deployment configs/my-evaluation.json --check

python -m driveverse evaluate \
  --data-root ../data --case-id <CASE_ID> \
  --deployment configs/my-evaluation.json \
  --out output/evaluation
```

See [`source/docs/runtime.md`](source/docs/runtime.md) for OpenDWM setup, native Actor cases (`source/vendor/harnessdrive/`), and endpoint configuration, and [`source/docs/plugins.md`](source/docs/plugins.md) for plugging in custom Ego policies or world models.

### 4. Scenario Generation & Reference Harness Verification

Generate a new multi-event adversarial design from a prepared scene and verify solvability with the privileged Reference Harness:

```bash
cd source
python -m driveverse design --source /path/to/prepared_scene/development --check
python -m driveverse design --source /path/to/prepared_scene/development --out output/design
python -m driveverse develop --episode output/design --out output/harness --harness-only
```

### 5. Modular World-Model Extension: DriveForge-PAV-AR (Optional)

Because DriveVerse decouples traffic simulation from observation generation, it also supports swapping in our sister work **[DriveForge](https://github.com/linghaiCTL/DriveForge)** (`DriveForge-PAV-AR`, arXiv:2612.03708) for autoregressive 5-camera **PhysicalAI-AV (PAV)** closed-loop simulation:

```bash
cd source
# Convert an exported PAV clip into a DriveVerse scenario
python -m tools.build_pav_case --pav-dir /path/to/pav_clip --out /path/to/work/pav_case

# Evaluate with DriveForge-PAV-AR (set DRIVEFORGE_ROOT, DRIVEFORGE_CHECKPOINT, DRIVEFORGE_AUX_DIR, DRIVEFORGE_PYTHON)
python -m driveverse evaluate \
  --case-manifest /path/to/work/pav_case/case.json \
  --deployment configs/driveforge_pav_ar.example.json \
  --out output/eval_driveforge
```

---

## 📂 Repository Structure

```text
DriveVerse/
├── assets/                          # Teaser and framework figures
├── data/
│   ├── results/                     # 720 Final90 scored rollouts, score index, and Table 2
│   ├── shared/native/               # Checksum-bound traffic dynamics for native Actor cases
│   ├── coverage.json                # Final90 scenario coverage metadata
│   └── final90_index.json           # Final90 benchmark index
└── source/
    ├── driveverse.py                # Unified CLI (design, develop, evaluate, score, smoke)
    ├── benchmark_interfaces.py      # Public policy & world-model adapter contracts
    ├── closed_loop/
    │   ├── director/                # Subagent G: scenario generation & live director
    │   ├── actors/                  # Subagent A: online adversarial actor control
    │   ├── harness_runtime/         # Subagent E: privileged reference harness policy
    │   ├── simulation/              # Traffic dynamics, Waymo/nuScenes/PAV runtime
    │   ├── model_adapters/          # Multi-view world models (OpenDWM, DriveForge-PAV-AR)
    │   └── evaluation/              # Closed-loop runner, trajectory/VLM adapters & metrics
    ├── configs/                     # Deployment profiles (OpenDWM, DriveForge, CPU smoke)
    ├── docs/                        # Runtime, plugin, benchmark data, and scoring guides
    ├── examples/                    # Reference HTTP/waypoint policy & world-model examples
    ├── tools/                       # Scenario conversion utilities (e.g., build_pav_case.py)
    └── vendor/harnessdrive/         # Native online Actor kit
```

> **Note on benchmark media:** To keep the Git repository lightweight, the 90 evaluation input sets (`data/cases/`, 761 MB) and archived Reference Harness rollouts (`data/references/`, 45 MB) are hosted on Hugging Face at [🤗 `Young857/DriveVerse-Final90`](https://huggingface.co/datasets/Young857/DriveVerse-Final90). Users must preserve upstream Waymo Open Dataset and HarnessDrive license terms; see [`source/docs/benchmark_data.md`](source/docs/benchmark_data.md) and [`data/EVALUATION_INPUTS.md`](data/EVALUATION_INPUTS.md).

---

## 📝 Citation

If you find **DriveVerse** useful in your research, please consider citing:

```bibtex
@article{yang2026driveverse,
  title   = {DriveVerse: Agentic Driving World Modeling for Generation, Simulation and Evaluation},
  author  = {Yang, Tianyi and Wang, Chenjin and Wen, Zexuan and Luo, Tiangang and
             Chen, Tianle and Zhou, Zihan and Gao, Jun and Chen, Wenzheng},
  journal = {arXiv preprint arXiv:2612.17071},
  year    = {2026}
}
```

If you use the modular **DriveForge** world-model integration, please also cite our sister work:

```bibtex
@article{chen2026driveforge,
  title   = {DriveForge: An Open Foundation for Multi-Camera Driving Video Synthesis and Real-Time Simulation},
  author  = {Chen, Tianle and Tang, Yizao and Wang, Junhao and Xu, Suzhe and Tian, Yiyang and
             Dai, Qiyu and Chu, Mengyu and Wang, Pengshuai and Chen, Baoquan and Chen, Wenzheng},
  journal = {arXiv preprint arXiv:2612.03708},
  year    = {2026}
}
```
