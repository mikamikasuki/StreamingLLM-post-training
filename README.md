# Learning to Change Its Mind: Post-Training LLMs for Bidirectional Streaming Robot Control

[![CI](https://github.com/mikamikasuki/StreamingLLM-post-training/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/mikamikasuki/StreamingLLM-post-training/actions/workflows/ci.yml)

This repository contains the code and experimental inputs for *Learning to Change Its Mind: Post-Training LLMs for Bidirectional Streaming Robot Control*. We post-train Qwen3 models to decide whether to continue, interrupt, revise, or commit a command as new messages arrive while a simulated robot is moving.

This work was inspired by [OpenAI’s Skydive](https://openai.com/index/meet-skydive/) and [Google’s Gemini Robotics-ER 2 Streaming Preview](https://ai.google.dev/gemini-api/docs/robotics-streaming). **To our knowledge, this is the first study to post-train LLMs for bidirectional streaming robot control** in which the model itself decides when to interrupt, revise, and commit an in-progress command under real-time physical constraints.

## Quick checks

Run the protocol, scoring and input-integrity tests with Python 3.12 and no model downloads.

~~~bash
python -m unittest discover -s tests -v
~~~

[GitHub Actions](https://github.com/mikamikasuki/StreamingLLM-post-training/actions/workflows/ci.yml) also rebuilds the development grid and replays the training sampler on CPU. The checks cover data integrity and evaluation logic. GPU training and wall-clock measurements are separate experiments.

## Environment

Run from the repository root on Linux, Python 3.12. Install a CUDA build of PyTorch appropriate for your GPU and then install the remaining dependencies. The four-card wall-clock protocol uses four idle RTX 5090s, CPU IDs 0–19, taskset and nvidia-smi. Keep those devices exclusive. The training library ranges are compatibility guidance, not an exact environment lock.

~~~bash
python -m pip install -r requirements.txt
export PYTHONPATH=.:sim:workshop:workshop/cost:explore13
export MUJOCO_GL=disable OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
hf download Qwen/Qwen3-0.6B --local-dir base
hf download Qwen/Qwen3-1.7B --local-dir explore13/q17
hf download Qwen/Qwen3-4B --local-dir q4
~~~

Use the paths above for the full pipeline. The 4B model is only used for plain-language questions. Keep Python assertions enabled. Start each replication in a fresh clone, since generated manifests and completed runs are protected against overwriting.

## Experiment order

1. [Original benchmark, coverage replay and Table 1](FIRST.md). The two-lettered training recipes share their first visited states. The original panel contains eight static and 56 dynamic scenarios. X interrupts and rebuilds, R uses structured fields, Y continues and O is the protocol oracle. The standalone first-generation runner evaluates one policy at a time, so its load differs from the original concurrent deployment.
2. [Streaming and timing checkpoint training](TRAIN.md). Complete both command blocks for the confirmation and timing studies.
3. [Table 4 and plain-language questions](DIAGNOSTICS.md). These are development diagnostics.
4. Run the following wall-clock commands in order. The configuration files preserve the published layout IDs, deadlines and policy order. The confirmation generators reconstruct previously evaluated scenarios. They are not fresh tests for new method selection.

~~~bash
# First confirmation, three adapters and a protocol oracle
python explore13/sealnew.py
python explore13/independent.py
python explore13/confirm_report.py explore13/jobs/confirmation

# Table 2 and paired 3,000 ms analysis
python explore13/gen30.py
python explore13/scan30.py run
python workshop/scan30/stages.py

# Second confirmation, 16 adapters and the Table 3 runtime comparison
python explore13/seal43/create43.py
python explore13/confirm47.py lock
python explore13/confirm47.py release
python workshop/scale43/latency.py
python workshop/scale43/recount47.py
python figure1.py
~~~

The first report writes explore13/confirmation_counts.csv. Its local A/B/C order is fixed-symbol seed 1, target-echo seed 1, fixed-symbol seed 2. The scan measures per-token times from calibration prefixes and runs the published twelve deadlines. See explore13/scan30/gates.json for strict and physical counts by policy. OM is the delay-matched oracle. The other policies enter the registered separation check. The eight learned timing probes run only at 3,000 ms. The stage analysis requires matching action sequences and complete commits and stops if those assumptions fail. See workshop/scan30/stage3000_comparison.csv.

The second study compares 2,250 and 4,000 ms with full regeneration. The paired test at 2,250 ms verifies the fixed command suffix before reusing it after a model-issued resume. See workshop/scale43/suffix_summary.csv. Figure 1 is reconstructed from the measured timing summaries. Hardware and scheduling change absolute latencies and may change counts. The simulator models irreversible commit, safety withdrawal and payload landing, without grasp contact.

Simulation components in sim use the included upstream notices. Panda assets are supplied by the installed robosuite package.
