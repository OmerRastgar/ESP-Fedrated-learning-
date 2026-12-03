# FedEdge-HAR: information needed, grouped by source

Tags match the colours in `main.tex`.

## From the literature review (LIT) -- use the RAG prompt in RAG_PROMPT.md
- Intro: 2-3 HAR/privacy motivation claims with citations
- Intro: the gap claim, with citations for Llisterri Gimenez, Schlonsak, Kang, Aouedi, Kalabakov
- Related Work II-A..II-D: one paragraph + citations each
- Related-work comparison table rows (MCU FL, RTOS, HAR, real-time eval, privacy eval)
- Dataset facts (UCI-HAR, WISDM, MotionSense): subjects, classes, sampling rate, window
- Privacy attacks and defences: label leakage, membership inference, DP, secure aggregation
- BibTeX for 25-35 references

## From the ESP32 FL technical paper (TECH-PAPER)
- Motivation text (Sec. I); system overview; Fig. 2 (architecture), Fig. 3 (state machine), Fig. 4 (task diagram)
- Rationale for core pinning, priorities, mutex
- Model: 9-16-8-4 MLP, 332 params, loss, optimiser, epochs, learning rate
- Five server states, aggregation lock, the three state-machine defects and fixes
- ESP-IDF toolchain, migration defect classes, memory hardening
- Dual-engine parity method
- Earlier numbers to reconcile: Table III, 2KB stack/10KB heap/15KB static, 85/95/90 mA, ~3KB payload, ~120ms RTT, ~2s reconnect, ~15 rounds
- Edge Impulse pivot, nine-dimension table
- Limitations and technical debt list; seven-phase evolution story

## From the code base (CODE)
- Exact ESP32 module, MPU6050 wiring, Wi-Fi setup, server stack
- Task table: names, cores, priorities, stacks, periods
- Sampling period Ts and inference period Tinf
- Input features: are 3 of 9 inputs zero-padded? window length
- Gradient clipping and NaN validation code
- Zero-timeout mutex location and failure behaviour
- FedAvg code and weighting rule; round trigger; timeout/dropout handling
- Privacy mechanism (if any)
- Pinned versions, repo URL, build instructions

## New measurements (MEASURE) -- priority P1 from the fit plan
- Real-time: jitter, deadline-miss, skipped inference, p99 latency, bare-metal vs RTOS, SensorTask comparison (D1-D5, D8, D10)
- Accuracy: public datasets + own multi-subject data, non-IID, >=5 seeds, CIs (A1,A2,A4,B1-B6)
- Memory: heap/stack/static breakdown (E1-E4)
- Energy: current trace, energy per round (F1-F3)
- Communication: bytes per round (G1)
- Verification: FedAvg unit test, multi-input parity (I1-I3)
- Edge Impulse on the same split (J1)
- Privacy attacks and protection (H1-H3), or drop the claim

## Decisions (DECIDE)
- Keep "Real-Time" and "Privacy-Preserving" in the title?
- Class set: custom vs standard HAR classes
- Include privacy evaluation (Sec. VIII) and contribution C6?
- Jitter bound / deadline definition
- Evolution story: subsection or appendix
- Authors and affiliations

## Status after literature round 1 (see RAG_PROMPT_2.md for round 2)
Done: Intro motivation + gap, Related Work II-A..II-D, comparison table, dataset facts (subjects/classes/rate), privacy background, 23 RAG bib entries (unchecked).
Still open from literature: Kalabakov and FEDge-HAR (not in knowledge base); more RTOS/real-time sources; WISDM/MotionSense window lengths; exact metadata for Craighero, Ibrar, TIFeD, CBOR, COLEXT; numbers for Llisterri/TinyFedTL/TIFeD/TinyCFL/Tanovic; 5 Hz sampling justification; FL-HAR evaluation conventions; communication/TLS/secure-aggregation costs; verbatim verification of every number used in Related Work.

## Added: humanoid-robotics framing (LIT needed, not in knowledge base)
- LLM/VLM-driven humanoid robot training from human demonstration; factory-worker data use; company deployments
- IMU-based joint angle / pose estimation; learning humanoid motion from human motion data; federated or privacy-preserving motion/robotics learning
- Workplace monitoring privacy, consent and governance for employee motion data
