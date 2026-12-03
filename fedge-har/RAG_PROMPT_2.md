# Follow-up RAG prompt (round 2)

## What was unclear or missing after round 1

| # | Gap | Where it hurts in the paper |
|---|---|---|
| 1 | Kalabakov et al. and FEDge-HAR (Rehman et al., IEEE IoT-J 2024) not in the knowledge base | Intro gap paragraph, related-work table, "what is new" claim |
| 2 | Only one RTOS/real-time source (Schlonsak et al.) | Related Work II-C is thin; no metric conventions for jitter / deadline miss |
| 3 | Metadata incomplete or invented: Craighero (DOI malformed, no volume/pages), Ibrar (journal missing), TIFeD (year/venue unsure), CBOR (arXiv 2401.14056) and COLEXT (arXiv 2407.14154) given as "Anonymous Authors" | refs.bib; two papers dropped |
| 4 | Many numbers came back NOT FOUND: energy, memory, timing, rounds, bytes per round for Llisterri, TinyFedTL, TIFeD, TinyCFL, Tanovic | Comparison with our memory/energy/communication numbers |
| 5 | Window length for WISDM and MotionSense, sampling rate for HAR70+ | Dataset table cells still tagged VERIFY |
| 6 | No evidence on whether 5 Hz sampling is adequate for HAR | Our prototype samples every 200 ms (5 Hz); reviewers will challenge it |
| 7 | No guidance on FL-HAR evaluation protocol: non-IID partitioning, number of clients, seeds, confidence intervals, LOSO | Experimental setup, accuracy section |
| 8 | No numbers on communication cost reduction (quantised or serialised updates) for MCUs | Communication cost section |
| 9 | Nothing on transport security cost (TLS on ESP32) or secure aggregation on MCUs | Our prototype uses plaintext HTTP; threat model |
| 10 | Quotes used in the draft not verified verbatim with page numbers | Every numeric claim in Related Work |

## Prompt (copy the whole block)

```
You are helping me finish the related-work and evaluation-design sections of an IEEE paper on federated learning (FL) for human activity recognition (HAR) on an ESP32 microcontroller running FreeRTOS. Use ONLY the documents in your knowledge base. Do not use outside knowledge. If something is not in the documents, write "NOT FOUND". Never invent citations, numbers, authors or page numbers. For every fact give the source paper and the page/section.

TASK F - Missing papers. Search the knowledge base for: (a) "Kalabakov" or any paper titled like "FL for activity recognition from a system-level view / sensor placement / optimizers"; (b) "FEDge-HAR", "FEDge", "Rehman"; (c) any paper whose text says it uses FreeRTOS, Zephyr, RTOS, real-time scheduling, task priorities, deadlines, jitter, or worst-case execution time on a microcontroller. For (c) list each paper with: citation, RTOS used, tasks and priorities described, timing metrics reported (with numbers), whether it trains or only infers. Say NOT FOUND for (a) and (b) if absent and list the closest papers you do have.

TASK G - Exact bibliographic metadata. For each of these, copy the metadata EXACTLY as printed on the document's first page or header/footer (authors in order, title, venue, volume, issue, pages or article number, year, DOI, arXiv ID, publisher): Craighero et al. (on-device personalization on STM32); Ibrar et al. (cross-modal federated TinyML / TinyCFL); Colombo et al. (TIFeD); the paper in file 2401.14056v1.pdf (CBOR serialization); the paper in file 2407.14154v2.pdf (COLEXT testbed); Kopparapu and Lin (TinyFedTL); Ren et al. (TinyOL). Mark any field not printed as NOT FOUND. Output a BibTeX entry for each using only printed fields.

TASK H - Numbers I still need. For each of the following papers give the exact values with units and the page/table, or NOT FOUND: Llisterri Gimenez et al. (number of FL rounds, local epochs, learning rate, model parameter count, bytes sent per round, time per round on the MCU, RAM and flash used, final accuracy or loss); TinyFedTL (model size, bytes sent, time, memory, accuracy); TIFeD (memory footprint, accuracy per dataset, comparison with backpropagation); Ibrar et al. TinyCFL (epoch time on ESP32, current/power, memory, number of clients, F1 per modality); Tanovic and Mezei (training time, inference time, memory, energy, number of ESP32 nodes). Also: the CBOR paper's payload size and latency reduction versus JSON (numbers), and Schlonsak et al.'s per-task timing or stack sizes if given.

TASK I - Dataset details. Give window length (seconds and samples) and overlap used for: WISDM, MotionSense, and HAR70+ sampling rate. If several papers use different windows, list each paper's choice. Also give the sampling rate or sampling interval each paper used when running HAR on a microcontroller, and any statement about the minimum sampling rate needed for HAR or accuracy loss when sampling is reduced (quote it).

TASK J - Evaluation protocol conventions. From the FL-HAR and survey papers, extract: how clients are defined (one subject per client? synthetic split?), how non-IID partitioning is done (Dirichlet alpha values, label skew, subject-wise), typical number of clients, number of rounds, local epochs, learning rate, how many random seeds or runs, whether confidence intervals or significance tests are reported, whether leave-one-subject-out is used, and how FedAvg weighting is defined. Report as a table: paper | client definition | partitioning | #clients | rounds | seeds/CIs | LOSO? | weighting.

TASK K - Communication and security cost. Extract any numbers on: update compression or quantisation in FL (bytes saved, accuracy cost); serialisation formats (JSON vs CBOR vs protobuf) and payload size; TLS/HTTPS overhead on constrained devices (RAM, handshake time, energy); secure aggregation or homomorphic encryption cost on constrained devices; differential-privacy noise vs accuracy numbers on HAR or sensor data. Give citation and page for each.

TASK L - Verbatim verification of claims already used in my draft. For each claim below, quote the exact supporting sentence(s) with page/section, or say "NOT SUPPORTED":
1. Conv-ScaleNet: F1 98.65% on WISDM and 96.41% on UCI-HAR with FedAvg, 36 and 30 clients.
2. Haseeb et al.: 30 clients, 50% pruning + float16, global F1 0.6699, personalised F1 0.9914.
3. Schlonsak et al.: 54 ms inference, 554 ms worst-case end-to-end, 86 KB RAM, 304 KB flash, 92.8% leave-one-subject-out accuracy, ESP32-S3, FreeRTOS, tasks SensorTask/ModelTask/BLETask.
4. Bock et al.: label reconstruction accuracy "well above 90%"; recommendation to remove bias terms from the final layer; LDP does not remove leakage for single-activity batches.
5. Chen et al.: membership inference up to 92% accuracy across five datasets; L2 and dropout as defences.
6. Llisterri Gimenez et al.: three Arduino Nano 33 BLE Sense boards, keyword spotting, high bandwidth and long training time as limitation.
7. TinyCFL (Ibrar et al.): ESP32, FedAvg, F1 92.81% sensor / 88.01% image, UP-Fall dataset.
8. Aouedi et al.: the sentence about limitations when training on low-power and low-computational resource devices such as wearable sensors.

OUTPUT RULES
- Separate sections for tasks F-L, each ending with "Facts I am unsure about".
- Keep NOT FOUND markers; do not guess.
- End with BibTeX only for sources newly cited in this round, using only printed fields.
```

After the answer comes back, I will: replace the tagged cells, add the RTOS related-work content, and drop or fix any claim marked NOT SUPPORTED.
