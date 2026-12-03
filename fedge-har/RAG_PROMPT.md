# Prompt for your RAG LLM (literature review paper)

Copy everything in the block below. Run it once per task (A-E) if the answer is too long.

```
You are helping me write the related-work section of an IEEE paper on federated learning (FL) for human activity recognition (HAR) on microcontrollers running an RTOS. Use ONLY the documents in your knowledge base. Do not use outside knowledge. If something is not in the documents, write "NOT FOUND" for that field. Never invent citations, numbers or authors.

For every source you use, give: full citation (authors, title, venue, year, DOI or arXiv ID if present in the document) and the page/section where you found the fact.

TASK A - Source table. List every paper in the knowledge base relevant to any of: (1) FL for HAR, (2) FL or on-device training on microcontrollers/TinyML, (3) RTOS or real-time inference on microcontrollers, (4) privacy attacks or defences in FL (label leakage, membership inference, differential privacy, secure aggregation). Output a table with columns:
Citation | Topic category (1-4) | Hardware/platform | Dataset(s) | Model and size | FL algorithm | Number of clients | Reported accuracy | Reported timing/latency | Reported memory (RAM/flash) | Reported energy | Privacy evaluated? (yes/no, how) | RTOS used? (yes/no, which) | Key limitation stated by the authors

TASK B - Gap evidence. For these specific works, summarise in 2-3 sentences each what they do and what they do NOT do (hardware, RTOS, HAR, real-time evaluation, privacy evaluation): Llisterri Gimenez et al.; Schlonsak et al.; Kang et al.; Aouedi et al.; Kalabakov et al.; FEDge-HAR (Rehman et al., IEEE IoT-J 2024). Mark any of these not present in the documents as NOT FOUND.
Then answer: does any single paper combine FL + HAR + RTOS-based real-time evaluation on an MCU? Quote the supporting sentence.

TASK C - Motivation facts. Give 3-5 factual claims, each with its citation, about: (a) why wearable inertial/HAR data is privacy-sensitive, (b) why on-device or federated learning is used for HAR, (c) HAR application areas. Quote the exact sentence for each and mark it as a direct quote.

TASK D - Datasets. For UCI-HAR, WISDM and MotionSense (and any other HAR dataset in the documents) give: number of subjects, activity classes, sensors, sampling rate (Hz), window length used by common baselines, typical reported accuracy. Mark NOT FOUND where absent.

TASK E - Privacy. Summarise attacks on FL updates (label leakage, gradient inversion, membership inference) and defences (clipping + noise/DP, secure aggregation) that apply to small models trained on sensor data. For each: citation, attack/defence setting, reported effect, and accuracy cost of the defence.

OUTPUT RULES
- Separate sections for tasks A-E.
- For each task end with a list "Facts I am unsure about" naming anything that required interpretation.
- At the very end, output a BibTeX entry for every source you cited, using only fields present in the documents (leave a field out rather than guessing it).
```

When you paste the result back to me, keep the NOT FOUND markers; I will turn them into [VERIFY] tags instead of filling them in.
