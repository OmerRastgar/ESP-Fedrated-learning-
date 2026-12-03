# Round 3: what is still open in the literature (ask NotebookLM)

## Open items
1. Kalabakov et al. (FL for activity recognition, system-level study): not in sources.
2. FEDge-HAR (Rehman et al., IEEE IoT-J 2024): not in sources.
3. TLS/HTTPS overhead on constrained devices (RAM, handshake time, energy): no numbers.
4. Secure aggregation / homomorphic encryption cost on constrained devices: no numbers.
5. COLEXT (arXiv 2407.14154): authors missing.
6. CBOR paper (arXiv 2401.14056): round-2 authors/title differ from round 1; needs confirmation.
7. Craighero et al.: volume, pages, valid DOI missing.
8. Ibrar et al. (TinyCFL): journal, volume, pages missing.
9. TIFeD (Colombo et al.): year/venue/DOI consistency.
10. Bock et al.: exact sentence recommending removal of final-layer bias terms.
11. TinyCFL: confirm 85.09 mA training current, F1 92.81% / 88.01%, and the page for each.
12. More RTOS / real-time TinyML sources (only Schlonsak et al. found).

## Prompt (copy the block)
```
Use only my sources. If absent, write NOT FOUND. Never guess. Cite source and page.

1. Is there a source by Kalabakov et al., or by Rehman et al. titled FEDge-HAR (IEEE IoT Journal 2024)? Answer yes/no for each, with the file name if yes.
2. Give numbers (value, unit, page) for: TLS/HTTPS handshake time, RAM use or energy on a microcontroller or constrained device; secure aggregation or homomorphic encryption computation/communication cost on constrained devices. If none, say NOT FOUND.
3. Print exactly as shown on the first page: authors, title, venue, volume, issue, pages, year, DOI/arXiv ID for: (a) arXiv 2407.14154 (COLEXT), (b) arXiv 2401.14056 (CBOR), (c) Craighero et al., (d) Ibrar et al. (TinyCFL), (e) Colombo et al. (TIFeD). Mark missing fields NOT FOUND.
4. Quote the sentence in Bock et al. (label leakage, federated inertial HAR) that recommends removing or avoiding bias terms in the final layer. If there is none, say NOT FOUND.
5. In Ibrar et al. (TinyCFL): quote the sentences giving ESP32 training current (mA), power, F1 for sensor and image, and number of clients, with page.
6. List any other source that uses an RTOS (FreeRTOS, Zephyr, RIOT, etc.) or reports task priorities, deadlines, jitter or worst-case execution time on a microcontroller, with the numbers.
```
