# Round 5: classify papers by metric family and get the extra details (NotebookLM)

Run after (or instead of) the per-paper template in RAG_PROMPT_4_metrics.md. Paste one block at a time.

## Block A - family tags
```
Use only my sources. NOT FOUND if absent. Cite page.

Tag every paper in my sources with ONE primary family and any secondary families, from this list:
L = federated learning / HAR accuracy; D = constrained device (memory, energy, latency); R = real-time (jitter, deadlines, worst-case timing, RTOS); C = communication cost; PQ = privacy with quantitative results (attack accuracy, AUC, epsilon, noise); Pq = privacy with only a qualitative statement (e.g. "data stays local"); S = survey or review (no primary experiments).
Output a table: Paper | Primary | Secondary | One-line reason.
```

## Block B - what makes numbers comparable
```
Use only my sources. NOT FOUND if absent. Cite page.

1. For each paper tagged D or R: supply voltage, radio state (Wi-Fi/BLE on or off), clock speed, measurement instrument, what exactly was measured (whole board or chip), whether values are mean or worst case, and number of repetitions.
2. For each paper tagged L: baselines compared (centralised, local-only, other FL algorithm), data heterogeneity (IID or non-IID and how), number of clients, validation scheme, and whether accuracy is on held-out subjects.
3. For each paper tagged PQ: attacker model (honest-but-curious server, eavesdropper, malicious client), attack name, metric and its definition, exact values, defence parameters (clip norm, noise sigma, epsilon), and accuracy lost by the defence.
4. For each paper tagged Pq: quote the exact privacy statement and say whether it is formal or informal.
```

## Block C - evaluation standards
```
Use only my sources. NOT FOUND if absent. Cite page.

1. Do the surveys (Aouedi, Li, Grataloup, Imteaj) propose or list a standard set of evaluation metrics or a taxonomy for federated learning (accuracy, communication, computation, energy, privacy-utility)? Quote it.
2. Does any source define jitter, deadline miss, or worst-case execution time for microcontroller machine learning? Quote the definition.
3. How do the sources measure or report "privacy" qualitatively versus quantitatively? List the quantitative measures used (e.g. attack accuracy, epsilon, AUC) and the qualitative claims used.
```

After the answer I will (1) add a family column to the literature table, (2) mark every comparison that is not like-for-like, and (3) fill the privacy rows of the metrics table with the metric definitions the literature actually uses.
