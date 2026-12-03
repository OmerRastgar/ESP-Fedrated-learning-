# What to log in the firmware so the paper's metrics can be computed

Rule of thumb: log raw events with counters and timestamps, compute every metric afterwards from the logs. Never compute a metric inside the firmware if you can log the raw values instead.

Constraints from the build:
- Sensor nodes have no NTP, so a node can only give `millis()` (time since boot) and, if you use it, the painlessMesh shared mesh time.
- The gateway has Wi-Fi to the router, so it can sync NTP and give real (UTC) timestamps.
- The host running Docker should also sync NTP. Record the clock offset between gateway and host once per run.

## 1. Sensor node: put these in the payload

Every message (keep short keys; payload size is itself a test variable):

| Field | Meaning | Why it is needed |
|---|---|---|
| `nodeId` | mesh node id (already sent) | per-node results |
| `seq` | counter, +1 per message, never reset while powered | delivery ratio, gaps, duplicates, loss bursts |
| `boot` | boot counter kept in flash (NVS), +1 on every restart | tells a restart from a lost run of messages |
| `v` | validity: one bit per sensor (1 = valid read) | share of valid readings; separates 0.0 from a real zero |
| `t`, `h`, `ax`, ... | sensor values (existing) | the data |
| `ms` | `millis()` when the sample was read | node-side timing and sample period |
| `mt` | painlessMesh time at send (`mesh.getNodeTime()`), if you use it | mesh-hop delay without NTP (check the library docs) |
| `sv` | schema version | payload changes |

Every 10th message (or on request), a diagnostic block:

| Field | Meaning |
|---|---|
| `heap` | minimum free heap since boot (`ESP.getMinFreeHeap()`) |
| `up` | uptime in ms |
| `rst` | last reset reason (`esp_reset_reason()`) |
| `rssi` | Wi-Fi/mesh signal strength to the parent, if available |
| `rd_ms` | time the sensor read took (needed for the analogue, I2C and UART tests) |

Do not add more to every message; the payload grows and distorts the protocol tests.

## 2. Gateway: log one line per received message and per forward

**On receipt from the mesh** (one CSV row per message):

| Column | Meaning |
|---|---|
| `run_id`, `fw_commit` | which test and which firmware |
| `rx_utc`, `rx_ms` | gateway UTC time and `millis()` at receipt |
| `from` | mesh id of the sender |
| `nodeId`, `seq`, `boot` | copied from the payload |
| `hops` | hop depth from the topology at that moment |
| `parse_ok` | 1 if JSON parsed, 0 if not (count malformed messages) |
| `bytes_in` | payload length |
| `mt_rx` | mesh time at receipt, if used |

**On every forward attempt** (one row per protocol and destination):

| Column | Meaning |
|---|---|
| `nodeId`, `seq` | which reading |
| `proto` | MQTT, HTTP or CoAP |
| `dest` | local or AWS |
| `t_start`, `t_end` | `millis()` before sending and when the ACK or status arrived |
| `result` | MQTT publish return or PUBACK, HTTP status, CoAP response code, timeout |
| `retries` | attempts before success |
| `bytes_out` | application bytes sent |
| `tls_ms` | TLS handshake time for new AWS connections |
| `queued` | 1 if stored instead of sent |

**State events** (one row each, with `millis()` and UTC):
- Wi-Fi or Internet down and up, MQTT disconnect and reconnect, with the reason code.
- Offline storage: `qdepth` (readings waiting), write time, write failures, free space.
- Flush: start, end, number uploaded, order, duplicates sent.
- Gateway reboot: reset reason, uptime, `heap` minimum.
- Every 60 s: free heap, queue depth, number of nodes in the registry, Wi-Fi RSSI to the router.

## 3. Broker, Node-RED, database and AWS: timestamps to capture

| Stage | How |
|---|---|
| Broker receipt | Node-RED adds `msg.t_broker = Date.now()` in the first node of each flow (MQTT, HTTP, CoAP), tagged by protocol |
| Node-RED done | `msg.t_nr` just before the InfluxDB output |
| Database write | store `t_gw_rx`, `t_broker` and `t_nr` as fields next to the reading; the database `_time` gives the write time |
| AWS broker receipt | an IoT rule with `timestamp()` and `seq`, `nodeId` forwarded to a log (S3 or CloudWatch); say whether the measurement ends at broker receipt or after the rule |

Also log the clock offset: once per run have the gateway send its UTC time to Node-RED (HTTP) and store the difference, so delay figures can state their error.

## 4. Things the firmware cannot log (record by hand or with instruments)

| Item | Tool |
|---|---|
| Current and energy per role (leaf, relay, root with display) | INA226 or similar, raw trace saved, sample rate and supply voltage noted |
| Battery runtime | battery model and capacity, charge procedure, load, cutoff |
| Placement, distances, obstructions, Wi-Fi channel environment | a sketch or table per run |
| Analogue sensor accuracy and noise | reference thermometer readings at the same time |
| Time to add a sensor, lines changed, first-try success | stopwatch plus `git diff --stat` |
| Student task time, help requests, errors | observer sheet |
| Bytes on the wire per protocol | Wireshark capture at the gateway |

## 5. What each metric is computed from

| Metric | Computed from |
|---|---|
| Delivery ratio per node | unique `seq` received divided by (max `seq` - min `seq` + 1) within one `boot` |
| Loss bursts, duplicates | gaps and repeats in `seq` |
| Restarts | changes in `boot` |
| Valid-reading share | bits in `v` |
| Sample period and jitter | `ms` differences |
| Mesh-hop delay | `mt_rx` - `mt`, or the library delay calls (choose before the run) |
| Gateway to broker to database delay | `t_end`, `t_broker`, `t_nr`, database time, with the clock-offset error stated |
| Freshness | age of the last valid sample at the display (`millis()` now - `rx_ms`) |
| Reconnection time | first valid row after a down event minus the down event |
| Outage loss and lag | readings generated during the outage, readings stored, readings uploaded, upload time |
| Protocol latency, success rate | `t_end` - `t_start` and `result` per protocol and payload size |
| Memory per protocol | `heap` for each protocol mode |
| Throughput | `bytes_out` per second |
| Uptime | planned duration minus outage and restart time |
| Hop depth effect | `hops` against delay and delivery ratio |
| Coverage matrix pass | delivery ratio at or above the threshold you set, per combination |

## 6. Decisions to make before the first measured run
1. Delay method for the mesh hop (library delay calls, shared mesh time, or none).
2. Pass threshold for the coverage matrix (for example delivery ratio of at least 95 %).
3. Payload sizes and sample interval for the protocol tests.
4. Where the gateway keeps readings during an outage, and its capacity.
5. Run length and the number of repetitions per condition.

Tip: start every run with a `run_id` line (date, firmware commit, library versions, node count, topology) so each log file is self-describing.
