# GPU check, 2026-12-29: each setup replayed on its own recorded traffic

H200 (Nebius spot), gpt-oss-20b, engine at `7c1099b` (PR #73), 64 sequences, 32 in flight.
`bench/gpu-check/run.sh C1` through Whetstone's `lab vm`. "Simulator" is the search's own run of the trace,
with the step costs learned under the default setup. "Replay" sends each request when the GPU received it
under that setup, with the step costs learned under that setup.

| Traffic | Setup | Tokens/s: simulator / GPU | First token p90 (ms): simulator / replay / GPU | Token gap p90 (ms): simulator / replay / GPU |
|---|---|---|---|---|
| chat | default | 2214 / 2235 | 618 / 527 / 573 | 12.8 / 12.7 / 12.5 |
| chat | rare-admit | 2262 / 2207 | 527 / 347 / 295 | 11.2 / 14.5 / 12.3 |
| chat | no-reserve | 2214 / 2231 | 618 / 577 / 575 | 12.8 / 12.8 / 12.6 |
| chat | plan-decodes-first | 2214 / 2237 | 618 / 528 / 520 | 12.8 / 12.7 / 12.5 |
| chat | short-first | 2214 / 2234 | 633 / 529 / 518 | 12.8 / 12.7 / 12.6 |
| chat | small-steps | 2139 / 2205 | 685 / 575 / 552 | 14.0 / 13.4 / 13.1 |
| chat | small-prompts | 2102 / 2180 | 818 / 655 / 654 | 14.0 / 13.0 / 12.8 |
| batch | default | 2130 / 2119 | 1726 / 1630 / 1634 | 14.3 / 13.8 / 14.2 |
| batch | no-reserve | 2130 / 2120 | 1726 / 1744 / 1760 | 14.3 / 14.2 / 14.2 |
| batch | short-first | 2130 / 2119 | 1726 / 1753 / 1760 | 14.3 / 13.8 / 14.2 |
| batch | plan-decodes-first | 2128 / 2115 | 1726 / 1750 / 1752 | 14.1 / 13.8 / 14.0 |
| batch | small-steps | 2100 / 2067 | 1897 / 1929 / 1963 | 14.5 / 14.1 / 14.5 |
| batch | rare-admit | 1998 / 1970 | 2507 / 2501 / 2557 | 14.7 / 15.7 / 14.7 |
| batch | small-prompts | 1960 / 1933 | 2322 / 2327 / 2422 | 15.2 / 15.6 / 15.2 |

A replay's throughput follows the GPU's by construction and is left out.

The replay's first-token p90 is within 52 ms of the GPU's on chat and within 4% on batch, for every setup.
The simulator still places `rare-admit` first on chat (2.2% above default); the GPU has it 1.2% below.

The chat recordings were also replayed with the default setup's step costs. The time from a simulated
answer to the session's next recorded request, less the 500 ms the client waits, is then:

| Setup | Median (ms) | Mean (ms) |
|---|---|---|
| default | 7 | 7 |
| rare-admit | 50 | 53 |
| small-steps | -10 | -39 |
| small-prompts | -17 | -51 |

With the default setup's costs the simulator answers about on time under default, about 50 ms early under
`rare-admit` and 40 to 50 ms late under the two setups that split prompts. The simulated client's waves are
close to the GPU's in size and spread. Whether the step costs learned under each setup differ was not
measured: this run did not keep them.

## Step costs learned under each setup

The same check at `1e3325c` (PR #75), which keeps the costs learned under each setup. Milliseconds a step
takes, by tokens:

| Chat setup | Tokens/s | Prompt tokens: ms | Decode tokens: ms |
|---|---|---|---|
| default | 2236 | 148: 9.3, 351: 11.9, 639: 18.3, 1851: 48.2 | 1: 2.4, 4: 3.8, 13: 5.0, 31: 6.9 |
| rare-admit | 2204 | 148: 6.7, 311: 10.9, 667: 18.4, 1786: 46.0 | 1: 2.5, 7: 4.2, 13: 5.0, 24: 6.9 |
| small-steps | 2205 | 158: 7.9, 359: 12.1, 970: 25.0 | 1: 2.4, 4: 3.7, 13: 4.9, 29: 6.9 |
| small-prompts | 2172 | 150: 7.9, 493: 14.4 | 1: 2.4, 3: 3.6, 12: 4.9, 29: 6.9 |

Decode costs are the same under every setup, and prompt costs agree within 10% except near 150 tokens
(9.3 ms under default, 6.7 to 7.9 under the others). The costs do not explain the simulator's error on
`rare-admit`.

Across the three GPU runs of this date the default setup scored 2236, 2235 and 2236 on chat and `rare-admit`
2211, 2207 and 2204. The simulator's own run is within 3.6% of the GPU's throughput for every chat setup, and
the chat setups other than `small-prompts` are within 1.6% of each other on the GPU.
