# DeepSeek cost record

The Step 4 experiment ledger recorded 55 live requests against the existing authorized DeepSeek account. All 55 reported usage. The record includes pilot attempts, probes, successful and failed tasks, the video follow-up, baseline comparisons, repair and the browser session.

| Usage | Count |
| --- | ---: |
| Input | 126,374 |
| Cache-hit input | 31,232 |
| Cache-miss input | 95,142 |
| Output | 13,338 |
| Reasoning tokens reported within output | 147 |
| Total | 139,712 |

Peak-rate estimate **¥0.29823728**. Pilot ¥0.17232448 and benchmark ¥0.12591280. Remaining authorized budget under the conservative estimate **¥29.70176272**. The estimate uses ¥0.04/¥2/¥8 per million cache-hit input, cache-miss input and output tokens. DeepSeek may charge lower off-peak rates. The account billing statement was outside this review. [DeepSeek pricing](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/) · [Usage summary](../benchmarks/results/online-budget.json)

The private experiment ledger stays under `var/step4/`. Request identifiers, task identifiers and estimates are available there without recording prompt bodies, media, API keys or reasoning content.
