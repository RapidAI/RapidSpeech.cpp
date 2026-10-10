# Benchmark datasets

Fixed inputs — never change these files in place; add new ones with new names
so old results stay comparable.

| File | Content | Use |
| --- | --- | --- |
| `zh-news-15s.wav` | 15.10s Mandarin news read, 16 kHz mono 16-bit | ASR default input |
| `zh-sentences.txt` | 4 Mandarin sentences (short/long/numbers/code-switch) | TTS default input |

The reference transcript for `zh-news-15s.wav` (for eyeballing correctness;
WER/CER scoring is future work):

> 国家发展改革委等部门发布关于开展重点行业节能降碳改造攻坚三年行动的通知。
> 通知提出，重点行业能源消耗和二氧化碳排放的规模大、强度高。
