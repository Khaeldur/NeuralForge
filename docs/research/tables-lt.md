# 18 modelių · teoriniai scenarijai

2026-12-16 · Kiekviena modelio nuoroda veda į matmenų šaltinį. Visų eilučių skaičiai apskaičiuoti. Vienintelis laiko atskaitos taškas yra „Stories110M“ bandymas su optimizuotu MLX.

[Prielaidos ir interpretacija](modeliai-lt.md) · [CSV](scenarios.csv) · [Python](calculate.py) · [config](models.csv)

## 1. Kiek GiB užima svoriai ir mokymo būsena

96 GiB įrenginiui pasirinktas 72 GiB biudžetas. Liko 24 GiB sistemai, aktyvacijoms, laikinoms kopijoms ir vykdymo aplinkai. Tai prielaida. Atminties pikas neišmatuotas. LoRA taikoma visoms trims kiekvieno FFN matricoms, rangas 16. 4 bitų variante dalis svorių lieka FP16.

| Modelis | Param. mlrd. | Visi FP32 | FFN FP32 | LoRA 16-bit | LoRA 4-bit | LoRA mln. |
|---|---:|---:|---:|---:|---:|---:|
| [Qwen3 0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/raw/main/config.json) | 0,60 | 8,88 | 5,17 | 1,19 | 0,60 | 5,51 |
| [TinyLlama 1.1B Chat v1.0](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0/blob/main/config.json) | 1,10 | 16,39 | 12,61 | 2,17 | 0,87 | 8,11 |
| [Llama 3.2 1B](https://huggingface.co/unsloth/Llama-3.2-1B/raw/main/config.json) | 1,24 | 18,42 | 13,60 | 2,42 | 1,12 | 7,86 |
| [SmolLM2 1.7B](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B/raw/main/config.json) | 1,71 | 25,50 | 19,88 | 3,36 | 1,21 | 11,80 |
| [Qwen3 1.7B](https://huggingface.co/Qwen/Qwen3-1.7B/raw/main/config.json) | 1,72 | 25,64 | 18,22 | 3,37 | 1,48 | 11,01 |
| [Llama 3.2 3B](https://huggingface.co/unsloth/Llama-3.2-3B/raw/main/config.json) | 3,21 | 47,87 | 35,59 | 6,21 | 2,44 | 15,14 |
| [Qwen3 4B](https://huggingface.co/Qwen/Qwen3-4B/raw/main/config.json) | 4,02 | 59,94 | 45,04 | 7,81 | 2,94 | 21,23 |
| [Mistral 7B v0.3](https://huggingface.co/mistralai/Mistral-7B-v0.3/blob/main/config.json) | 7,25 | 108,00 | 90,00 | 13,92 | 4,58 | 28,31 |
| [Llama 3.1 8B](https://huggingface.co/unsloth/Llama-3.1-8B/raw/main/config.json) | 8,03 | 119,66 | 92,92 | 15,38 | 6,04 | 28,31 |
| [Ministral 8B 2410](https://huggingface.co/mistralai/Ministral-8B-Instruct-2410/raw/main/config.json) | 8,02 | 119,50 | 90,63 | 15,36 | 6,06 | 28,31 |
| [Qwen3 8B](https://huggingface.co/Qwen/Qwen3-8B/raw/main/config.json) | 8,19 | 122,05 | 91,26 | 15,68 | 6,38 | 28,31 |
| [Mistral NeMo 12B](https://huggingface.co/mistralai/Mistral-Nemo-Base-2407/blob/main/config.json) | 12,25 | 182,51 | 144,06 | 23,37 | 8,77 | 37,36 |
| [Qwen3 14B](https://huggingface.co/Qwen/Qwen3-14B/raw/main/config.json) | 14,77 | 220,06 | 174,55 | 28,15 | 10,46 | 43,25 |
| [Mistral Small 24B 2501](https://huggingface.co/mistralai/Mistral-Small-24B-Base-2501/blob/main/config.json) | 23,57 | 351,26 | 312,81 | 44,99 | 15,23 | 72,74 |
| [Qwen3 32B](https://huggingface.co/Qwen/Qwen3-32B/raw/main/config.json) | 32,76 | 488,19 | 403,30 | 62,43 | 20,65 | 94,37 |
| [Llama 3.1 70B](https://huggingface.co/unsloth/Llama-3.1-70B/blob/main/config.json) | 70,55 | 1051,33 | 892,83 | 133,53 | 41,89 | 141,56 |
| [Mistral Large 2411](https://huggingface.co/mistralai/Mistral-Large-Instruct-2411/blob/main/config.json) | 122,61 | 1827,03 | 1496,26 | 230,96 | 67,89 | 173,02 |
| [Llama 3.1 405B Instruct](https://huggingface.co/mlx-community/Meta-Llama-3.1-405B-Instruct-8bit/blob/main/config.json) | 405,85 | 6047,69 | 5197,42 | 762,24 | 224,52 | 421,13 |

## 2. Kiek iš 18 modelių telpa pagal būsenos dydį

75 % atminties biudžetas. Skaičiuojamos tik pasirinktos konfigūracijos. Modelių paleidimas ir ANE suderinamumas nepatikrinti.

| GiB | Biudžetas | full32 | ffn32 | lora16 | lora4 |
|---|---:|---:|---:|---:|---:|
| 16 | 12,00 | 1 | 1 | 7 | 13 |
| 24 | 18,00 | 2 | 3 | 11 | 14 |
| 32 | 24,00 | 3 | 5 | 12 | 15 |
| 36 | 27,00 | 5 | 5 | 12 | 15 |
| 48 | 36,00 | 5 | 6 | 13 | 15 |
| 64 | 48,00 | 6 | 7 | 14 | 16 |
| 96 | 72,00 | 7 | 7 | 15 | 17 |
| 128 | 96,00 | 7 | 11 | 15 | 17 |
| 192 | 144,00 | 11 | 11 | 16 | 17 |
| 256 | 192,00 | 12 | 13 | 16 | 17 |
| 512 | 384,00 | 14 | 14 | 17 | 18 |

## 3. Darbo apimtis ir ANE išvestis

Valandos milijonui žetonų, jei santykinis našumas būtų 1× ir pakaktų atminties. Skaičiai apima ir konfigūracijas, kurios šiam kompiuteriui per didelės. Paskutinis stulpelis rodo galimą pirmo sluoksnio išvesties apimties sumažėjimą vietoje glaustų Q, K ir V grąžinant tik dėmesio rezultatą. Tai geometrija, spartos pokytis nežinomas.

| Modelis | full32 h | ffn32 h | lora16 h | lora4 h | Išvestis mažesnė |
|---|---:|---:|---:|---:|---:|
| Qwen3 0.6B | 0,13 | 0,10 | 0,09 | 0,09 | 50,0% |
| TinyLlama 1.1B Chat v1.0 | 0,22 | 0,20 | 0,15 | 0,15 | 20,0% |
| Llama 3.2 1B | 0,25 | 0,22 | 0,17 | 0,17 | 33,3% |
| SmolLM2 1.7B | 0,35 | 0,32 | 0,24 | 0,24 | 66,7% |
| Qwen3 1.7B | 0,36 | 0,31 | 0,24 | 0,24 | 50,0% |
| Llama 3.2 3B | 0,66 | 0,59 | 0,44 | 0,44 | 40,0% |
| Qwen3 4B | 0,83 | 0,74 | 0,56 | 0,56 | 33,3% |
| Mistral 7B v0.3 | 1,46 | 1,36 | 0,98 | 0,98 | 33,3% |
| Llama 3.1 8B | 1,54 | 1,41 | 1,03 | 1,03 | 33,3% |
| Ministral 8B 2410 | 1,54 | 1,39 | 1,03 | 1,03 | 33,3% |
| Qwen3 8B | 1,56 | 1,41 | 1,04 | 1,04 | 33,3% |
| Mistral NeMo 12B | 2,37 | 2,18 | 1,59 | 1,59 | 33,3% |
| Qwen3 14B | 2,87 | 2,64 | 1,92 | 1,92 | 28,6% |
| Mistral Small 24B 2501 | 4,68 | 4,48 | 3,13 | 3,13 | 33,3% |
| Qwen3 32B | 6,56 | 6,08 | 4,40 | 4,40 | 20,0% |
| Llama 3.1 70B | 14,22 | 13,30 | 9,51 | 9,51 | 20,0% |
| Mistral Large 2411 | 24,99 | 22,97 | 16,69 | 16,69 | 14,3% |
| Llama 3.1 405B Instruct | 82,40 | 77,31 | 55,02 | 55,02 | 11,1% |

## 4. Sąlyginė tikimybė tilpti į terminą

Tarkime, kad vienodai tikėtina kiekviena iš dešimties užduočių nuo 1 iki 10 mln. žetonų kas milijoną. Lentelėse pateikiama laiku baigiamų užduočių dalis, jei vykdymas įmanomas ir pasiekiamas nurodytas našumas. Brūkšnys reiškia viršytą 72 GiB būsenos biudžetą. 100 % apima tik šias dešimt užduočių. Realios sėkmės, kokybės ar pagreitėjimo tikimybė nežinoma.
### full32

| Modelis | 8 h · 0,5× | 8 h · 1,0× | 8 h · 2,0× | 24 h · 0,5× | 24 h · 1,0× | 24 h · 2,0× |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3 0.6B | 100% | 100% | 100% | 100% | 100% | 100% |
| TinyLlama 1.1B Chat v1.0 | 100% | 100% | 100% | 100% | 100% | 100% |
| Llama 3.2 1B | 100% | 100% | 100% | 100% | 100% | 100% |
| SmolLM2 1.7B | 100% | 100% | 100% | 100% | 100% | 100% |
| Qwen3 1.7B | 100% | 100% | 100% | 100% | 100% | 100% |
| Llama 3.2 3B | 60% | 100% | 100% | 100% | 100% | 100% |
| Qwen3 4B | 40% | 90% | 100% | 100% | 100% | 100% |
| Mistral 7B v0.3 | — | — | — | — | — | — |
| Llama 3.1 8B | — | — | — | — | — | — |
| Ministral 8B 2410 | — | — | — | — | — | — |
| Qwen3 8B | — | — | — | — | — | — |
| Mistral NeMo 12B | — | — | — | — | — | — |
| Qwen3 14B | — | — | — | — | — | — |
| Mistral Small 24B 2501 | — | — | — | — | — | — |
| Qwen3 32B | — | — | — | — | — | — |
| Llama 3.1 70B | — | — | — | — | — | — |
| Mistral Large 2411 | — | — | — | — | — | — |
| Llama 3.1 405B Instruct | — | — | — | — | — | — |

### ffn32

| Modelis | 8 h · 0,5× | 8 h · 1,0× | 8 h · 2,0× | 24 h · 0,5× | 24 h · 1,0× | 24 h · 2,0× |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3 0.6B | 100% | 100% | 100% | 100% | 100% | 100% |
| TinyLlama 1.1B Chat v1.0 | 100% | 100% | 100% | 100% | 100% | 100% |
| Llama 3.2 1B | 100% | 100% | 100% | 100% | 100% | 100% |
| SmolLM2 1.7B | 100% | 100% | 100% | 100% | 100% | 100% |
| Qwen3 1.7B | 100% | 100% | 100% | 100% | 100% | 100% |
| Llama 3.2 3B | 60% | 100% | 100% | 100% | 100% | 100% |
| Qwen3 4B | 50% | 100% | 100% | 100% | 100% | 100% |
| Mistral 7B v0.3 | — | — | — | — | — | — |
| Llama 3.1 8B | — | — | — | — | — | — |
| Ministral 8B 2410 | — | — | — | — | — | — |
| Qwen3 8B | — | — | — | — | — | — |
| Mistral NeMo 12B | — | — | — | — | — | — |
| Qwen3 14B | — | — | — | — | — | — |
| Mistral Small 24B 2501 | — | — | — | — | — | — |
| Qwen3 32B | — | — | — | — | — | — |
| Llama 3.1 70B | — | — | — | — | — | — |
| Mistral Large 2411 | — | — | — | — | — | — |
| Llama 3.1 405B Instruct | — | — | — | — | — | — |

### lora16

| Modelis | 8 h · 0,5× | 8 h · 1,0× | 8 h · 2,0× | 24 h · 0,5× | 24 h · 1,0× | 24 h · 2,0× |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3 0.6B | 100% | 100% | 100% | 100% | 100% | 100% |
| TinyLlama 1.1B Chat v1.0 | 100% | 100% | 100% | 100% | 100% | 100% |
| Llama 3.2 1B | 100% | 100% | 100% | 100% | 100% | 100% |
| SmolLM2 1.7B | 100% | 100% | 100% | 100% | 100% | 100% |
| Qwen3 1.7B | 100% | 100% | 100% | 100% | 100% | 100% |
| Llama 3.2 3B | 80% | 100% | 100% | 100% | 100% | 100% |
| Qwen3 4B | 70% | 100% | 100% | 100% | 100% | 100% |
| Mistral 7B v0.3 | 40% | 80% | 100% | 100% | 100% | 100% |
| Llama 3.1 8B | 30% | 70% | 100% | 100% | 100% | 100% |
| Ministral 8B 2410 | 30% | 70% | 100% | 100% | 100% | 100% |
| Qwen3 8B | 30% | 70% | 100% | 100% | 100% | 100% |
| Mistral NeMo 12B | 20% | 50% | 100% | 70% | 100% | 100% |
| Qwen3 14B | 20% | 40% | 80% | 60% | 100% | 100% |
| Mistral Small 24B 2501 | 10% | 20% | 50% | 30% | 70% | 100% |
| Qwen3 32B | 0% | 10% | 30% | 20% | 50% | 100% |
| Llama 3.1 70B | — | — | — | — | — | — |
| Mistral Large 2411 | — | — | — | — | — | — |
| Llama 3.1 405B Instruct | — | — | — | — | — | — |

### lora4

| Modelis | 8 h · 0,5× | 8 h · 1,0× | 8 h · 2,0× | 24 h · 0,5× | 24 h · 1,0× | 24 h · 2,0× |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3 0.6B | 100% | 100% | 100% | 100% | 100% | 100% |
| TinyLlama 1.1B Chat v1.0 | 100% | 100% | 100% | 100% | 100% | 100% |
| Llama 3.2 1B | 100% | 100% | 100% | 100% | 100% | 100% |
| SmolLM2 1.7B | 100% | 100% | 100% | 100% | 100% | 100% |
| Qwen3 1.7B | 100% | 100% | 100% | 100% | 100% | 100% |
| Llama 3.2 3B | 80% | 100% | 100% | 100% | 100% | 100% |
| Qwen3 4B | 70% | 100% | 100% | 100% | 100% | 100% |
| Mistral 7B v0.3 | 40% | 80% | 100% | 100% | 100% | 100% |
| Llama 3.1 8B | 30% | 70% | 100% | 100% | 100% | 100% |
| Ministral 8B 2410 | 30% | 70% | 100% | 100% | 100% | 100% |
| Qwen3 8B | 30% | 70% | 100% | 100% | 100% | 100% |
| Mistral NeMo 12B | 20% | 50% | 100% | 70% | 100% | 100% |
| Qwen3 14B | 20% | 40% | 80% | 60% | 100% | 100% |
| Mistral Small 24B 2501 | 10% | 20% | 50% | 30% | 70% | 100% |
| Qwen3 32B | 0% | 10% | 30% | 20% | 50% | 100% |
| Llama 3.1 70B | 0% | 0% | 10% | 10% | 20% | 50% |
| Mistral Large 2411 | 0% | 0% | 0% | 0% | 10% | 20% |
| Llama 3.1 405B Instruct | — | — | — | — | — | — |
