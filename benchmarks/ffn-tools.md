# „NeuralForge“ ir kiti „Apple Silicon“ mokymo įrankiai

2026-12-16 · „Apple M3 Ultra“ · „Stories110M“ · [Fiksuoti QKV](ffn-qkv.md)

[Suvestinė](ffn-tools-2026-12-16-summary.csv) · [Poriniai skirtumai](ffn-tools-2026-12-16-pairs.csv) · [Gradientai](ffn-tools-2026-12-16-gradients.csv) · [Žali duomenys](ffn-tools-2026-12-16.csv) · [Skaitikliai ir prognozės](ffn-tools-2026-12-16.txt)

**Šiame FFN mokymo bandyme „NeuralForge“ buvo 1,08 karto spartesnis už „MLX-LM“ modelio realizaciją ir 1,78 karto spartesnis už „PyTorch MPS“.** Optimizuotas MLX vienas pasiekė panašią spartą. Atsakymai ir teisingų prognozių skaičiai sutapo. Geresnės atsakymų kokybės šie duomenys nerodo.

## Sparta ir energija su tais pačiais svoriais

| Variantas | Žingsnis, ms | Žetonų/s | mJ/žetoną | 288 žingsniai, s | Energija, J |
|---|---:|---:|---:|---:|---:|
| Optimizuotas MLX | 18,131 | 14 120 | 7,850 | 5,222 | 578,77 |
| „NeuralForge“ su fiksuotais QKV | 18,182 | 14 080 | 7,766 | 5,236 | 572,59 |
| „MLX-LM“ modelis | 19,655 | 13 024 | 8,057 | 5,661 | 594,06 |
| „PyTorch MPS“ | 32,443 | 7 891 | 10,052 | 9,344 | 741,08 |

Prieš „MLX-LM“ žingsnis sutrumpėjo 7,50 %, energijos suma sumažėjo 3,61 %. Prieš „PyTorch MPS“ atitinkamai 43,96 % ir 22,74 %. Abi metrikos abiem atvejais geresnės visose 8 porose. Tarp šių realizacijų skiriasi ir operacijų sujungimas, skaičiavimo grafas bei optimizatoriaus vykdymas. Visos persvaros priskirti ANE negalima.

Prieš optimizuotą MLX „NeuralForge“ užtruko **0,28 % ilgiau** ir naudojo **1,07 % mažiau energijos**. Laikas geresnis 3 iš 8 porų, energija 5 iš 8. Tai silpnas skirtumas. [Atskirame 18 porų bandyme](ffn-qkv.md) tiesiogiai palygintas svorių perkėlimas į ANE programą, išlaikant tą patį GPU kodą.

Tai atskiras paleidimas. Kiekvienoje iš 8 serijų visi keturi režimai vykdyti kaitaliojant eilę, po tris sekas iš 12 žingsnių po 256 žetonus. Vienam režimui teko 73 728 apdoroti žetonai. Visos sekos pradedamos nuo tų pačių svorių ir nulinės optimizatoriaus būsenos. Pasiruošimas, būsenos atkūrimas ir patikros vyksta už laikmačio ribų. Įtrauktas visų GPU darbų užbaigimas po kiekvienos sekos. Energija pagal visos sistemos CPU, GPU, ANE ir DRAM skaitiklius. Per tris pauzes jų galios suma buvo 8,35, 11,53 ir 7,17 W. Šie skaičiai taikomi mokymui. Generavimo delsa nematuota.

## Ar atsakymai geresni

Visiems modeliams po 12 atnaujinimų naudotas tas pats CPU FP32 vertinimas. Pagrindinėje imtyje visi teisingai nuspėjo 799 iš 1 024 žetonų. Papildomuose 32 atskiruose languose iš paskutinio duomenų ketvirčio visi teisingai nuspėjo **6 432 iš 8 192**. Kiekvienoje iš šių 8 192 pozicijų visų keturių realizacijų pasirinktas žetonas sutapo. Iš viso teisingi 7 231 iš 9 216. Tai atskiri nuo šio bandymo mokymo langai, tačiau pirminio modelio mokymo duomenų persidengimas nežinomas.

| Variantas | Didžiausia gradientų L2 prieš MLX | NLL, 1 024 žetonai | NLL, 8 192 žetonai | Pasirinkimai | Vienodi tęsiniai |
|---|---:|---:|---:|---:|---:|
| Optimizuotas MLX | Atskaitos taškas | 0,662116709 | 0,703483408 | 6/8 | 4/4 |
| „NeuralForge“ | 0,190489 % | 0,662116825 | 0,703483405 | 6/8 | 4/4 |
| „MLX-LM“ | 0,000315 % | 0,662116702 | 0,703483411 | 6/8 | 4/4 |
| „PyTorch MPS“ | 0,017583 % | 0,662116760 | 0,703483459 | 6/8 | 4/4 |

Visiems trims kandidatams tikrintos 36 FFN gradientų matricos kiekvienoje iš 12 vienodų optimizuoto MLX būsenų. Visos 1 296 patikros tilpo į 0,5 % ribą. Su ANE skirtumas nuo FP32 kontrolės didžiausias. Pagrindinė NLL visiems nežymiai padidėjo nuo 0,661987213. Visuose variantuose teisingi šeši angliški pasirinkimai, klaidingi abu lietuviški. Keturių pratęsimų po 16 žetonų tekstas sutapo žetonas į žetoną. Vien šis bandymas neparodo ilgalaikio mokymo, lietuviškų atsakymų kokybės ar kitų modelių rezultatų.

## Ką leidžia palyginti šis bandymas

[Modelių adapteriai](ffn_tool_models.py) ir [matavimo programa](ffn_tool_compare.py) naudoja tą patį pradinį modelį, žetonus, priežastinę dėmesio kaukę, tradicinį RoPE, RMSNorm ir susietus įterpinių bei klasifikatoriaus svorius. Visais atvejais atnaujinamos visų 12 sluoksnių FFN matricos, iš viso 56 623 104 parametrai. Naudojamas „Adam“, mokymosi sparta 0,00001, β₁ = 0,9, β₂ = 0,999, ε = 10⁻⁸. Modeliai ir duomenys iš kompiuterio nesiunčiami.

- **„NeuralForge“** naudoja kompiliuojamą asinchroninį MLX grafą, bendrus „Metal“ ir ANE buferius, FP16 lentelę ir vieną ANE konvoliuciją pirmo sluoksnio QKV. Toliau skaičiuojama GPU su FP32 svoriais.
- **Optimizuotas MLX** naudoja tą patį MLX grafą su sujungtomis QKV bei W1/W3 projekcijomis. Visos projekcijos atliekamos GPU. Šis variantas leidžia atskirti paties ANE indėlį nuo likusių optimizacijų.
- **„MLX-LM“** naudoja oficialią `mlx_lm.models.llama.Model` realizaciją su atskiromis projekcijomis ir tuo pačiu kompiliuojamu FFN atnaujinimu kaip MLX. Taip patikrinamas konkretaus modelio skaičiavimo būdas. Į bandymą nepatenka „MLX-LM“ CLI, įkėlimo ir adapterių mokymo sąnaudos.
- **„PyTorch MPS“** naudoja FP32, sujungtas QKV bei W1/W3 projekcijas, „PyTorch“ SDPA, kryžminę entropiją, automatinį diferencijavimą ir `torch.optim.Adam`. MPS operacijų automatinis perkėlimas į CPU išjungtas. Naudotas įprastas vykdymas be `torch.compile`.

## Kodėl pasirinkti šie įrankiai

Atrinkti plačiai naudojami projektai, aktualūs „Mac“ modelių mokymui arba pritaikymui. Orientyras yra apytikslis viešų „GitHub“ žvaigždučių skaičius peržiūros metu. Jis rodo bendruomenės susidomėjimą, iš jo negalima nustatyti rinkos dalies ar atsakymų kokybės.

| Projektas | Paskirtis ir skirtumas |
|---|---|
| [„PyTorch“](https://github.com/pytorch/pytorch) · apie 106 tūkst. | [MPS](https://docs.pytorch.org/docs/2.15/notes/mps.html) leidžia vykdyti „PyTorch“ GPU operacijas „Mac“ kompiuteriuose. Vietinis bandymas apima vieną konkrečią FP32 realizaciją. |
| [„Unsloth“](https://github.com/unslothai/unsloth) · apie 84 tūkst. | [„Mac“ įrankiai](https://unsloth.ai/docs/get-started/install/mac) padeda pasirinkti, paleisti ir mokyti modelius. Šiame palyginime tiesiogiai nematuoti. |
| [MLX](https://github.com/ml-explore/mlx) · apie 29,5 tūkst. | Bendroji atmintis, automatinis diferencijavimas ir skaičiavimo grafo optimizavimas. „NeuralForge“ šiuo pagrindu papildomai valdo pirmos projekcijos darbą ANE. |
| [„Hugging Face PEFT“](https://github.com/huggingface/peft) · apie 22 tūkst. | [PEFT](https://huggingface.co/docs/peft/en/index) leidžia pritaikyti modelį mokant mažą parametrų dalį. LoRA keistų užduotį ir optimizatoriaus atmintį. Šių metodų spartos ir atsakymų viršenybė šiame bandyme nevertinta. |
| [„MLX-LM“](https://github.com/ml-explore/mlx-lm) · apie 8 tūkst. | [Mokymo priemonės](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md) apima LoRA, QLoRA, DoRA bei visų svorių atnaujinimą. Čia naudojama tik „Llama“ modelio realizacija su vienodu FFN mokymu. |

[„llama.cpp“](https://github.com/ggml-org/llama.cpp) dažnai pasirenkamas lokaliam atsakymų generavimui. Generavimo žetonų per sekundę negalima lyginti su mokymo sparta, į kurią įeina ir gradientai bei optimizatoriaus žingsnis.

## Atkartojimas

Naudotos vietinės „Python“ 3.14.10, MLX 0.32.3, „MLX-LM“ 0.32.2, „PyTorch“ 2.15.0 ir „NumPy“ 2.5.5 versijos. Papildomi paketai įdiegti atskiruose `benchmarks/build` kataloguose. Įprastas mokymo kodas, pradinis modelis ir žetonų failai nepakeisti. Esamus matavimus patikrina `python3 -B benchmarks/ffn_tool_summary.py`.

```sh
set -eu
make -C benchmarks apple
uv pip install --only-binary=:all: --target benchmarks/build/qkv-torch --python python3 torch==2.15.0 numpy==2.5.5
uv pip install --only-binary=:all: --target benchmarks/build/qkv-mlx-lm --python python3 mlx-lm==0.32.2 mlx==0.32.3
out=$(mktemp -d benchmarks/build/tools.XXXXXX)
python3 -B benchmarks/ffn_tool_compare.py --smoke > "$out/smoke.csv" 2> "$out/smoke.txt"
python3 -B benchmarks/ffn_tool_compare.py > "$out/run.csv" 2> "$out/run.txt"
python3 -B benchmarks/ffn_tool_summary.py "$out/run"
```
