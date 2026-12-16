# Ar 96 GiB „Mac“ galėtų per naktį pritaikyti 70 mlrd. parametrų modelį?

„NeuralForge“ tyrimas · 2026 m. gruodžio 16 d. · [Projektas](https://github.com/Khaeldur/NeuralForge) · [Visos 18 konfigūracijų](tables-lt.md)

**Milijonui žetonų per aštuonias valandas reikia bent 34,73 žetono per sekundę.** Pagal mūsų skaičiavimą „Llama 3.1 70B“ su 4 bitų pagrindu ir mažais mokomais priedais galėtų užimti apie 41,9 GiB nuolatinės atminties. Laiko skaičiavimas duoda apie 29 žetonus per sekundę. Įdomiausia patikrinti, ar tikras mokymo žingsnis pasiektų trūkstamus 5–6 žetonus per sekundę ir kiek papildomos atminties jam prireiktų.

**70B čia yra hipotezė.** Bandymą su „Apple Neural Engine“ (ANE) ir grafikos procesoriumi atlikome su „Stories110M“. Toliau skaičiuojame, ką kainuotų pritaikyti jau išmokytą modelį naujiems tekstams. Sukurti 70B modelį nuo nulio reikėtų visai kito duomenų ir skaičiavimų biudžeto.

## Kas jau pavyko su ANE

Per ankstesnį atskirą eksperimentą du FFN svorių gradientus dW1 ir dW3 sujungėme į vieną ANE kvietimą kiekvienai grupei ir pašalinome CPU transponavimą. Vienos įvesties FFN skaičiavimas sutrumpėjo nuo 7,868 iki 6,990 ms. Vėliau fiksuotus pirmo sluoksnio QKV svorius perkėlėme į pačią ANE programą. Dvylikos įvesties buferių apimtis sumažėjo 40,5 MiB. Šie matavimai gauti skirtinguose bandymuose, todėl jų sutaupymų nesumuojame.

Naujausiame bandyme „Metal“ atrenka įvestį. Viena ANE programa apskaičiuoja pirmo sluoksnio Q, K, V projekcijas, Q ir K pozicinį posūkį bei priežastinį dėmesį. GPU per bendrą „IOSurface“ gauna vieną FP16 rezultatą. Išvesties apimtis sumažėjo nuo 1 152 iki 384 KiB per žingsnį. Išvesties projekciją Wₒ palikome GPU. Likę 11 sluoksnių, atgalinė eiga bei „Adam“ taip pat vykdomi per MLX. Mokėme 56 623 104 FFN svorius. Tiesioginei ANE prieigai naudojamos privačios „Apple“ sąsajos.

### Vienodi duomenys, 256 žingsniai, 65 536 mokymo pozicijos

„M3 Ultra“, macOS 26.2, MLX 0.32.3. Aštuonios poros per du priešinga tvarka atliktus paleidimus, po 256 žetonus žingsnyje. Optimizuotas MLX naudoja kompiliuotą asinchroninį vykdymą, sujungtas QKV ir W1/W3 projekcijas. Mokymosi sparta 0,000003.

| Režimas | Laikas | Energija | Žetonų/s po apšilimo |
|---|---:|---:|---:|
| Optimizuotas MLX | 4,563 s | 490,27 J | 14 364 |
| ANE ir MLX po apšilimo | 4,557 s | 487,48 J | 14 381 |
| ANE ir MLX su papildomu ANE paruošimu | 4,839 s | 492,10 J | — |

[Laikai ir energija](../../benchmarks/ffn-stream-lr3-2026-12-16-summary.csv) · [Poriniai skirtumai](../../benchmarks/ffn-stream-lr3-2026-12-16-pairs.csv). Po apšilimo mišrus režimas buvo greitesnis keturiose porose iš aštuonių. Vidutinis 0,12 % laiko skirtumas neįtikina. Porinės savirankos 95 % intervalas apima nulį, nuo −0,023 iki +0,263 %. Energijos sutaupyta vidutiniškai 0,57 % (nuo +0,237 iki +0,956 %), septyniose porose iš aštuonių. Sudėti CPU, GPU, ANE ir DRAM sistemos skaitikliai apima foninę apkrovą. Elektros sąnaudos iš tinklo nematuotos. Bendras modelio įkėlimas, MLX kompiliavimas, apšilimas bei vertinimas abiem atvejais neįtraukti.

### Ką pasakė 168-as žingsnis

[Abu režimai](../../benchmarks/ffn-stream-lr3-2026-12-16-quality.csv) pabaigoje pasirinko tą patį žetoną visose 9 216 atidėtų pozicijų. Teisingos buvo 7 236 prognozės. Pradinis modelis teisingai nuspėjo 7 237, o [su didesne mokymosi sparta 0,00001](../../benchmarks/ffn-stream-lr3-2026-12-16-rates.csv) liko 7 218. Sumažinus spartą visi keturi 16 žetonų tęsiniai ir aštuoni pasirinkimai sutapo su pradiniais. Abu lietuviški klausimai liko atsakyti klaidingai. [NLL pokyčio intervalas](../../benchmarks/ffn-stream-lr3-2026-12-16-quality_deltas.csv) apima nulį. Bendros atsakymų kokybės pagerėjimo šis rinkinys nepatvirtina.

[Gradientų patikroje](../../benchmarks/ffn-stream-lr3-2026-12-16-errors.csv) su vienodais svoriais dvi iš 9 216 matricų viršijo pasirinktą 0,5 % ribą. Abi pirmame sluoksnyje, abi 168-ame žingsnyje. Didžiausia santykinė L2 paklaida buvo 0,583 %. Atskirame kontroliniame tekste 0,508 % matėme dar prieš pirmą atnaujinimą. Tai pagrindinė priežastis, dėl kurios norime atskirai palyginti įvestį, QKV, RoPE ir dėmesio rezultatą su FP32.

## Ką būtų galima pritaikyti didesniame modelyje

Įsivaizduokime, kad 96 GiB kompiuteryje 24 GiB paliekame operacinei sistemai, aktyvacijoms, vykdymo aplinkai bei laikiniems buferiams. Svoriams ir optimizatoriui lieka 72 GiB. Tai planavimo prielaida. Aktyvacijos gali pareikalauti daugiau.

| Modelis | Visų svorių FP32 „Adam“, GiB | 4 bitų pagrindas su LoRA, GiB | 1 mln. žetonų su LoRA, val. ties 1× | Ką verta tikrinti |
|---|---:|---:|---:|---|
| Qwen3 0.6B | 8,88 | 0,60 | 0,09 | Ar veikia nevienodi Q ir K/V pločiai |
| Llama 3.2 3B | 47,87 | 2,44 | 0,44 | Ar galima pritaikyti atsakymų formatą nedideliu tekstynu |
| Qwen3 4B | 59,94 | 2,94 | 0,56 | Kiek kokybės duoda visas FFN, palyginti su adapteriais |
| Qwen3 8B | 122,05 | 6,38 | 1,04 | Ar lietuviškų užduočių tikslumas išlieka po kvantavimo |
| Qwen3 14B | 220,06 | 10,46 | 1,92 | Ar vienas vakaras pakankamas kelių mln. žetonų tekstynui |
| Mistral Small 24B | 351,26 | 15,23 | 3,13 | Ar aktyvacijos telpa prailginus kontekstą |
| Qwen3 32B | 488,19 | 20,65 | 4,40 | Ar verta palikti pagrindą FP16, kuriam su LoRA reikėtų 62,43 GiB |
| Llama 3.1 70B | 1 051,33 | 41,89 | 9,51 | Ar pasiekiami 34,73 žetono/s per visą mokymą |
| Mistral Large 2411 | 1 827,03 | 67,89 | 16,69 | Būsenos biudžete lieka tik 4,11 GiB atsarga |
| Llama 3.1 405B | 6 047,69 | 224,52 | 55,02 | Vien būsenai šis „Mac“ per mažas |

Lentelė aprašo teorinį skaičiavimą. Trukmė galioja tik jei pakanka atminties ir veikia visi operatoriai. [Visos lentelės su konfigūracijų šaltiniais](tables-lt.md) apima ir „TinyLlama“, „SmolLM2“, „Ministral“ bei „Mistral NeMo“. Iš pasirinktų 18 konfigūracijų pagal 72 GiB ribą praeina 7 mokant visus FP32 svorius, 7 mokant tik FFN, 15 naudojant FP16 pagrindą su LoRA ir 17 naudojant 4 bitų pagrindą su LoRA. Šių modelių veikimas „NeuralForge“ čia nepatikrintas.

## Iš kur atsiranda tikimybės

Apsibrėžkime dešimt vienodai tikėtinų užsakymų. Mažiausiam reikia vieną kartą apdoroti milijoną žetonų, didžiausiam dešimt milijonų. Užsakymai skiriasi vienu milijonu žetonų. Kokia tikimybė atsitiktinai pasirinkto užsakymo mokymo žingsnius baigti iki ryto, jei sistema veikia?

| 4 bitų pagrindas su LoRA | Per 8 val. esant 0,5× | Per 8 val. esant 1× | Per 8 val. esant 2× | Per 24 val. esant 1× |
|---|---:|---:|---:|---:|
| Qwen3 4B | 70 % | 100 % | 100 % | 100 % |
| Qwen3 8B | 30 % | 70 % | 100 % | 100 % |
| Qwen3 14B | 20 % | 40 % | 80 % | 100 % |
| Mistral Small 24B | 10 % | 20 % | 50 % | 70 % |
| Qwen3 32B | 0 % | 10 % | 30 % | 50 % |
| Llama 3.1 70B | 0 % | 0 % | 10 % | 20 % |
| Mistral Large 2411 | 0 % | 0 % | 0 % | 10 % |

„Qwen3 8B“ atveju baziniu tempu per aštuonias valandas spėtume apdoroti 1–7 mln. žetonų užsakymus. Septyni iš dešimties duoda 70 %. Jei visi užsakymai būtų po 8 mln., tuo pačiu tempu laiku nebaigtume nė vieno. **Tikimybė priklauso nuo mūsų pasirinkto užduočių mišinio.** Realios įrenginio spartos, suderinamumo, kokybės ar sėkmingo paleidimo tikimybės dar neturime. Kai žinomas konkretus žetonų skaičius, praktiškiau naudoti reikiamą spartą.

| Užduotis | Reikia per 8 val., žetonų/s | Reikia per 24 val., žetonų/s |
|---|---:|---:|
| 100 tūkst. | 3,48 | 1,16 |
| 1 mln. | 34,73 | 11,58 |
| 5 mln. | 173,62 | 57,88 |
| 10 mln. | 347,23 | 115,75 |
| 100 mln. | 3 472,23 | 1 157,41 |

Reikiama naudingoji sparta suapvalinta aukštyn iki šimtųjų. Jei paruošimui, vertinimui ar būsenų saugojimui reikia papildomo laiko, per likusias valandas reikės didesnės spartos.

## Ką didesnis modelis keičia ANE pusėje

Kai atskiros užklausų galvutės dalijasi raktais ir reikšmėmis (GQA), K ir V jau užima mažiau vietos. Vieno dėmesio rezultato perdavimas vietoje trijų glaustų matricų „Stories110M“ išvestį sumažino 66,7 %. Pagal matmenis [„Qwen3 0.6B“](https://huggingface.co/Qwen/Qwen3-0.6B/raw/main/config.json) gautume 50 %, [„Qwen3 8B“](https://huggingface.co/Qwen/Qwen3-8B/raw/main/config.json) apie 33 %, o [„Qwen3 32B“](https://huggingface.co/Qwen/Qwen3-32B/raw/main/config.json) ir [„Llama 3.1 70B“](https://huggingface.co/unsloth/Llama-3.1-70B/blob/main/config.json) tik 20 %. Iš šių dydžių negalima nustatyti realaus atminties srauto ar žingsnio spartos.

Todėl pirmiausia rinkčiausi „Qwen3 0.6B“. [„maderix/ANE“ jau pateikia šios architektūros pavyzdį](https://github.com/maderix/ANE). Mūsų tiesioginio ANE kelio laukia atskiras patikrinimas su 16 užklausų, 8 K/V galvutėmis, 128 elementų galvute ir Q/K normalizavimu. Tik tada verta bandyti 4B, 8B ir 32B su tais pačiais kokybės kriterijais. Didesniems modeliams ypač įdomu pamatuoti, ar GPU gali skaičiuoti vieno pavyzdžio gradientus tuo metu, kai ANE ruošia kito pavyzdžio fiksuotą dėmesio dalį.

## Skaičiavimo metodas

- [Matmenų failas](models.csv) pateikia modelio plotį D, FFN plotį H, sluoksnius L, užklausų ir K/V galvučių skaičius Q bei K, galvutės plotį A ir žodyną V. „Llama“ matmenims naudotos „Unsloth“ bei „MLX Community“ kopijos. Vieno šaltinio kvantavimas nenustato mūsų scenarijaus formato.
- Trijų FFN matricų parametrai F = 3DHL. Dėmesio projekcijos B = 2D(Q+K)AL. E apima įterpinius, nesusietą išvesties matricą, jei tokia yra, ir normalizavimo svorius. Iš viso P = F + B + E. [„Qwen3“ taip pat skaičiuojamas Q/K normalizavimas](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3/modeling_qwen3.py).
- „Adam“ FP32 svoris, gradientas ir du momentai užima 16 baitų. Visam modeliui priskiriame 16P, vien FFN atnaujinimams 4P + 12F. Visiems trims FFN sluoksnio svoriams taikant 16 rango [LoRA](https://arxiv.org/abs/2106.09685), adapterių parametrų R = 3 × 16 × L × (D + H). FP16 pagrindo atveju gauname 2P + 16R baitų.
- Su [kvantuotu pagrindu](https://arxiv.org/abs/2305.14314) skaičiuojame 4 bitus matricų svoriui ir du FP16 koeficientus kas 64 svorius, taigi 0,5625(F + B) + 2E + 16R baitų. Tai pasirinktas saugojimo formatas. Konkrečių „MLX-LM“ numatytųjų parametrų ir NF4 formato nekopijuojame. 1 GiB = 2³⁰ baitų.
- Fiksuota seka S = 256, viena seka žingsnyje. Darbo apimties vienetai C = B + 2SQA L + DV. Visam mokymui W = 3(F + C), FFN mokymui W = 3F + 2C, su adapteriais W = 2(F + C) + 3R. Skaičiuojame pagrindinių matricų sandaugas. 1× žingsnio trukmė yra 17,8224276 ms × W / 285 081 600. Vardiklis yra analogiškas „Stories110M“ FFN darbo įvertis. 0,5× ir 2× reiškia perpus mažesnį ir dvigubą našumą vienam skaičiavimo vienetui. Tai jautrumo analizė. Jokio ANE pagreitėjimo nepridėjome.
- Žetonų skaičių dalijame iš 256 ir rezultatą apvaliname aukštyn iki sveiko žingsnių skaičiaus. Jį dauginame iš žingsnio trukmės ir dalijame iš našumo daugiklio. Tikimybė yra laiku baigiamų užduočių skaičius, padalytas iš dešimties. Išvesties sumažėjimas yra 2K / (Q + 2K).
- Trukmė labai priklauso nuo pralaidumo, matricų formų, kvantavimo, perskaičiavimo ir vykdymo eilių. Abiejų LoRA variantų skaičiai sutampa, nes formulėje nėra išpakavimo kainos. Vienas 110M matavimas neleidžia šios kainos nustatyti. Kelioms epochoms reikia skaičiuoti visų epochų žetonus. Nenaudojame 110M energijos prognozuoti 70B sąnaudoms.

[Skaičiavimo kodas](calculate.py) ir [792 scenarijų CSV](scenarios.csv) leidžia patikrinti kiekvieną eilutę. Lenteles atkuria komanda `python3 -B calculate.py` šiame kataloge. Skaičiavimai veikia be tinklo ir modelių failų.

**Ką rinktumėtės pirmajam didesniam bandymui – 8B su lietuvišku vertinimu ar 32B su tuo pačiu tekstynu ir griežtu aštuonių valandų limitu?**
