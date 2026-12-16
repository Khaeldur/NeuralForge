# ANE spartinimo planas išlaikant mokymo kokybę

2026-12-16 · „NeuralForge“ · „Apple M3 Ultra“

**Mažesnė mokymosi sparta.** [Pakartojus tuos pačius 256 atnaujinimus su 0,000003](ffn-stream-lr3.md), NLL siekė 0,698538, visi aštuoni pasirinkimai ir keturi tęsiniai sutapo su pradiniu modeliu. Ankstesnių atnaujinimų įtaka gradientams sumažėjo, bet 168-ame žingsnyje dW1 ir dW3 paklaidos peržengė 0,5 % ribą net naudojant tuos pačius svorius. Laiko pranašumas po apšilimo nepatvirtintas, energijos sutaupyta 0,57 %. Papildomas paruošimas per vieną seką neatsipirko.

Siūlomas kitas bandymas – išlaikant 0,000003 ir Wₒ per GPU, 168-ojo žingsnio bei kontrolinio teksto duomenimis atskirai palyginti įvesties, QKV, RoPE ir SDPA įtaką pirmojo sluoksnio dW1 ir dW3 paklaidoms. Naudoti tas pačias svorių būsenas ir MLX FP32 kontrolę, kiekvieną kartą keičiant vieną skaičiavimo etapą.

**256 nuoseklūs žingsniai su Wₒ per GPU.** [Dviejų paleidimų rezultatai](ffn-stream.md) rodo nedidelę ankstesnių atnaujinimų įtaką. Su vienodais svoriais nė viena mokymo matrica neviršijo 0,5 %, mokantis atskirai pirmojo sluoksnio dW3 pasiekė 0,5081 %. Atskirame kontroliniame tekste 0,5080 % gauta jau prieš mokymą. Galutinės prognozės sutapo, tačiau abiem režimais kontrolinės imties NLL išaugo nuo 0,698630 iki 0,701308. Po apšilimo trukmė sumažėjo 0,21 %, energija 1,94 %. Per vieną seką ANE paruošimo laikas neatsipirko.

**Wₒ vienoje ANE programoje su SDPA.** [Keturių paleidimų rezultatai](ffn-wo.md) rodo, kad 128× mastelis išsaugojo tikslumą. Papildomo pagreitėjimo ir patikimo energijos sutaupymo negauta. Agreguotus vidurkius stipriai paveikė apkrovos šuoliai. Spartos bandymams rekomenduojamas `sdpa_table` su Wₒ per GPU.

**QKV, RoPE ir SDPA viena ANE programa.** [Dviejų paleidimų rezultatai](ffn-sdpa.md) rodo 0,83 % trumpesnį žingsnį prieš ANE su RoPE ir 0,57 % prieš optimizuotą MLX. Kaukė veikia, didžiausia FFN gradientų paklaida 0,299222 %, atsakymai sutapo. Energijos sutaupymas nepatvirtintas, per 576 žingsnius papildomas paruošimas neatsipirko.

**QKV ir RoPE viena ANE programa.** [Trijų paleidimų rezultatai](ffn-rope.md) patvirtino tikslumą. ANE kvietimas pailgėjo, viso žingsnio spartos ar energijos laimėjimas nepatvirtintas.

**Fiksuoti QKV ir kitų įrankių kontrolė.** [ANE buferių bandyme](ffn-qkv.md) pašalinta 40,5 MiB kopijų. Išsaugoti ankstesni QKV bitai ir FFN svoriai. [Palyginus keturis variantus](ffn-tools.md) matyti, kad optimizuotas MLX išlieka stipriausia spartos kontrolė.

**ANE įvestį ruošia GPU.** [Dviejų „Metal“ variantų patikra](ffn-input.md). FP16 lentelė išsaugojo ankstesnės ANE versijos galutinių FFN svorių bitus. Vidutinis žingsnis prieš optimizuotą MLX sutrumpėjo 0,39 %, tačiau paleidimo sąnaudos didelės.

**Atlikti keturi ANE ir MLX bandymai.** [FP16 perdavimas, bendras „IOSurface“, MLX operacijų sujungimas ir energija](ffn-apple.md). Iš sujungtų matricų režimų kontroliniu pasirinktas asinchroninis MLX, nes pridėjus ANE žingsnis sutrumpėjo tik 0,05 % ir laimėtos 5/8 porų.

**Papildomas dėmesio bandymas.** [Išbandytas ANE ir MLX derinimas](ffn-attention.md). Dėmesio tikslumo ribą išlaikė 11 sluoksnių per ANE ir pirmas sluoksnis per CPU. Ankstesnis FFN svorių įkėlimo etapas liko atviras.

**Pirmas etapas atliktas.** [Trijų modelių rezultatai](ffn-reuse.md) ir [visos 24 matavimų poros](ffn-reuse-pairs-2026-12-16.csv). Kokybės patikros praėjo. „Stories110M“ pagreitėjimas nepatvirtintas, todėl kitam etapui paliekame abi kontrolines versijas.

Tikslas – sutrumpinti realaus teksto mokymo žingsnį. Kontrolė yra gruodžio 16 d. `dyband16`. [Ankstesnis matavimas](ffn-days.md) parodė, kad visuose 12 „Stories110M“ sluoksnių pakartotinis svorių įkėlimas užima 10,96 %, o FFN perskaičiavimas 8,94 % žingsnio. Pirmiausia pašalinsime pasikartojančius skaičiavimus ir kopijas išlaikydami tą pačią aritmetiką.

## Etapai

| Eilė | Vienas tiriamas pakeitimas | Ką matuoti ir kada sustoti |
|---|---|---|
| 1 | Pirmos atgalinės operacijos metu panaudoti paskutinio sluoksnio jau paruoštus svorius, normalizuotą įvestį ir FP16 aktyvacijas | Kiekvienam langui turi išnykti lygiai vienas pakartotinis svorių įkėlimas ir vienas ANE tiesioginės eigos kvietimas. Saugoti nuo pasenusios įvesties panaudojimo. |
| 2 | Pirmojoje tiesioginėje eigoje ankstesniems sluoksniams įkelti tik tuo momentu naudojamus svorius. Atgalinės eigos svorius pateikti tik prieš jų naudojimą. | Atskirai matuoti abiejų krypčių įkėlimą, visą žingsnį ir likusias kopijas. |
| 3 | Saugoti kelių paskutinių sluoksnių FP16 aktyvacijas ir FP32 normalizuotas įvestis atskiruose buferiuose | Lyginti 1, 2, 4 ir visų sluoksnių saugojimą. Įtraukti susiejimo, kopijavimo kainą ir papildomą atmintį. Sustoti, kai bendras laikas nebegerėja. |
| 4 | Per gradientų kaupimą laikyti nekintančius svorius tarp langų | Tikrinti, kad po kiekvieno „Adam“ atnaujinimo senos svorių versijos nebegalima naudoti. Lyginti 1 ir 10 langų kaupimą su vienodu žetonų skaičiumi kiekvienoje poroje. |
| 5 | Patvirtinti geriausią variantą ilgesniame mokyme ir kitokios architektūros modelyje | Mažiausiai trys duomenų eilės, didesnis atidėtas rinkinys, fiksuotos užduotys, laikas iki vienodo NLL ir atminties viršūnė. Prieš įjungiant pagrindiniame CLI atskirai tikrinti visą modelį, tęsimą iš kontrolinio taško ir grįžimą prie kontrolės. |

## Pirmo etapo bandymo sąlygos

- To paties modelio pora gauna identiškus svorius, nulinę „Adam“ būseną ir vienodus „TinyStories“ langus. Naudojami [„Stories15M“, „Stories42M“ ir „Stories110M“](https://huggingface.co/karpathy/tinyllamas/tree/main). Tikrinti antraštes, SHA-256 ir žodyną. Skirtingų dydžių modelių absoliuti NLL nėra optimizavimo kokybės kriterijus.
- Įvestis 256 žetonai. Visų sluoksnių FFN matricos W1, W2, W3 atnaujinamos, kiti svoriai fiksuoti. Mokymosi sparta 0,00001. FP16 ANE keliui palikti tą patį dinaminį grupavimą, mastelį ir FP32 kaupimą.
- Lyginti 12 langų su atnaujinimu po kiekvieno lango ir 10 langų su vienu atnaujinimu. 1 024 kontroliniai žetonai atskirti nuo abiejų bandymų. Paleisti bent tris serijas su kaitaliojama AB ir BA tvarka. Kompiliavimą, kokybės patikras ir mokymą matuoti atskirai.
- Tiesioginei pakartotinio naudojimo patikrai lyginti šešis gradientus, pritaikytus mastelius, grupes ir liekamosios jungties gradientą bitų tikslumu. Patikrinti įprastą 0,5 % santykinės L2 ribą prieš FP32, nulines įvestis bei išskirtis. Bet kokį nukrypimą parodyti atskirai ir nenaudoti greičio kaip pateisinimo.
- Po kiekvieno atnaujinimo bitų tikslumu palyginti svorius, abu „Adam“ momentus ir kontrolinius išėjimus prieš „softmax“. Reikalauti tų pačių NLL, PPL, pirmos prognozės tikslumo, aštuonių pasirinkimų ir keturių sugeneruotų tęsinių. Nesutapus stabdyti konkretų variantą ir užrašyti pirmą skirtumą.
- Žemesnė kokybė už pradinį modelį ir skirtumas tarp vykdymo variantų yra skirtingi klausimai. Net tapatūs variantai gali per daug prisitaikyti prie mokymo duomenų. Skelbti abi kryptis.
- Spartos sprendimui naudoti pilną mokymo trukmę, porinius skirtumus ir visų paleidimų sklaidą. Jei serijos nesutaria dėl krypties, žymėti nepatvirtintą pagreitėjimą. Pagrindinio mokymo kelio šiame eksperimente nekeisti.
