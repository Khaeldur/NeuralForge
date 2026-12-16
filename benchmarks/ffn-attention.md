# Dėmesys per ANE ir lygiagretus darbas su MLX

2026-12-16 · „NeuralForge“ · „M3 Ultra“ · „Stories110M“ · [Matavimų suvestinė](ffn-attention-summary-2026-12-16.csv) · [Rezultatų tikrinimas](ffn_attention_summary.py)

**Iš 12 sluoksnių 11 dėmesį vykdė per ANE abiem kryptimis ir išlaikė 0,5 % ribą.** Pirmąjį sluoksnį palikome CPU FP32. Patikimo viso žingsnio pagreitėjimo prieš ankstesnį ANE kelią negavome. Didžiausią spartą pasiekė asinchroninis MLX per GPU. Pagrindinis mokymo kodas ir kontroliniai taškai nepakeisti.

## Kur pasikeitė laikas

Kiekvieną lentelės grupę matavome atskiru procesu. Vienoje grupėje išbandytos visos šešios trijų metodų vykdymo eilės. Parodyti šešių serijų aritmetiniai vidurkiai. Viena serija apima 12 žingsnių po 256 žetonus, atnaujinant visų 12 sluoksnių FFN matricas po kiekvieno žingsnio. Įskaičiuotos abi eigos, duomenų paruošimas ir perdavimas žingsnio metu, „Adam“ ir rezultatų sulaukimas. Pradinio modelio skaitymas, programų paruošimas, apšilimas, būsenos atkūrimas ir patikros matuoti atskirai arba vyko už laikmačio ribų.

| Pirmas bandymas | Dėmesys pirmyn | Dėmesys atgal | Žingsnis | 12 žingsnių | Žetonų/s |
|---|---:|---:|---:|---:|---:|
| FFN per ANE, dėmesys CPU (`dyband16`) | 16,34 ms | 15,95 ms | 182,14 ms | 2 185,71 ms | 1 405 |
| FFN per ANE, 11 dėmesio sluoksnių per ANE | 13,12 ms | 13,50 ms | 179,18 ms | 2 150,17 ms | 1 429 |
| MLX GPU FP32 | – | – | 20,93 ms | 251,20 ms | 12 229 |

Dėmesio vykdymas sutrumpėjo **5,67 ms (17,55 %)**. Visas žingsnis sutrumpėjo **2,96 ms (1,63 %)**. Greitesnės buvo tik 3 iš 6 serijų. MLX pasiekė 8,56 karto didesnę spartą. Dviejų naujų ANE programų kompiliavimas kainavo dar 1 117 ms, vienkartinis svorių paruošimas 6,72 ms. Šiose trumpose serijose sutaupytos 35,53 ms per 12 žingsnių paruošimo sąnaudų nepadengė. [Žingsnių CSV](ffn-attention-train-2026-12-16.csv) · [Žurnalas](ffn-attention-train-2026-12-16.txt)

**Patikra su mažesne išvestimi.** Iš atgalinės eigos pašalinome keturias diagnostines matricas, palikome tik gradientą prieš RMSNorm. Visuose 132 sluoksnio ir lango deriniuose šis gradientas sutapo bitų tikslumu. Šioje atskiroje serijų grupėje dėmesys per CPU truko 32,06 ms, mišrus 33,59 ms. Visas žingsnis truko atitinkamai 189,22 ir 195,77 ms. Mišrus variantas užtruko **3,46 % ilgiau** ir pralaimėjo visose 6 serijose. MLX truko 20,99 ms. Abiejų grupių sistemos apkrova ir temperatūra nekontroliuotos, todėl skirtumo priežastis neatskirta. [Žingsnių CSV](ffn-attention-compact-2026-12-16.csv) · [Žurnalas](ffn-attention-compact-2026-12-16.txt)

## Gradientai ir atsakymai

Tikrinome 12 skirtingų langų su pradiniais svoriais. Kiekvienam sluoksniui FP32 keliui pateikėme tą pačią įvestį ir aukštesnio sluoksnio gradientą. Skaičiavome santykinę L2 paklaidą 14 tenzorių, įskaitant dėmesio tikimybes, išėjimą, aktyvacijų ir FFN gradientus. Tikrinome, ar ateities pozicijų tikimybės lygios nuliui ir eilučių sumos artimos vienetui. Atskirai palyginome kiekvieno sluoksnio W1, W2 ir W3 gradientus, pradedant nuo tų pačių žetonų ir leidžiant skirtumams sklisti per visą modelį. Šios patikros kontrolė yra `dyband16` su CPU dėmesiu.

| Dėmesys per ANE | Vietinės patikros virš 0,5 % | Didžiausia vietinė L2 | Viso modelio FFN virš 0,5 % | Didžiausia viso modelio FFN L2 |
|---|---:|---:|---:|---:|
| [Visi 12 sluoksnių](ffn-attention-check-12-2026-12-16.csv) | 45 / 2 016 | 1,9173 % | 57 / 432 | 1,1595 % |
| [Paskutiniai 11](ffn-attention-check-11-2026-12-16.csv) | 0 / 2 016 | 0,4960 % | 0 / 432 | 0,4221 % |
| [11, sumažinta išvestis](ffn-attention-check-compact-2026-12-16.csv) | 0 / 2 016 | 0,4960 % | 0 / 432 | 0,4221 % |

Visos 45 vietinės ribą viršijusios paklaidos teko pirmam sluoksniui. Didžiausia buvo `dQ`. 12 sluoksnių ANE variantas sustabdytas prieš mokymo serijas. Su pirmu sluoksniu CPU didžiausios paklaidos buvo `dQ` 0,3659 %, `dK` 0,2848 %, `dV` 0,1917 %, įvesties gradientui po liekamosios jungties 0,2501 %. Jautriausia liko antro sluoksnio įvesties projekcijos išvestinė prieš RMSNorm, 0,4960 %. Atsarga maža. [Visi sluoksniai](ffn-attention-check-12-2026-12-16.txt) · [Mišrus variantas](ffn-attention-check-11-2026-12-16.txt) · [Išvesčių tapatumas](ffn-attention-check-compact-2026-12-16.txt)

Visi variantai vertinti tuo pačiu CPU FP32 kodu su keturiais mokymui nenaudotais langais. Pradinė NLL buvo 0,66198721 ir teisingos 797 iš 1 024 pirmųjų prognozių. Po 12 atnaujinimų NLL pasiekė 0,66212026 su `dyband16`, 0,66212301 su mišriu dėmesiu ir 0,66211670 su MLX. Mišraus varianto NLL už kontrolę blogesnė 0,00000275. Visų metodų rezultatas 799/1 024. Kiekvieno metodo pirmos serijos pabaigoje sutapo aštuoni pasirinkimai ir keturi godžiuoju būdu sugeneruoti tęsiniai iki 16 žetonų. Teisingi buvo šeši angliški atsakymai, klaidingi abu lietuviški. Ši trumpa imtis nepatvirtina ilgo mokymo ar lietuviškų atsakymų kokybės.

## MLX ir ANE kartu

Kol GPU vykdo ankstesnio lango darbus, galima ruošti kito lango pirmojo sluoksnio Q, K, V. Šiame eksperimente iki šios vietos visi svoriai fiksuoti. CPU parenka įterpinius ir atlieka RMSNorm. ANE viena programa apskaičiuoja tris projekcijas, CPU paverčia rezultatą FP32, o MLX vykdo „RoPE“, dėmesį ir likusį mokymą. Duomenų perdavimas įtrauktas. Skaičiavimų persidengimo trukmė atskirai nematuota. Taikant šį būdą mokomiems įterpiniams ar QKV svoriams reikėtų keisti priklausomybes.

| Šešios serijos | Vid. ms/žingsnį | Visa 12 žingsnių trukmė | Žetonų/s | NLL |
|---|---:|---:|---:|---:|
| MLX, laukiama po kiekvieno žingsnio | 20,34 | 244,13 ms | 12 584 | 0,66211670 |
| MLX, laukiama pabaigoje | **19,42** | **233,02 ms** | **13 184** | 0,66211670 |
| MLX asinchroniškai ir ANE pirmojo sluoksnio QKV | 19,64 | 235,69 ms | 13 034 | 0,66211675 |

Asinchroninis MLX sutrumpino trukmę **4,55 %** visose šešiose porose. Pridėjus ANE, laimėta 3,46 % prieš sinchroninį MLX, tačiau prarasta **1,15 % prieš asinchroninį MLX**. Pastarasis laimėjo visas šešias poras. Visi 12 „Adam“ atnaujinimų liko priklausomi vienas nuo kito. Pasikeitė tik laukimas tarp žingsnių. Pagrindiniame MLX palyginime laukta po kiekvieno žingsnio, todėl šiuos efektus lyginame tik šio bandymo viduje.

Visų 36 QKV projekcijų didžiausia L2 prieš CPU buvo 0,1847 %. Lyginant 432 FFN gradientų matricas su MLX tuo pačiuose 12 mokymo žingsnių ir su tais pačiais svoriais, didžiausia paklaida 0,1904 %. Kontrolės tikslumas ir tęsinių žetonai liko tokie kaip anksčiau. [Serijos](ffn-prefix-2026-12-16.csv) · [Gradientai ir atsakymai](ffn-prefix-2026-12-16.txt)

## Įgyvendinimas ir atkartojimas

[Generatorius](ffn_attention_mil.py) paruošia bendras dinamines programas. Projekcijų svoriai įrašomi po aktyvacijų toje pačioje įvestyje. Pirmyn ANE atlieka QKV, „RoPE“, priežastinį dėmesį su „softmax“ ir išėjimo projekciją. Atgal ANE taiko išėjimo projekcijos transponuotą matricą, diferencijuoja dėmesį ir „softmax“, atlieka atvirkštinį „RoPE“ ir grąžina gradientą į normalizuotą įvestį. Kiekvieno sluoksnio abi kryptys dalijasi atskiru `IOSurface` su Q, K, V ir tikimybėmis. Naudojami 22 dėmesio ANE kvietimai žingsniui. RMSNorm, liekamoji jungtis ir gradiento mastelio parinkimas vyksta CPU. Dėmesio svoriai užšaldyti, jų gradientai neskaičiuoti. Atnaujinti tie patys 56 623 104 FFN parametrai kaip [ankstesnėje kontrolėje](ffn-standard.md).

[ANE ir CPU](ffn_attention.m) · [Mokymo matuoklis](ffn_attention.py) · [Pirmos projekcijos](ffn_prefix.h) · [MLX ir ANE darbo eilė](ffn_prefix.py)

Projekto šaknyje, naudojant „Mac“ su ANE, „Metal“, „Apple Clang“ ir MLX 0.32.3, paleisti galima taip. Pirmoji visų 12 sluoksnių diagnostika šiame kompiuteryje grąžino kodą 2 dėl tikslumo ribos. Šis variantas skirtas tik patikrai.

```sh
make -C benchmarks attention
cd benchmarks
python3 -B ffn_attention.py --check --first 0 2> build/all-layers.txt
python3 -B ffn_attention.py --check --compact 2> build/check.txt &&
python3 -B ffn_attention.py > build/attention.csv 2> build/attention.txt &&
python3 -B ffn_attention.py --compact > build/compact.csv 2> build/compact.txt
python3 -B ffn_prefix.py > build/prefix.csv 2> build/prefix.txt
python3 -B ffn_attention_summary.py
```

Paskutinė komanda tikrina archyvinius 2026-12-16 matavimus ir atnaujina jų suvestines. Pakartotiniai bandymai rašo į `build/`. Jų laikas priklausys nuo kompiuterio apkrovos ir kompiliavimo talpyklos. Šiame bandyme nematuota energija, kitų architektūrų ar didesnių modelių sparta.
