# Fiksuoti QKV svoriai ANE programoje

2026-12-16 · „NeuralForge“ · „Stories110M“ · „Apple M3 Ultra“ · macOS 26.2 · MLX 0.32.3

[Suvestinė](ffn-qkv-2026-12-16-summary.csv) · [Poriniai skirtumai](ffn-qkv-2026-12-16-pairs.csv) · [Gradientai](ffn-qkv-2026-12-16-gradients.csv) · [Kitų įrankių palyginimas](ffn-tools.md)

**Pavyko pašalinti visas 12 QKV svorių kopijų iš įvesties buferių ir sutrumpinti patį ANE kvietimą maždaug trečdaliu.** Su FP16 lentele viso žingsnio sutrumpėjimo mediana buvo tik 0,11 %. Papildomo energijos taupymo prieš tą patį variantą su dinaminiais svoriais nepatvirtinome.

## Sparta ir energija

Pateikiamos visų 18 serijų medianos kiekvienam režimui. Paskutiniai du stulpeliai rodo visas 2 160 žingsnių sumas, įskaitant antro paleidimo apkrovos šuolius.

| Variantas | ANE kvietimas, ms | Žingsnis, ms | mJ/žetoną | Visa trukmė, s | Energija, J |
|---|---:|---:|---:|---:|---:|
| Optimizuotas MLX | – | 18,067 | 8,102 | 41,910 | 4 523,1 |
| CPU įvestis, ankstesnis ANE | 0,750 | 17,997 | 8,023 | 45,372 | 4 533,2 |
| FP16 lentelė, ankstesnis ANE | 0,757 | 17,977 | 7,935 | 43,582 | 4 500,3 |
| FP16 lentelė, fiksuoti QKV | 0,508 | 17,991 | 8,010 | 44,925 | 4 527,2 |
| Tiesioginis „Metal“, ankstesnis ANE | 0,752 | 18,061 | 7,926 | 38,902 | 4 434,8 |
| Tiesioginis „Metal“, fiksuoti QKV | 0,511 | 18,030 | 8,054 | 39,132 | 4 432,4 |

Kiekvienoje poroje apskaičiuotas santykinis pokytis su tos pačios serijos kontrole. Lentelėje žemiau rodoma šių pokyčių mediana. Ji gali skirtis nuo atskirų režimų medianų santykio. Teigiamas ženklas reiškia sutaupymą.

| Fiksuoti QKV lyginami su | ANE laiko sutaupyta | Viso žingsnio sutaupyta | Laimėtos laiko poros | Energijos sutaupyta | Laimėtos energijos poros |
|---|---:|---:|---:|---:|---:|
| Ankstesniu ANE su ta pačia lentele | +32,84 % | +0,11 % | 14/18 | −1,06 % | 7/18 |
| Ankstesniu ANE su tiesioginiu „Metal“ | +31,98 % | +0,12 % | 12/18 | −0,67 % | 8/18 |
| Optimizuotu MLX, naudojant lentelę | – | +0,13 % | 11/18 | +0,83 % | 11/18 |
| Optimizuotu MLX, naudojant tiesioginį „Metal“ | – | +0,06 % | 13/18 | +0,42 % | 10/18 |

Pats ANE kvietimas abiem atvejais sutrumpėjo 17 iš 18 porų. Jo darbas persidengia su asinchroniniu MLX vykdymu, todėl maždaug 0,25 ms mažesnė kvietimo trukmė tik iš dalies atsispindi viso žingsnio laike.

**Apkrovos įtaka.** Antro paleidimo 2 ir 3 serijose skirtingų režimų blokai sulėtėjo iki 41,85–70,90 ms žingsniui. Visi matavimai palikti. Dėl šių šuolių visų trijų paleidimų suma su fiksuotais QKV ir lentele buvo 3,08 % ilgesnė ir energija 0,60 % didesnė nei ankstesnio ANE su lentele. Atskirai paėmus pirmą ir trečią paleidimus, žingsnis sutrumpėjo 0,12 % (17,965 → 17,943 ms), energija padidėjo 0,66 % (7,891 → 7,942 mJ/žetoną). Optimizuotas MLX per tuos pačius du paleidimus užtruko 17,980 ms ir naudojo 7,969 mJ/žetoną. Bendros spartos skirtumas mažas ir jautrus sistemos apkrovai.

## Vienkartinis paruošimas

| Paleidimas | Ankstesnis ANE su lentele | Fiksuoti QKV su lentele | 720 žingsnių su paruošimu, ankstesnis → fiksuotas |
|---|---:|---:|---:|
| 1 · pirma dinaminė programa | 1 875,8 ms | 265,7 ms | 14,704 → 13,081 s |
| 2 · pirma fiksuota programa | 486,2 ms | 567,5 ms | 18,198 → 19,655 s |
| 3 · pirma fiksuota programa | 1 126,8 ms | 1 735,9 ms | 14,169 → 14,759 s |

Buferių sukūrimo ir susiejimo trukmė sumažėjo visuose trijuose paleidimuose. Visos programos paruošimas priklausė nuo paleidimo eilės ir apkrovos. Vidutiniškai 720 žingsnių su šiuo paruošimu užtruko 15,690 s ir sunaudojo 1 519,0 J ankstesniu būdu, 15,832 s ir 1 526,0 J su fiksuotais svoriais. Pagal šiuos duomenis stabili atsipirkimo riba neaiški.

## Gradientai ir atsakymai

Lyginant kiekvieną naują variantą su ankstesniu to paties įvesties paruošimo variantu, visos 7 077 888 QKV reikšmės poroje sutapo bitais. Po 12 atnaujinimų sutapo ir galutinių FFN svorių SHA-256, mokymo nuostoliai bei kontrolinės prognozės. Visuose trijuose paleidimuose gauti tie patys tikslumo rezultatai.

Optimizuoto MLX trajektorijoje patikrinta po 432 gradientų matricas kiekvienam ANE režimui, iš viso 2 160 patikrų per paleidimą. Didžiausia santykinė L2 su lentele 0,190489 %, tiesiogiai skaičiuojant 0,184918 %. Abi mažesnės už 0,5 % ribą. Kontrolinė NLL su lentele 0,662116825, tiesiogiai 0,662116716, su optimizuotu MLX 0,662116709. Pradinė NLL 0,661987213, taigi per 12 žingsnių ji nežymiai pablogėjo visiems variantams.

Kiekvienu režimu gauti 799/1 024 teisingi žetonai ir 6/8 teisingi pasirinkimai. Abu lietuviški atsakymai klaidingi. Visų keturių tęsinių po 16 žetonų sekos identiškos. Tai vieno modelio trumpo mokymo patikra.

## Kas pasikeitė

Pirmo sluoksnio Q, K ir V projekcijos čia fiksuotos. Jų FP16 svoriai sujungti į vieną 2 304 × 768 filtrų matricą ir įtraukti į [ANE programą](ffn_input.h) kaip vienos 1 × 1 konvoliucijos konstanta. ANE gauna normalizuotas aktyvacijas, išveda tris 768 × 256 matricas į [bendrą MLX ir ANE buferį](ffn_apple.m). Keičiant projekcijų svorius reikėtų perkompiliuoti programą. Tai tinka šiame bandyme atnaujinamiems FFN svoriams, kurie yra toliau skaičiavimo grandinėje.

| Atmintis | Ankstesnis variantas | Fiksuoti QKV |
|---|---:|---:|
| Vieno lango įvestis FP16 | 768 × 2 560 | 768 × 256 |
| Vieno lango įvesties dydis | 3,75 MiB | 0,375 MiB |
| 12 įvesties „IOSurface“ buferių | 45 MiB | 4,5 MiB |
| Svorių kopijos šiuose buferiuose | 12 | 0 |
| Atskirai į programą perduotas QKV blokas | – | 3,375 MiB + 128 B antraštė |

Visų dvylikos įvesčių dydžiai patikrinti per `IOSurfaceGetAllocSize`. Sutaupyta **40,5 MiB, arba 90 %**. Įskaičiavus vieną konstantos bloką, šių duomenų apimtis sumažėjo apie 37,125 MiB. Abiejų programų išvestys vienodo dydžio. Palyginimo procese senoji ir naujoji programos laikytos kartu, todėl iš šių skaičių negalima spręsti apie viso proceso atminties sumažėjimą ar ANE vidinę atmintį.

## Matavimo metodas

- [„Metal“ programa](ffn_input.metal) kiekvienai 12 žingsnių sekai užpildo buferius iš tų pačių žetonų ID. `table` naudoja kartą paruoštą FP16 lentelę, `direct` atlieka RMSNorm GPU. Kiekvienai porai keičiamas tik eilučių ilgis ir ANE projekcijos programa. `metal_` žymi ankstesnes įvestis su svoriais, `fixed_` žymi konstantą ANE programoje.
- `fused` yra optimizuotas asinchroninis MLX su sujungtomis QKV bei W1/W3 matricomis. `fused_share16` yra senesnė ANE kontrolė, kurioje įvestį paruošia CPU. Visų ANE variantų pirmo sluoksnio QKV vyksta ANE, likusi dėmesio dalis, FFN, gradientai ir „Adam“ lieka MLX GPU.
- Kiekviename iš trijų paleidimų šešios porinės serijos po šešis režimus, subalansuotos pozicijos ir režimų eiliškumas. Per seriją režimui teko 120 žingsnių po 256 žetonus. Vienam režimui iš viso 2 160 žingsnių ir 552 960 apdorotų žetonų. Kiekviena 12 žingsnių seka pradedama nuo tų pačių svorių ir nulinės „Adam“ būsenos. Mokymosi sparta 0,00001. Atnaujinama 56 623 104 FFN parametrų.
- Į bendrą žingsnio laiką patenka įvestis, ANE iškvietimai, MLX, optimizatorius ir laukimas iki sekos pabaigos. Modelio įkėlimas, kompiliavimas, apšilimas ir kokybės tikrinimas atliekami atskirai. `ane_setup_ms` ir `ane_setup_j` apima konkretaus ANE varianto kompiliavimą, įvesčių, jų susiejimų ir „Metal“ paruošimą. Bendri modelio, išvesties buferių ir MLX paleidimo darbai neįtraukti. Kiekviena ANE programa kompiliuota vieną kartą per paleidimą.
- Energija apskaičiuota iš „IOReport“ CPU, GPU, ANE ir DRAM skaitiklių sumos, įskaitant kitų procesų veiklą. Kiekvienam matavimo blokui išsaugoti septyni pradiniai kanalų pokyčiai, jų vienetai ir skaitiklių intervalo trukmė. Suma neatitinka viso kompiuterio elektros suvartojimo iš tinklo.

## Atkartojimas

[Pirmo paleidimo CSV](ffn-qkv-2026-12-16.csv) ir [žurnalas](ffn-qkv-2026-12-16.txt) · [Antro CSV](ffn-qkv-2026-12-16-repeat.csv) ir [žurnalas](ffn-qkv-2026-12-16-repeat.txt) · [Trečio CSV](ffn-qkv-2026-12-16-recheck.csv) ir [žurnalas](ffn-qkv-2026-12-16-recheck.txt)

Patikrinti jau išsaugotus matavimus galima su `python3 -B benchmarks/ffn_qkv_summary.py`. Naujiems matavimams naudojamas [vietinis bandymas](ffn_input.py) su [ankstesnio palyginimo](ffn-input.md) modeliu, žodynu ir duomenimis.

```sh
set -eu
make -C benchmarks apple
out=$(mktemp -d benchmarks/build/qkv.XXXXXX)
python3 -B benchmarks/ffn_input.py --fixed --smoke > "$out/smoke.csv" 2> "$out/smoke.txt"
python3 -B benchmarks/ffn_input.py --fixed > "$out/first.csv" 2> "$out/first.txt"
python3 -B benchmarks/ffn_input.py --fixed --reverse > "$out/repeat.csv" 2> "$out/repeat.txt"
python3 -B benchmarks/ffn_input.py --fixed --reverse > "$out/recheck.csv" 2> "$out/recheck.txt"
python3 -B benchmarks/ffn_qkv_summary.py "$out/first" "$out/repeat" "$out/recheck"
```
