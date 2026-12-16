# Pirmojo sluoksnio išvesties projekcija Wₒ per ANE

2026-12-16 · „NeuralForge“ · „Stories110M“ · „Apple M3 Ultra“ · macOS 26.2 · MLX 0.32.3

[Suvestinė](ffn-wo-2026-12-16-summary.csv) · [Poriniai skirtumai](ffn-wo-2026-12-16-pairs.csv) · [Mastelio įtaka](ffn-wo-2026-12-16-scale.csv) · [Gradientai](ffn-wo-2026-12-16-gradients.csv) · [Projekcijos](ffn-wo-2026-12-16-projections.csv)

**Wₒ perkėlimas į ANE spartos nepridėjo.** Per visus keturis paleidimus ankstesnis ANE variantas su Wₒ per GPU buvo greitesnis 57 iš 96 porų. Visais keturiais atvejais jo vidutinis žingsnis truko trumpiau. Patikimo energijos sutaupymo nėra. Tolesniems spartos bandymams siūlome palikti Wₒ per GPU. Pats Wₒ perkėlimas techniškai veikia ir su pasirinktu masteliu išlaiko gradientų bei atsakymų patikras.

## Sparta ir energija

Iš viso 6 912 matuotų žingsnių. Kiekvienam režimui teko 2 304 žingsniai ir 589 824 apdoroti žetonai. Visos 96 trijų režimų grupės įtrauktos į bendrą rezultatą (`all`). Sumos apima visus matuotus blokus po apšilimo.

| Režimas | Žingsnio mediana blokais, ms | Vidurkis, ms | Iš viso, s | mJ/žetoną | Iš viso, J |
|---|---:|---:|---:|---:|---:|
| Optimizuotas MLX | 17,796 | 21,896 | 50,448 | 8,079 | 4 765,17 |
| ANE iki SDPA, Wₒ per GPU | 17,708 | 22,310 | 51,403 | 8,059 | 4 753,35 |
| ANE iki Wₒ imtinai | 17,726 | 24,669 | 56,836 | 8,209 | 4 841,93 |

Pirmame ir trečiame paleidimuose 61 iš 144 blokų vidutinė žingsnio trukmė viršijo 25 ms. Viename ji pasiekė 142,71 ms. Matuojant foną šių paleidimų viduryje skaitikliai rodė 22,20 ir 25,59 W. Antrame ir ketvirtame tuo metu rodė 7,72 ir 10,71 W. Šuoliai paveikė visus režimus nevienodai, jų priežastis nenustatyta. Dėl to 10,57 % ilgesnės bendros Wₒ trukmės prieš SDPA ir 12,66 % prieš MLX negalime priskirti vien projekcijai. Visų blokų energijos suma su Wₒ atitinkamai didesnė 1,86 % ir 1,61 %.

| Paleidimas | MLX, ms/žingsnį | ANE iki SDPA, ms | ANE iki Wₒ, ms | Wₒ greitesnė už SDPA | Wₒ greitesnė už MLX |
|---|---:|---:|---:|---:|---:|
| 1 | 26,647 | 26,798 | 34,687 | 6/24 | 12/24 |
| 2 | 17,740 | 17,652 | 17,780 | 6/24 | 17/24 |
| 3 | 25,457 | 27,122 | 28,482 | 14/24 | 13/24 |
| 4 | 17,739 | 17,670 | 17,725 | 13/24 | 17/24 |

Visų 96 porinių skirtumų mediana rodo 0,10 % ilgesnį Wₒ žingsnį prieš SDPA ir 0,27 % trumpesnį prieš MLX. Energijos mediana poromis buvo 0,57 % didesnė prieš SDPA ir 0,26 % mažesnė prieš MLX. Abu energijos intervalai apima nulį. Porinės medianos skaičiuojamos iš skirtumų kiekviename trejete, todėl jos skiriasi nuo bendrų trukmių santykio.

### Du mažiau svyravę paleidimai

Antrame ir ketvirtame paleidimuose (`reverse_runs`) žingsnių vidurkiai blokuose svyravo nuo 17,56 iki 19,44 ms. Abu vyko atvirkštine eilės tvarka, todėl ši papildoma imtis negali atskirti eilės bei apkrovos poveikio. Rodomi visi abiejų paleidimų blokai, kiekvienam režimui po 1 152 žingsnius.

| Režimas | ANE iškvietimas, ms | Visas žingsnis, ms | Žetonų/s | mJ/žetoną |
|---|---:|---:|---:|---:|
| Optimizuotas MLX | – | 17,739 | 14 431 | 7,659 |
| ANE iki SDPA, Wₒ per GPU | 1,071 | 17,661 | 14 495 | 7,664 |
| ANE iki Wₒ imtinai | 1,163 | 17,752 | 14 421 | 7,648 |

Wₒ pridėjo 0,092 ms prie ANE iškvietimo ir maždaug tiek pat prie viso žingsnio. Žingsnis pailgėjo 0,52 % prieš SDPA ir 0,07 % prieš MLX. Vidutinis energijos sumažėjimas 0,21 % prieš SDPA (intervalas nuo −1,37 iki +2,10 %) ir 0,14 % prieš MLX (nuo −0,87 iki +1,10 %). Wₒ režimas buvo taupesnis atitinkamai 22/48 ir 27/48 porų.

### Paruošimas

Visų keturių paleidimų vidutinės vienkartinės Wₒ sąnaudos buvo 316 ms ir 5,75 J, SDPA – 412 ms ir 7,57 J. Įskaičiuota pasirinkta ANE programa, „Metal“ įvestis, lentelė, bendri įvesties ir išvesties buferiai. Bendras modelio įkėlimas, MLX kompiliavimas, apšilimas bei diagnostikai paruoštos kitos programos neįtraukti. Sudėjus matuotus 576 žingsnius ir šį papildomą paruošimą, vidutiniškai gauta 14,525 s ir 1 216,23 J su Wₒ, 13,263 s ir 1 195,91 J su SDPA, 12,612 s ir 1 191,29 J su MLX.

## Kas pasikeitė

[Viena ANE programa](ffn_attention_mil.py) atlieka QKV projekciją, Q ir K posūkį, priežastinį SDPA ir Wₒ projekciją. Po SDPA 12 galvučių išvestys sujungiamos į 768 kanalus, o fiksuota 768 × 768 matrica taikoma kaip antra 1 × 1 konvoliucija. V kanalų tvarka išlaikyta. [Kompiliuojant](ffn_input.h) pridedama 1 179 776 B svorių su antrašte. Bendras konstantų dydis padidėja nuo 3 703 296 iki 4 883 072 B. Svoriai per mokymo žingsnius nekeičiami.

Kaip ir [ankstesniame SDPA bandyme](ffn-sdpa.md), GPU gauna vieną 384 KiB FP16 matricą per bendrą „IOSurface“. Dvylika buferių užima 4,5 MiB. Patikrinta, kad sutampa „Metal“ ir MLX buferių adresai bei visos ANE išvesties ir MLX perskaitytos reikšmės. [GPU](ffn_standard.py) atkuria mastelį ir prideda rezultatą prie liekamosios jungties. Visos kitos 11 dėmesio pakopų, FFN, jų gradientai ir „Adam“ lieka GPU. Pagrindinis mokymo kodas bei modelio failai nepakeisti.

Tikrindami ankstesnį variantą [FP16 patikros kopijoje](ffn_apple.m) radome neteisingą ilgį. Vienos matricos atveju buvo naudojamas trijų matricų dydis. Pataisėme skaitomų baitų skaičių ir [pridėjome buferio ribos patikrą](ffn_apple.py). Šis kopijavimas vyksta tik tikrinant rezultatus, už laikmačio ribų. Po pataisos trumpo SDPA paleidimo 90 įrašų sutapo su ankstesniu žurnalu. Visi palyginimai šiame bandyme matuoti iš naujo.

## Kodėl prireikė mastelio

Tiesiogiai pavertus Wₒ į FP16, 30 iš 432 FFN gradientų matricų viršijo 0,5 % santykinės L2 paklaidos ribą prieš MLX. Šį variantą [atmetėme prieš spartos palyginimą](ffn-wo-2026-12-16-unscaled.txt). Antroje versijoje Wₒ padauginama iš 128 prieš konvertavimą į FP16. ANE skaičiuoja padidintu masteliu, o MLX vieną kartą padaugina rezultatą iš 1/128 FP32 formatu. Šis veiksmas įtrauktas į žingsnio laiką. Koeficientas parinktas šiam modeliui. Kitų svorių ir įvesčių perpildymo riziką reikia tikrinti atskirai.

| Didžiausia santykinė L2 paklaida | Be mastelio | Su 128× masteliu |
|---|---:|---:|
| Wₒ prieš FP32 Wₒ, ta pati ANE SDPA išvestis | 0,580884 % | 0,025294 % |
| SDPA ir Wₒ prieš FP32, tos pačios Q, K, V reikšmės | 0,600281 % | 0,171012 % |
| Pirma pozicija prieš FP32 Wₒ × V₀ | 0,271422 % | 0,027170 % |
| FFN gradientai prieš optimizuotą MLX | 1,100734 % | 0,300177 % |
| FFN gradientai prieš ANE su SDPA | 1,080589 % | 0,030885 % |

Gradientams lyginamos tos pačios 12 optimizuoto MLX būsenų. Kiekvienoje būsenoje tikrinamos visų 12 sluoksnių dW1, dW2 ir dW3 matricos. Santykis ‖g − g₀‖₂ / ‖g₀‖₂ skaičiuojamas kiekvienai matricai. Ankstesnės SDPA versijos didžiausia paklaida prieš MLX buvo 0,299222 %. Wₒ ir dėmesio svoriai fiksuoti, todėl jų gradientai neskaičiuojami.

Abiem ANE programoms atskirai patikrintos visos 255 priežastinės kaukės ribos kiekviename iš 12 langų. Pakeitus visas būsimas įvestis nuliais, ankstesnės išvestys visais 3 060 atvejų sutapo bitų tikslumu, o pirmoji pakeista pozicija reagavo. Patikros ir papildomas FP32 skaičiavimas į spartą neįtraukti.

## Atsakymų kokybė

Visi trys variantai vertinti tuo pačiu CPU FP32 kodu po 12 nuoseklių FFN atnaujinimų. Mažesnis vidutinis neigiamas logaritminis tikėtinumas (NLL) yra geriau.

| Režimas | NLL, 1 024 žetonai | NLL, dar 8 192 žetonai | Teisingi žetonai | Teisingi pasirinkimai | Su MLX sutapę tęsiniai |
|---|---:|---:|---:|---:|---:|
| Optimizuotas MLX | 0,662116709 | 0,703483408 | 7 231/9 216 | 6/8 | 4/4 |
| ANE iki SDPA imtinai | 0,662116991 | 0,703483540 | 7 231/9 216 | 6/8 | 4/4 |
| ANE iki Wₒ imtinai | 0,662116831 | 0,703483494 | 7 231/9 216 | 6/8 | 4/4 |

Prieš mokymą pagrindinės imties NLL buvo 0,661987213 ir teisingos 797 iš 1 024 prognozių. Po trumpo mokymo visais režimais teisingos 799 prognozės, nors NLL šiek tiek pablogėjo. Papildomoje imtyje teisingos 6 432 prognozės. Visose 8 192 pozicijose trys režimai parinko tą patį labiausiai tikėtiną žetoną. Sutapo visi aštuoni atsakymų pasirinkimai, įskaitant du klaidingus lietuviškus atsakymus, ir keturi tęsiniai po 16 žetonų. Tai trumpa patikra, ilgalaikis kokybės pokytis nežinomas.

Visuose keturiuose paleidimuose kiekvienas režimas pakartojo savo galutinių FFN svorių SHA-256, projekcijų, gradientų ir atsakymų rezultatus. Kiekvieno paleidimo 127 kontroliniai MLX ir SDPA įrašai sutapo su [ankstesniu žurnalu](ffn-sdpa-2026-12-16.txt).

## Matavimo metodas

[Bandymo programa](ffn_sdpa.py) lygina optimizuotą asinchroninį MLX su sujungtomis QKV ir W1/W3 projekcijomis (`fused`), ankstesnį ANE variantą su Wₒ per GPU (`sdpa_table`) ir Wₒ per ANE (`wo_table`). Visais režimais mokomi tie patys 56 623 104 FFN parametrai. Vieną žingsnį sudaro 256 žetonai ir vienas „Adam“ atnaujinimas, mokymosi sparta 0,00001. Kiekviena 12 žingsnių seka pradedama nuo tų pačių svorių ir nulinės optimizatoriaus būsenos. Viename bloke yra dvi sekos, iš viso 24 žingsniai.

Per paleidimą keturis kartus išbandytos visos šešios režimų eilės, po 576 žingsnius kiekvienam režimui. Antrame ir ketvirtame paleidimuose apversta bandymų ir kompiliavimo tvarka. Pakartotiniai matavimai naudoja tas pačias 3 072 mokymo žetonų pozicijas. Palyginami to paties trejeto blokai.

[Laikmatis](ffn_input.py) apima įvesties atrinkimą, ANE iškvietimus, viso modelio MLX skaičiavimą, optimizatorių ir GPU darbo pabaigos sulaukimą. ANE ir GPU darbas gali persidengti. Atskirai matuojamas ANE programos bei bendrų duomenų paruošimas. Abu ANE režimai naudoja tą pačią „Metal“ įvesties lentelę ir tuos pačius buferius skirtingu laiku.

Energija apskaičiuota iš CPU, GPU, ANE ir DRAM „IOReport“ skaitiklių sumos. Į ją patenka ir kitų procesų sąnaudos. Fonas neatimtas, elektros suvartojimas iš tinklo netirtas. [Suvestinės programa](ffn_rope_summary.py) sutaupymą skaičiuoja kaip 100 × (1 − naujo režimo suma / kontrolinio režimo suma). Neigiamas sutaupymas reiškia didesnes sąnaudas. Sklaidai įvertinti 10 000 kartų iš kiekvieno paleidimo su grąžinimu atrenkamos 24 ištisos poros ir skaičiuojami 2,5 bei 97,5 procentiliai. Gretimų blokų apkrova gali būti susijusi.

## Atkartojimas

| Paleidimas | Trukmė ir energija | Patikrų žurnalas |
|---|---|---|
| 1 | [CSV](ffn-wo-2026-12-16.csv) | [TXT](ffn-wo-2026-12-16.txt) |
| 2, atvirkštinė eilė | [CSV](ffn-wo-2026-12-16-repeat.csv) | [TXT](ffn-wo-2026-12-16-repeat.txt) |
| 3, pakartojimas | [CSV](ffn-wo-2026-12-16-recheck.csv) | [TXT](ffn-wo-2026-12-16-recheck.txt) |
| 4, atvirkštinė eilė | [CSV](ffn-wo-2026-12-16-recheck-repeat.csv) | [TXT](ffn-wo-2026-12-16-recheck-repeat.txt) |

Išsaugotiems duomenims patikrinti pakanka `python3 -B benchmarks/ffn_rope_summary.py --wo`. Pakartoti matavimą galima su vietiniu „Stories110M“ modeliu, „TinyStories“ duomenimis, žodynu, MLX ir prieiga prie „Metal“, privačios ANE sąsajos bei energijos skaitiklių.

```sh
set -eu
make -C benchmarks apple
out=$(mktemp -d benchmarks/build/wo.XXXXXX)
python3 -B benchmarks/ffn_sdpa.py --wo --smoke > "$out/smoke.csv" 2> "$out/smoke.txt"
for run in first recheck
do
    python3 -B benchmarks/ffn_sdpa.py --wo > "$out/$run.csv" 2> "$out/$run.txt"
    python3 -B benchmarks/ffn_sdpa.py --wo --reverse > "$out/$run-repeat.csv" 2> "$out/$run-repeat.txt"
done
python3 -B benchmarks/ffn_rope_summary.py --wo "$out/first" "$out/first-repeat" "$out/recheck" "$out/recheck-repeat"
```

Pradinę versiją be mastelio galima patikrinti atskirai per `python3 -B benchmarks/ffn_sdpa.py --wo --diagnose --wo-scale 1`. Ši komanda su tais pačiais duomenimis baigiasi klaida viršijus gradientų ribą. Jos rezultatų į matuotus blokus netraukiame.
