# QKV, RoPE ir SDPA vienoje ANE programoje

2026-12-16 · „NeuralForge“ · „Stories110M“ · „Apple M3 Ultra“ · macOS 26.2 · MLX 0.32.3

**Vėlesnė patikra.** [Wₒ bandyme](ffn-wo.md) ištaisytas per didelis diagnostinės FP16 kopijos ilgis. Pataisius kopiją, 127 kontroliniai MLX ir SDPA įrašai sutapo visuose keturiuose naujuose paleidimuose. Toliau pateikti pradinio bandymo matavimai.

[Suvestinė](ffn-sdpa-2026-12-16-summary.csv) · [Poriniai skirtumai](ffn-sdpa-2026-12-16-pairs.csv) · [Gradientų paklaidos](ffn-sdpa-2026-12-16-gradients.csv) · [Dėmesio išvesties paklaidos](ffn-sdpa-2026-12-16-projections.csv)

Į tą pačią ANE programą įtraukus pirmo sluoksnio SDPA, **visas apšilusio modelio mokymo žingsnis sutrumpėjo 0,149 ms (0,83 %)** prieš ankstesnį ANE variantą ir 0,102 ms (0,57 %) prieš optimizuotą MLX. Pranašumas išliko abiejuose paleidimuose. Energijos vidurkis sumažėjo, tačiau patikimo sutaupymo nenustatyta. Visi kontroliniai atsakymai sutapo. Tai atskiras FFN mokymo bandymas. Pagrindinis mokymo kodas ir modelio failai nepakeisti.

## Sparta ir energija

Abu paleidimai kartu, kiekvienam režimui po 1 152 matuotus žingsnius. Trukmė ir energija apima visų matuotų blokų sumą po apšilimo.

| Pirmo sluoksnio skaičiavimas | ms/žingsnį | Žetonų/s | Iš viso, s | mJ/žetoną | Iš viso, J |
|---|---:|---:|---:|---:|---:|
| Optimizuotas MLX | 17,969 | 14 247 | 20,6997 | 7,847 | 2 314,21 |
| ANE QKV | 17,969 | 14 247 | 20,7002 | 7,859 | 2 317,66 |
| ANE QKV ir RoPE | 18,015 | 14 211 | 20,7531 | 7,845 | 2 313,45 |
| **ANE QKV, RoPE ir SDPA** | **17,866** | **14 329** | **20,5818** | **7,802** | **2 301,03** |

Kiekvienoje eilutėje naujasis variantas lyginamas su kitu to paties paleidimo režimu. Teigiamas skirtumas reiškia sutaupymą. Skliaustuose pateiktas intervalas, gautas pakartotinai atrenkant matavimų poras.

| Palyginimo režimas | Pagreitėjimas | Sutaupyta laiko, % | Greitesnės poros | Sutaupyta energijos, % | Taupesnės poros |
|---|---:|---:|---:|---:|---:|
| ANE QKV ir RoPE | 1,0083× | 0,83 (0,55–1,08) | 43/48 | 0,54 (−0,45 iki 1,59) | 25/48 |
| ANE QKV | 1,0058× | 0,57 (0,31–0,84) | 41/48 | 0,72 (−0,14 iki 1,55) | 28/48 |
| Optimizuotas MLX | 1,0057× | 0,57 (0,35–0,74) | 46/48 | 0,57 (−0,06 iki 1,21) | 30/48 |

Pirmame ir atvirkštinės eilės paleidimuose žingsnis prieš ANE su RoPE sutrumpėjo atitinkamai 0,87 % ir 0,79 %, prieš MLX – 0,61 % ir 0,53 %. Porinių laiko skirtumų medianos buvo 0,83 % ir 0,56 %, energijos – 0,33 % ir 0,56 %. Energijos skirtumai prieš ANE su RoPE svyravo nuo −7,49 % iki +10,83 %.

Pats ANE kvietimas pailgėjo nuo 0,706 iki 1,048 ms. GPU nebereikia atlikti pirmo SDPA, o kol jis skaičiuoja likusius sluoksnius, ANE jau gali ruošti kito lango rezultatą. Dėl šio persidengimo ANE kvietimo laiko negalima pridėti prie viso žingsnio trukmės. Atskirai kiekvienos priežasties įtaka nematuota.

### Vienkartinės sąnaudos

SDPA programos paruošimas truko 226 ir 2 496 ms. Su „Metal“ įvesties paruošimu ir lentele gauta atitinkamai 286 ir 2 557 ms, 4,62 ir 31,47 J. Išvesties buferių kūrimas į šią sumą neįtrauktas. Naujiems buferiams papildomai reikėjo po 0,41 ir 0,43 ms, ankstesnių buferių kūrimo trukmė atskirai nematuota.

Pridėjus šias ANE ir įvesties paruošimo sąnaudas prie 576 matuotų žingsnių, vidutinė trukmė siekė **11,712 s** ir energija 1 168,56 J. Optimizuoto MLX tie patys žingsniai truko **10,350 s** ir sunaudojo 1 157,11 J. Bendras modelio įkėlimas, MLX kompiliavimas ir apšilimas čia neįtraukti. Per tokios trukmės bandymą papildomas ANE paruošimas neatsipirko. Jo trukmė smarkiai skyrėsi pakeitus kompiliavimo eilę, todėl tiksli atsipirkimo riba neaiški.

## Kas perduodama GPU

Vienas pirmojo sluoksnio ANE iškvietimas atlieka fiksuotų QKV svorių 1 × 1 konvoliuciją, Q ir K pozicinį posūkį bei kauke apribotą dėmesį. [MIL grafas](ffn_attention_mil.py) apskaičiuoja QKᵀ, pritaiko 1/√64 mastelį ir trikampę kaukę, eilutėmis atlieka „softmax“ ir sudaugina su V. Tai vienos sukompiliuotos programos operacijos. Atskiro specializuoto SDPA aparatinio bloko naudojimas netikrintas.

MLX per [bendrą FP16 buferį](ffn_apple.m) gauna tik dėmesio išvestį. [GPU skaičiavimas](ffn_standard.py) tęsiasi nuo išvesties projekcijos Wₒ ir liekamosios jungties. Kitų 11 sluoksnių dėmesys, visi FFN, jų gradientai ir „Adam“ lieka GPU. Pirmo sluoksnio įterpiniai, RMSNorm ir dėmesio svoriai fiksuoti. Šiai užduočiai nereikia diferencijuoti pirmojo dėmesio bloko. Ankstesnė [visų sluoksnių atgalinės eigos](ffn-attention.md) tikslumo problema lieka atskira.

| Pirmo sluoksnio išvestis | QKV ir RoPE ANE, SDPA GPU | QKV, RoPE ir SDPA ANE |
|---|---:|---:|
| FP16 matricos | 3 × 768 × 256 | 1 × 768 × 256 |
| Vienam žingsniui | 1 152 KiB | 384 KiB |
| 12 langų buferiai | 13,5 MiB | 4,5 MiB |

Išvesties apimtis sumažėjo **66,67 %**. Patikrinti skiriamų „IOSurface“ dydžiai, „Metal“ ir MLX pradžios adresų sutapimas, visų 2 359 296 naujos išvesties reikšmių tapatumas tarp buferio ir MLX. ANE vidinės dėmesio tikimybės į GPU neperduodamos. Prie programos prisidėjo viena 128 KiB FP16 priežastinė kaukė ir 128 B antraštė. Abiejų dydžių buferiai laikyti kartu palyginimui. Šie skaičiai nusako išvesties dydį, bendros atminties magistralės srautas nematuotas.

## Priežastinė kaukė ir tikslumas

[Patikroje](ffn_input.h) visiems 12 langų kiekvienoje iš 255 galimų ribų būsimos pozicijos pakeistos nuliais. Naudota ta pati sukompiliuota ANE programa su atskirais patikros buferiais. Visais 3 060 atvejų ankstesnės išvestys išliko identiškos bitais ir pirmos pakeistos pozicijos išvestis pakito. Nulinės pozicijos dėmesio išvestis sutapo su V. Šios patikros atliekamos prieš laiko matavimą.

Palyginta su MLX FP32 SDPA, gavusia tokias pačias ankstesnės ANE programos FP16 Q ir K reikšmes po RoPE bei V. Didžiausia viso lango santykinė L2 paklaida 0,293389 %, didžiausia absoliučioji paklaida 0,001230.

| 432 FFN gradientų matricų poros kiekviename palyginime | Didžiausia santykinė L2 |
|---|---:|
| ANE QKV prieš optimizuotą MLX | 0,190489 % |
| ANE QKV ir RoPE prieš optimizuotą MLX | 0,191751 % |
| ANE QKV, RoPE ir SDPA prieš optimizuotą MLX | 0,299222 % |
| ANE SDPA prieš ANE QKV ir RoPE | 0,277470 % |
| ANE SDPA prieš ANE QKV | 0,278879 % |

Kiekviename palyginime tikrinama po 36 FFN svorių matricas kiekvienoje iš 12 bendrų optimizuoto MLX būsenų. Santykis ‖g − g₀‖₂ / ‖g₀‖₂ skaičiuojamas kiekvienai matricai atskirai. Visi palyginimai išlaikė 0,5 % ribą.

## Atsakymų kokybė

Kiekvieno varianto svoriai po 12 „Adam“ atnaujinimų vertinti tuo pačiu kontroliniu skaičiavimu. Taip tikrinamas mokymo poveikis atsakymams. Generavimo per ANE sparta čia nematuota. Mažesnis vidutinis neigiamas logaritminis tikėtinumas (NLL) yra geriau.

| Režimas | NLL, 1 024 žetonai | NLL, dar 8 192 žetonai | Teisingi žetonai | Teisingi pasirinkimai | Su MLX sutapę tęsiniai |
|---|---:|---:|---:|---:|---:|
| Optimizuotas MLX | 0,662116709 | 0,703483408 | 7 231/9 216 | 6/8 | 4/4 |
| ANE QKV | 0,662116825 | 0,703483405 | 7 231/9 216 | 6/8 | 4/4 |
| ANE QKV ir RoPE | 0,662116706 | 0,703483414 | 7 231/9 216 | 6/8 | 4/4 |
| ANE QKV, RoPE ir SDPA | 0,662116991 | 0,703483540 | 7 231/9 216 | 6/8 | 4/4 |

Pradinis modelis pagrindinėje imtyje teisingai prognozavo 797/1 024 žetonų, NLL buvo 0,661987213. Po trumpo mokymo visi variantai teisingai prognozavo 799/1 024, nors NLL šiek tiek pablogėjo. SDPA varianto NLL viršijo MLX maždaug 0,00000028 pagrindinėje ir 0,00000013 papildomoje imtyje. Papildomoje imtyje sutapo visos 8 192 geriausios prognozės, iš jų 6 432 teisingos.

Sutapo visi aštuoni pasirinkimai, įskaitant abu klaidingus atsakymus į lietuviškus klausimus, ir keturi tęsiniai po 16 žetonų. Abiejuose paleidimuose kiekvieno režimo galutinių FFN svorių kontrolinės sumos sutapo su to paties režimo rezultatu. Trijų kontrolinių režimų 159 įrašai taip pat sutapo su [ankstesnio bandymo žurnalu](ffn-rope-2026-12-16.txt). Ilgo nepertraukiamo mokymo kokybė lieka nepatikrinta.

## Matavimo metodas

[Bandymo programa](ffn_sdpa.py) lygina keturis režimus. `fused` yra optimizuotas asinchroninis MLX su sujungtomis QKV ir W1/W3 projekcijomis. `fixed_table` perkelia pirmo sluoksnio QKV į ANE. `rope_table` perkelia ir RoPE. `sdpa_table` papildomai perkelia SDPA. Visų trijų ANE režimų įvesties duomenys tie patys. „Metal“ juos atrenka iš tos pačios paruoštos FP16 lentelės.

Per kiekvieną iš dviejų paleidimų išbandytos visos 24 režimų eilės, antrame paleidime jų seka bei ANE programų kompiliavimo tvarka apverstos. Vienas matuojamas blokas apima dvi 12 atnaujinimų sekas. Vienas žingsnis – 256 žetonai ir vienas „Adam“ atnaujinimas, mokymosi sparta 0,00001. Mokomos visų 12 sluoksnių FFN matricos, iš viso 56 623 104 parametrai. Kiekviena seka pradedama nuo tų pačių svorių ir nulinės optimizatoriaus būsenos. Vienam režimui iš viso teko 1 152 žingsniai, 294 912 apdorotų žetonų ir 3 072 skirtingos mokymo žetonų pozicijos. Tai kartotiniai trumpo mokymo matavimai.

[Laikmatis](ffn_input.py) apima įvestį, ANE iškvietimus, visą MLX skaičiavimą, optimizatorių ir GPU darbo pabaigos sulaukimą. Apšilimas, kompiliavimas ir kokybės tikrinimas atliekami atskirai. Energija vienam žetonui skaičiuojama iš visos sistemos CPU, GPU, ANE bei DRAM „IOReport“ skaitiklių sumos. Foninė apkrova neatimta. Tai lusto skaitikliai, o elektros suvartojimas iš tinklo netirtas.

[Suvestinės programa](ffn_rope_summary.py) sutaupymą skaičiuoja kaip 100 × (1 − naujo režimo suma / kontrolinio režimo suma). Kiekvienam iš 10 000 pakartojimų atskirai iš abiejų paleidimų atsitiktinai su grąžinimu atrenkama po 24 ištisas poras. Pateikti 2,5 ir 97,5 procentiliai. Jie nusako šių matavimų sklaidą. Turime tik du paleidimus viename kompiuteryje, gretimų blokų apkrova gali būti susijusi.

## Atkartojimas

[Pirmo paleidimo duomenys](ffn-sdpa-2026-12-16.csv) ir [žurnalas](ffn-sdpa-2026-12-16.txt) · [Antro paleidimo duomenys](ffn-sdpa-2026-12-16-repeat.csv) ir [žurnalas](ffn-sdpa-2026-12-16-repeat.txt)

Išsaugotus matavimus patikrina `python3 -B benchmarks/ffn_rope_summary.py --sdpa`. Naujam bandymui reikia vietinio „Stories110M“ modelio, „TinyStories“ duomenų, žodyno, MLX ir prieigos prie „Metal“, privačios ANE sąsajos bei energijos skaitiklių.

```sh
set -eu
make -C benchmarks apple
out=$(mktemp -d benchmarks/build/sdpa.XXXXXX)
python3 -B benchmarks/ffn_sdpa.py --smoke > "$out/smoke.csv" 2> "$out/smoke.txt"
python3 -B benchmarks/ffn_sdpa.py > "$out/first.csv" 2> "$out/first.txt"
python3 -B benchmarks/ffn_sdpa.py --reverse > "$out/repeat.csv" 2> "$out/repeat.txt"
python3 -B benchmarks/ffn_rope_summary.py --sdpa "$out/first" "$out/repeat"
```
