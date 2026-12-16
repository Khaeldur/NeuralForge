# QKV ir RoPE vienoje ANE programoje

2026-12-16 · „NeuralForge“ · „Stories110M“ · „Apple M3 Ultra“ · macOS 26.2 · MLX 0.32.3

[Suvestinė](ffn-rope-2026-12-16-summary.csv) · [Poriniai skirtumai](ffn-rope-2026-12-16-pairs.csv) · [Gradientai](ffn-rope-2026-12-16-gradients.csv) · [Q, K ir dėmesio paklaidos](ffn-rope-2026-12-16-projections.csv)

**RoPE veikia toje pačioje ANE programoje kaip QKV. Laiko ar energijos sutaupymo patvirtinti nepavyko.** Dažnai kaitaliojant režimus ANE kvietimas pailgėjo 0,236 ms, viso žingsnio vidurkis prieš ankstesnį variantą sutrumpėjo tik 0,002 ms, o energijos įvertis padidėjo 0,66 %. Atsakymai sutapo. Ankstesnį variantą su RoPE per GPU verta išlaikyti kaip kontrolę.

## Sparta ir energija

Pagrindiniam palyginimui pasirinktas trečias paleidimas, nes ankstesniuose ilgai iš eilės vykdyti vieno režimo blokai buvo jautrūs kintančiai sistemos apkrovai. Trečiame paleidime režimai keisti kas 24 žingsnius. Visos šešios eilės pakartotos po penkis kartus. Kiekvienam režimui iš viso teko 720 žingsnių. Trukmė ir energija apima visus 30 blokų.

| Variantas | Žingsnis, ms | Žetonų/s | mJ/žetoną | Visa trukmė, s | Energija, J |
|---|---:|---:|---:|---:|---:|
| Optimizuotas MLX | 17,981 | 14 237 | 7,690 | 12,947 | 1 417,39 |
| ANE QKV, RoPE per GPU | 17,988 | 14 231 | 7,639 | 12,952 | 1 408,03 |
| ANE QKV ir RoPE | 17,986 | 14 233 | 7,690 | 12,950 | 1 417,34 |

- **Prieš ankstesnį ANE.** Iš viso sutaupyta 1,54 ms per 720 žingsnių (0,012 %), sunaudota 9,31 J daugiau (0,66 %). Trumpesnis žingsnis 13 iš 30 porų, mažesnė energija 10 iš 30. Porinių skirtumų mediana rodo 0,16 % ilgesnį žingsnį ir 0,98 % daugiau energijos.
- **Prieš optimizuotą MLX.** Trukmė 3,50 ms ilgesnė (0,027 %), energijos skirtumas vos 0,05 J (0,004 % mažiau). Laimėta 13 iš 30 laiko ir 14 iš 30 energijos palyginimų.
- **Pats ANE kvietimas.** Vidurkis padidėjo nuo 0,508 iki 0,744 ms (+46,45 %). Jis pailgėjo visose 30 porų. Ankstesnio lango GPU darbas gali vykti tuo pačiu metu. Dėl to kvietimo trukmės pokytis į viso žingsnio kainą persikelia tik iš dalies.

### Apkrovos ir paleidimo įtaka

Pirmuose dviejuose paleidimuose kiekvieną režimą vykdėme po 120 žingsnių iš eilės. Išbandytos visos šešios trijų režimų vykdymo eilės, antrame paleidime jų seka ir abiejų ANE programų kompiliavimo tvarka apverstos. Pateikti visų paleidimų vidurkiai, įskaitant sulėtėjusius blokus.

| Paleidimas | MLX, ms / mJ žetonui | ANE QKV, ms / mJ žetonui | ANE QKV ir RoPE, ms / mJ žetonui | Galia per pauzes, W |
|---|---:|---:|---:|---:|
| 1 · 6 × 120 | 22,059 / 8,586 | 26,468 / 9,149 | 19,941 / 8,388 | 14,21 / 27,31 / 13,60 |
| 2 · 6 × 120 | 17,965 / 8,050 | 17,947 / 7,664 | 18,009 / 8,016 | 9,36 / 8,98 / 10,77 |
| 3 · 30 × 24 | 17,981 / 7,690 | 17,988 / 7,639 | 17,986 / 7,690 | 7,80 / 10,53 / 11,48 |

Pirmame paleidime atskiri blokai sulėtėjo iki 40,87 ms žingsniui. Aritmetinis 24,66 % sutrumpėjimas prieš ankstesnį ANE kituose paleidimuose nepasikartojo. Antro paleidimo žingsnis su RoPE ANE buvo 0,34 % ilgesnis, energijos sunaudota 4,59 % daugiau. Visų trijų paleidimų suma apima 6 480 matuotų žingsnių.

Vienkartinis ANE ir „Metal“ paruošimas su RoPE užtruko 496,2, 427,1 ir 608,9 ms, ankstesnis variantas – 284,3, 402,1 ir 290,5 ms. Trečiame paleidime su šiomis sąnaudomis ankstesnio ANE 720 žingsnių kainavo 13,242 s ir 1 424,71 J, naujo – 13,559 s ir 1 448,49 J. Įskaičiuotas konkrečios programos kompiliavimas ir įvesties paruošimas. Bendras modelio įkėlimas, kontrolinės programos patikra, bendrų išvesties buferių susiejimas ir MLX apšilimas neįtraukti. Šių trukmių negalima laikyti visos programos paleidimo laiku.

## Kas vykdoma

- `fused` yra optimizuotas asinchroninis MLX su sujungtomis QKV bei W1/W3 projekcijomis. Visas skaičiavimas vyksta GPU.
- `fixed_table` yra [ankstesnė kontrolė](ffn-qkv.md). GPU iš paruoštos FP16 lentelės surenka įvestį. ANE viena 1 × 1 konvoliucija atlieka fiksuotas pirmo sluoksnio QKV projekcijas, o GPU taiko RoPE ir skaičiuoja dėmesį.
- `rope_table` naudoja tą pačią įvestį ir vieną [ANE programą](ffn_input.h) su [RoPE operacijomis](ffn_attention_mil.py) po konvoliucijos. Visų 12 Q ir 12 K galvų koordinatės pasukamos pagal žetono poziciją. MLX pirmojo sluoksnio RoPE praleidžia, kauke apribotas dėmesys (SDPA) lieka GPU. Kituose 11 sluoksnių RoPE vykdomas kaip anksčiau.

Sudarant programą kiekvienos Q ir K galvos svorių eilutės perrikiuojamos. Pirmi 32 kanalai atitinka lygines koordinates, kiti 32 – nelygines. Po posūkio abiem vektoriams išlaikoma ta pati tvarka, todėl skaliarinė sandauga matematiškai nesikeičia. Į įprastą tvarką grįžtama tik atliekant atskirą paklaidos patikrą. V koordinatės lieka pradine tvarka. Papildomai įtrauktos dvi 32 × 256 FP16 sinuso ir kosinuso lentelės, iš viso 32 KiB duomenų ir 256 B antraščių. Dvylika įvesties buferių ir toliau užima 4,5 MiB. Abiejų ANE variantų įvesties ir išvesties buferiai bendri.

## Tikslumas

Tiesioginei patikrai iš ankstesnio ANE varianto paimti tie patys FP16 Q ir K vektoriai, jiems GPU pritaikytas MLX FP32 RoPE. Palygintos visų 12 langų 256 pozicijos. Patikrinta nulinė pozicija, visi 2 359 296 V elementai sutapo bitais. SDPA palygintas tiesiogiai su tokia tvarka, kokią gauna GPU.

| Didžiausia paklaida per 12 langų | Santykinė L2 | Absoliučioji |
|---|---:|---:|
| Q po RoPE | 0,034166 % | 0,010477 |
| K po RoPE | 0,033488 % | 0,007944 |
| SDPA išvestis | 0,046934 % | 0,001040 |

Kiekvienoje iš 12 optimizuoto MLX svorių būsenų patikrinta po 36 FFN gradientų matricas. Kiekvienai matricai atskirai skaičiuota ‖g − g₀‖₂ / ‖g₀‖₂. Didžiausia santykinė paklaida prieš MLX prieš perkėlimą buvo 0,190489 %, po perkėlimo 0,191751 %. Tiesiogiai lyginant abu ANE variantus didžiausia paklaida siekė 0,039082 %. Visos trys grupės po 432 patikras tilpo į 0,5 % ribą.

## Atsakymai

Po 12 atnaujinimų rezultatai vertinti tuo pačiu CPU FP32 kodu. Tris kartus pakartojus bandymą kiekvienam režimui gauti tie patys svorių SHA-256 ir tikslumo rodikliai. Tarp abiejų ANE variantų galutiniai FFN svoriai bitais skiriasi.

| Variantas | NLL, 1 024 žetonai | NLL, 8 192 žetonai | Teisingi žetonai | Teisingi pasirinkimai |
|---|---:|---:|---:|---:|
| Optimizuotas MLX | 0,662116709 | 0,703483408 | 7 231/9 216 | 6/8 |
| ANE QKV, RoPE per GPU | 0,662116825 | 0,703483405 | 7 231/9 216 | 6/8 |
| ANE QKV ir RoPE | 0,662116706 | 0,703483414 | 7 231/9 216 | 6/8 |

Pagrindinėje imtyje teisingi 799/1 024, papildomuose 32 languose 6 432/8 192. Visose 8 192 papildomose pozicijose trys režimai pasirinko tuos pačius žetonus. Vienodi visi aštuoni pasirinkimai, klaidingi abu lietuviški atsakymai. Keturi tęsiniai po 16 žetonų sutapo žetonas į žetoną. Pradinė pagrindinės imties NLL buvo 0,661987213 ir 797 teisingos prognozės. NLL visiems variantams nežymiai pablogėjo. Gautas panašus trumpalaikis rezultatas, kuris neįrodo geresnės atsakymų kokybės.

## Matavimo metodas

[Bandymas](ffn_rope.py) remiasi [bendru laikmačiu](ffn_input.py), [MLX skaičiavimais](ffn_standard.py) ir [CPU FP32 vertinimu](ffn_stories.h). Kiekvieną 256 žetonų langą atitinka vienas „Adam“ atnaujinimas, mokymosi sparta 0,00001. Mokomos visų 12 sluoksnių FFN matricos, iš viso 56 623 104 parametrai. Po kiekvienų 12 atnaujinimų vėl naudojami tie patys pradiniai svoriai ir nuliniai optimizatoriaus momentai. Vienas paleidimas kiekvienam režimui apima 720 žingsnių, 184 320 apdorotų žetonų ir 3 072 skirtingas mokymo žetonų pozicijas.

Žingsnio trukmė apima įvestį, ANE kvietimą, MLX, „Adam“ ir GPU darbo pabaigos sulaukimą. Programų paruošimas, apšilimas, atminties kopijos tikslumo patikrai ir atsakymų vertinimas atliekami už laikmačio ribų. „IOReport“ CPU, GPU, ANE ir DRAM skaitikliai apima visos sistemos darbą. Fono energija neatimta. Vertinamas trumpas FFN mokymas. Ilgalaikė kokybė ir atsakymų generavimo greitis netirti.

## Atkartojimas

[Pirmas matavimas](ffn-rope-2026-12-16.csv) ir [žurnalas](ffn-rope-2026-12-16.txt) · [Atvirkštinė eilė](ffn-rope-2026-12-16-repeat.csv) ir [žurnalas](ffn-rope-2026-12-16-repeat.txt) · [Dažnas režimų kaitaliojimas](ffn-rope-2026-12-16-interleaved.csv) ir [žurnalas](ffn-rope-2026-12-16-interleaved.txt)

Esamiems rezultatams patikrinti pakanka `python3 -B benchmarks/ffn_rope_summary.py`. Naujam bandymui reikia vietinio „Stories110M“ modelio, „TinyStories“ žetonų, žodyno, MLX ir prieigos prie „Metal“, privačios ANE sąsajos bei energijos skaitiklių. Iš projekto šaknies vykdomos komandos pateiktos žemiau.

```sh
set -eu
make -C benchmarks apple
out=$(mktemp -d benchmarks/build/rope.XXXXXX)
python3 -B benchmarks/ffn_rope.py --smoke > "$out/smoke.csv" 2> "$out/smoke.txt"
python3 -B benchmarks/ffn_rope.py > "$out/first.csv" 2> "$out/first.txt"
python3 -B benchmarks/ffn_rope.py --reverse > "$out/repeat.csv" 2> "$out/repeat.txt"
python3 -B benchmarks/ffn_rope.py --interleave > "$out/short.csv" 2> "$out/short.txt"
python3 -B benchmarks/ffn_rope_summary.py "$out/first" "$out/repeat" "$out/short"
```
