# 256 nuoseklūs FFN atnaujinimai su naujais tekstais

2026-12-16 · „NeuralForge“ · „Stories110M“ · „Apple M3 Ultra“ · macOS 26.2 · MLX 0.32.3

[Spartos suvestinė](ffn-stream-2026-12-16-summary.csv) · [Poriniai skirtumai](ffn-stream-2026-12-16-pairs.csv) · [Gradientų paklaidos](ffn-stream-2026-12-16-errors.csv) · [Svoriai ir „Adam“](ffn-stream-2026-12-16-states.csv) · [Kokybė](ffn-stream-2026-12-16-quality.csv)

**Palikus Wₒ GPU ir perkėlus tik pirmo sluoksnio QKV, RoPE bei SDPA į ANE, galutinės prognozės sutapo su optimizuotu MLX.** Abiejų režimų kontrolinės imties NLL šiek tiek pablogėjo nuo pradinio modelio. Vidutinė apšilusio modelio 256 žingsnių trukmė sumažėjo 9,45 ms, energija – 9,89 J. Vienkartinis ANE paruošimas per tokią seką laiko atžvilgiu neatsipirko.

## Sparta ir energija

Du paleidimai, aštuonios poros. Lentelėje pateikti vienos 256 žingsnių sekos vidurkiai po apšilimo. Kiekviena seka prasideda nuo tų pačių pradinio modelio svorių. Kartojimai skirti matavimo sklaidai įvertinti.

| Režimas | 256 žingsniai, s | ms/žingsnį | Žetonų/s | J per seką | mJ/žetoną |
|---|---:|---:|---:|---:|---:|
| Optimizuotas MLX | 4,5726 | 17,862 | 14 332 | 510,43 | 7,789 |
| ANE ir MLX, Wₒ per GPU | 4,5631 | 17,825 | 14 362 | 500,54 | 7,638 |

Mišrus režimas buvo greitesnis 6 iš 8 porų. Vidutiniškai trukmė sumažėjo **0,21 %** (porų atrankos intervalas nuo −0,05 iki +0,53 %). Tokio skirtumo nepakanka tvirtai spartos išvadai. Pats ANE iškvietimas užėmė vidutiniškai 1,132 ms, įvesties atrinkimas – 0,037 ms vienam žingsniui. ANE ir GPU darbai gali persidengti.

Energijos sumažėjo **1,94 %** (nuo +0,49 iki +3,15 %), taupesnės 6 iš 8 porų. Pirmame paleidime skirtumas siekė 3,29 %, antrame 0,57 %. Didžiausia skirtumo dalis teko CPU skaitikliams, kurie matuoja ir foninę apkrovą. Tai konkrečių bandymų rezultatas. Ilgalaikis energijos pranašumas dar neaiškus.

### Vienkartinės sąnaudos

Papildomai išmatavome SDPA programos paruošimą, „Metal“ įvestį, lentelę ir bendrus buferius. Pirmą kartą reikėjo 227 ms ir 2,25 J, antrą – 648 ms ir 9,93 J. Pridėjus vidutines papildomas sąnaudas vienai sekai, su ANE gauname **5,001 s ir 506,63 J**, su MLX – **4,573 s ir 510,43 J**. Bendras modelio įkėlimas, MLX kompiliavimas, apšilimas bei diagnostika čia neįtraukti. Per visus aštuonis matuotus kartojimus be paruošimo gauta 36,505 s ir 4 004,31 J su ANE bei 36,581 s ir 4 083,47 J su MLX.

## Ar gradientų paklaidos kaupiasi

**Ankstesnių atnaujinimų įtaka didėjo, tačiau liko maža.** Per pirmus 64 žingsnius jos mediana pagal didžiausią vienos matricos paklaidą žingsnyje buvo 0,00376 %, per paskutinius 64 – 0,00687 %. Abiem modeliams mokantis savarankiškai, bendros paklaidos mediana per tuos pačius laikotarpius pasikeitė nuo 0,22363 % iki 0,22671 %. Nuolatinio bendros paklaidos augimo nematyti. Griežta 0,5 % riba vieną kartą viršyta.

Kiekviename iš 256 žingsnių prieš atnaujinimą lygintos visų 12 sluoksnių dW1, dW2 ir dW3 matricos. Santykinė L2 paklaida yra ‖g − g₀‖₂ / ‖g₀‖₂. Žemiau pateikti trys atskiri palyginimai. Kiekvienas apima 9 216 matricų porų.

| Kas lyginama | Didžiausia vienos matricos paklaida | Virš 0,5 % | Didžiausia visų 36 matricų bendra L2 per žingsnį |
|---|---:|---:|---:|
| MLX ir ANE su tais pačiais MLX svoriais (`shared`) | 0,495093 % | 0 | 0,103832 % |
| MLX ir ANE su kiekvieno atskirai mokytais svoriais (`trajectory`) | 0,508140 % | 1 | 0,103522 % |
| Tas pats ANE skaičiavimas su abiejų variantų svoriais (`history`) | 0,048940 % | 0 | 0,018453 % |

Didžiausias skirtumas pasirodė 233-iame žingsnyje pirmojo sluoksnio dW3 matricoje. Pirmas palyginimas rodo dabartinio skaičiavimo įtaką, trečias išskiria jau skirtingų svorių įtaką. Šios santykinės normos nesumuojamos. Bendrai L2 sujungiami visų 36 matricų kvadratų sumų skaitikliai ir vardikliai. [Kiekvienos matricos duomenys](ffn-stream-2026-12-16-gradients.csv) ir [kiekvieno mokymo žingsnio nuostolis](ffn-stream-2026-12-16-losses.csv).

| Žingsniai | Didžiausia paklaida su vienodais svoriais | Didžiausia paklaida mokantis atskirai | Ankstesnių atnaujinimų įtakos mediana¹ |
|---|---:|---:|---:|
| 1–64 | 0,47469 % | 0,47417 % | 0,00376 % |
| 65–128 | 0,44057 % | 0,44664 % | 0,00524 % |
| 129–192 | 0,39245 % | 0,36791 % | 0,00618 % |
| 193–256 | 0,49509 % | 0,50814 % | 0,00687 % |

¹ Kiekviename žingsnyje parenkama didžiausia `history` paklaida iš 36 matricų. Tuomet apskaičiuojama 64 reikšmių mediana.

### Tas pats kontrolinis tekstas

Kad būtų galima atskirti svorių pokytį nuo tekstų įvairovės, pirmasis vertinimo langas penkis kartus panaudotas tik gradientams patikrinti. Pagal jį svoriai neatnaujinti. Didžiausia dW3 paklaida jau prieš mokymą siekė 0,50798 %. Šis langas rodo, kad ribos viršijimas galimas ir be ankstesnių atnaujinimų.

| Po žingsnio | Tie patys MLX svoriai | Atskirai mokyti svoriai | Ankstesnių atnaujinimų įtaka | Visų FFN svorių L2 skirtumas nuo MLX |
|---|---:|---:|---:|---:|
| 0 | 0,50798 % | 0,50798 % | 0 % | 0 % |
| 64 | 0,49681 % | 0,50010 % | 0,01056 % | 0,000884 % |
| 128 | 0,49753 % | 0,49695 % | 0,01603 % | 0,000918 % |
| 192 | 0,50356 % | 0,50310 % | 0,01508 % | 0,000952 % |
| 256 | 0,48095 % | 0,47618 % | 0,01866 % | 0,000984 % |

Po 256 atnaujinimų svorių skirtumas sudarė 0,164 % MLX svorių pokyčio nuo pradinio modelio. „Adam“ pirmojo momento santykinė L2 paklaida siekė 0,04632 %, antrojo – 0,01198 %. Vienas tekstų rinkinys ir 256 žingsniai neleidžia numatyti ilgesnio mokymo stabilumo.

## Atsakymų kokybė

Vertinome abu svorių rinkinius vienodu CPU FP32 kodu su 36 mokymui nenaudotais langais. Mažesnis vidutinis neigiamas logaritminis tikėtinumas (NLL) yra geriau. Skaičiuojamas visų 9 216 žetonų vidurkis, o [CSV](ffn-stream-2026-12-16-quality.csv) atskirai pateikia ir ankstesnes 1 024 bei 8 192 žetonų imtis.

| Po žingsnio | MLX NLL | ANE ir MLX NLL | Teisingi žetonai MLX | Teisingi žetonai ANE ir MLX | Skirtingos prognozės |
|---|---:|---:|---:|---:|---:|
| 0 | 0,698629783 | 0,698629783 | 7 237 | 7 237 | 0 |
| 64 | 0,699325746 | 0,699326140 | 7 232 | 7 232 | 0 |
| 128 | 0,699693812 | 0,699693852 | 7 226 | 7 226 | 0 |
| 192 | 0,700289401 | 0,700289422 | 7 223 | 7 224 | 1 |
| 256 | 0,701308162 | 0,701308241 | 7 218 | 7 218 | 0 |

Galutinė NLL su ANE buvo 0,000000079 didesnė nei MLX. **Palyginti su pradiniu modeliu, abiem atvejais teisingų prognozių sumažėjo 19**, tikslumas krito apie 0,206 procentinio punkto. Pablogėjimo priežastis šiame bandyme nenustatyta. Vienos mokymo sekos nepakanka įvertinti pokyčio reikšmingumui kituose tekstuose.

Visuose vertinimo taškuose abiejų režimų rezultatai sutapo pagal aštuonis pasirinkimus (šeši teisingi, abu lietuviški klaidingi) ir keturis 16 žetonų tęsinius. Po mokymo du iš keturių tęsinių skyrėsi nuo pradinio modelio. Pavyzdžiui, po „Once upon a time, in a small house, there lived a girl named“ pradinis modelis tęsė „Lily. She had a big, soft bed that she loved to sleep in“, o abu mokyti variantai – „Lily. She had a big, red ball that she loved to play with“. Šis sutapimas parodo dviejų vykdymo variantų nuoseklumą. Platesnei kalbinei kokybei įvertinti keturių tęsinių nepakanka.

## Metodas

[Bandymo programa](ffn_stream.py) naudoja tą patį „Stories110M“ kontrolinį tašką abiem režimams. Optimizuotas MLX (`fused`) vykdo kompiliuotą asinchroninį atnaujinimą, sujungia QKV ir W1/W3 projekcijas. Mišrus variantas (`sdpa_table`) perkelia pirmo sluoksnio fiksuotą QKV, RoPE ir SDPA į ANE. „Metal“ atrenka normalizuotas įvestis iš FP16 lentelės, ANE išvestį MLX skaito iš bendro 384 KiB buferio. Wₒ, liekamoji jungtis ir tolesnis mokymas lieka GPU. Atnaujinami tik visų 12 sluoksnių FFN svoriai (56 623 104 parametrai), FP32 „Adam“, mokymosi sparta 0,00001. Pagrindinis mokymo kodas bei modelio failai nepakeisti.

[Duomenų atranka](ffn_stream_windows.py) iš vietinio „TinyStories“ failo parenka 256 naujus, tarpusavyje nepersidengiančius langus. Nuo ketvirčio failo kas 16 384 žetonus ieškoma istorijos pradžios. Viename lange 257 žetonų identifikatoriai sudaro 256 įvesties ir kito žetono poras. Bendrai 65 536 prognozės per mokymo seką. Patikrinta, kad šie langai nesikerta ir nesidubliuoja su ankstesniais 12 mokymo ir 36 vertinimo langais. [Pozicijos ir SHA-256](ffn-stream-2026-12-16-windows.csv). Pradinio modelio ankstesnių mokymų duomenų istorija netikrinta.

Vienos sekos pradžioje svoriai ir abu „Adam“ momentai inicijuojami vieną kartą. Žingsnio numeris didėja nuo 1 iki 256. Abiem režimais kas 12 žingsnių laukiama GPU darbų pabaigos, kad būtų saugu pakartotinai naudoti buferius. Paskutinėje grupėje lieka 4 langai. Šiose ribose mokymo būsena išlaikoma. Į kiekvieną ANE iškvietimą patenka vieno lango aktyvacijos.

Išsami gradientų ir atsakymų diagnostika vykdoma atskirai. Jos būsena išlaikoma ir per patikras. Matuojant visą 256 žingsnių seką, diagnostikos, vertinimo bei svorių kopijavimo nėra. Laikmatis apima duomenų perdavimą į ANE, skaičiavimą, optimizatorių ir GPU sinchronizavimą. Po kiekvienos sekos sutikrinamos visos 256 mokymo nuostolio reikšmės bei galutinių FFN svorių ir abiejų momentų SHA-256 su atitinkamo režimo diagnostine seka. Bendrą pradinę būseną patikriname pakartotinai. Dviejų paleidimų diagnostika turi sutapti.

Energija apskaičiuota iš CPU, GPU, ANE ir DRAM „IOReport“ skaitiklių sumos. Įtrauktas sistemos fonas. Elektros sąnaudos iš tinklo nematuotos. Kiekvienoje poroje abu režimai mokosi iš tų pačių langų ta pačia tvarka. Per paleidimą keturios poros, režimai paeiliui pradeda pirmi. Antrame paleidime eilė apversta. Santaupos skaičiuojamos kaip 100 × (1 − mišraus režimo suma / MLX suma). Intervalams įvertinti 10 000 kartų iš kiekvieno paleidimo su grąžinimu atrenkamos keturios ištisos poros ir imami 2,5 bei 97,5 procentiliai. Du paleidimai viename kompiuteryje neapibūdina visų apkrovų.

## Atkartojimas

[Pirmo paleidimo CSV](ffn-stream-2026-12-16.csv) · [Pirmo paleidimo žurnalas](ffn-stream-2026-12-16.txt) · [Antro paleidimo CSV](ffn-stream-2026-12-16-repeat.csv) · [Antro paleidimo žurnalas](ffn-stream-2026-12-16-repeat.txt)

Išsaugotiems rezultatams su vietiniu tekstynu patikrinti pakanka `python3 -B benchmarks/ffn_stream_summary.py`. Naujiems matavimams reikia modelio, žodyno, tekstyno, MLX ir prieigos prie „Metal“, privačios ANE sąsajos bei energijos skaitiklių.

```sh
set -eu
make -C benchmarks apple
out=$(mktemp -d benchmarks/build/stream.XXXXXX)
python3 -B benchmarks/ffn_stream.py --smoke > "$out/smoke.csv" 2> "$out/smoke.txt"
python3 -B benchmarks/ffn_stream.py > "$out/first.csv" 2> "$out/first.txt"
python3 -B benchmarks/ffn_stream.py --reverse > "$out/repeat.csv" 2> "$out/repeat.txt"
python3 -B benchmarks/ffn_stream_summary.py "$out/first" "$out/repeat"
```
