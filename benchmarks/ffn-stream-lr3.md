# 256 FFN atnaujinimai su 0,000003 mokymosi sparta

2026-12-16 · „NeuralForge“ · „Stories110M“ · „Apple M3 Ultra“ · macOS 26.2 · MLX 0.32.3

[Mokymosi spartų palyginimas](ffn-stream-lr3-2026-12-16-rates.csv) · [Laikas ir energija](ffn-stream-lr3-2026-12-16-summary.csv) · [Atsakymai](ffn-stream-lr3-2026-12-16-quality.csv) · [Gradientai](ffn-stream-lr3-2026-12-16-errors.csv)

**0,000003 geriau išsaugojo pradinio modelio kokybę nei 0,00001.** Po 256 atnaujinimų modelis teisingai prognozavo vienu žetonu mažiau už pradinį, o NLL buvo šiek tiek mažesnė. Visų kontrolinių atsakymų pasirinkimai ir tęsiniai išliko. Griežta 0,5 % gradientų paklaidos riba viršyta dviejose matricose. Patikimo spartos pranašumo prieš optimizuotą MLX nepavyko nustatyti.

## Sparta ir energija

Du paleidimai priešinga eilės tvarka, aštuonios [matavimų poros](ffn-stream-lr3-2026-12-16-pairs.csv). Lentelėje pateikti vienos 256 žingsnių sekos vidurkiai po apšilimo, įskaitant įvesties atrinkimą, ANE iškvietimus, viso modelio mokymo skaičiavimą, optimizatorių ir GPU sinchronizavimą.

| Režimas | 256 žingsniai, s | ms/žingsnį | Žetonų/s | J per seką | mJ/žetoną |
|---|---:|---:|---:|---:|---:|
| Optimizuotas MLX | 4,5625 | 17,822 | 14 364 | 490,27 | 7,481 |
| ANE ir MLX, Wₒ per GPU | 4,5572 | 17,801 | 14 381 | 487,48 | 7,438 |

Vidutiniškai mišrus režimas sutaupė **5,38 ms (0,12 %) ir 2,79 J (0,57 %)**. Greitesnis buvo 4 iš 8 porų, taupesnis 7 iš 8. Laiko sutaupymo intervalas nuo −0,023 iki +0,263 %, energijos nuo +0,237 iki +0,956 %. Per visus aštuonis kartojimus su ANE gauta 36,457 s ir 3 899,81 J, su MLX – 36,500 s ir 3 922,16 J. Bendras sistemos fonas skirtinguose paleidimuose kito. Ankstesnio ir dabartinio bandymų absoliučių energijos sąnaudų pokyčio negalima priskirti vien mokymosi spartai.

### Vienkartinis paruošimas

Papildomai išmatavome SDPA programos paruošimą, „Metal“ įvestį, lentelę ir bendrus buferius. Reikėjo 267 ir 297 ms, atitinkamai 4,51 ir 4,74 J. Pridėjus vidutines papildomas sąnaudas, viena seka su ANE truko **4,839 s ir sunaudojo 492,10 J**. Optimizuotas MLX truko **4,563 s ir sunaudojo 490,27 J**. Per vieną seką paruošimas neatsipirko nei laiko, nei energijos požiūriu. Bendras modelio įkėlimas, MLX kompiliavimas ir apšilimas čia neįtraukti.

## Ar išliko pradinė atsakymų kokybė

Su mažesne mokymosi sparta **visi aštuoni galutiniai pasirinkimai ir keturi tęsiniai po 16 žetonų sutapo su pradiniu modeliu**. Išliko ir abi klaidos lietuviškuose klausimuose. Visos 9 216 galutinių prognozių tarp optimizuoto MLX ir mišraus ANE bei MLX režimo sutapo.

| Modelio būsena | NLL | Teisingi žetonai iš 9 216 | Teisingi pasirinkimai | Su pradiniu modeliu sutapę tęsiniai |
|---|---:|---:|---:|---:|
| Pradinis modelis | 0,698629783 | 7 237 | 6/8 | 4/4 |
| 0,00001 · MLX | 0,701308162 | 7 218 | 6/8 | 2/4 |
| 0,00001 · ANE ir MLX | 0,701308241 | 7 218 | 6/8 | 2/4 |
| 0,000003 · MLX | 0,698538236 | 7 236 | 6/8 | 4/4 |
| 0,000003 · ANE ir MLX | 0,698538208 | 7 236 | 6/8 | 4/4 |

Vidutinis neigiamas logaritminis tikėtinumas (NLL) priklauso nuo tikimybių, kurias modelis priskyrė tikriesiems kitiems žetonams. Mažesnis NLL yra geriau. Teisingų prognozių skaičius priklauso tik nuo to, kuriam žetonui modelis suteikė didžiausią tikimybę. Dėl to NLL gali gerėti net šiek tiek sumažėjus teisingų prognozių skaičiui.

[Lyginant 36 tuos pačius vertinimo langus](ffn-stream-lr3-2026-12-16-quality_deltas.csv), mišraus režimo NLL sumažėjo 21 lange ir padidėjo 15 langų. Vidutinis pokytis nuo pradinio modelio −0,000092, intervalas nuo −0,000933 iki +0,000731. Ši imtis nepatvirtina nei pagerėjimo, nei pablogėjimo prieš pradinį modelį. Palyginti su 0,00001, NLL sumažėjo 28 iš 36 langų, vidutiniškai 0,002770.

| Po žingsnio | ANE ir MLX NLL | Teisingi žetonai | Pasikeitė nuo pradžios | Ištaisyta klaidų | Naujų klaidų |
|---|---:|---:|---:|---:|---:|
| 0 | 0,698629783 | 7 237 | 0 | 0 | 0 |
| 64 | 0,698540059 | 7 231 | 41 | 10 | 16 |
| 128 | 0,698427769 | 7 234 | 66 | 20 | 23 |
| 192 | 0,698394025 | 7 234 | 73 | 22 | 25 |
| 256 | 0,698538208 | 7 236 | 82 | 25 | 26 |

Iš 82 pasikeitusių prognozių 31 pozicijoje pasikeitė klaidingas atsakymas kitu klaidingu. Galutinis tikslumo pokytis nuo pradžios – vienu teisingu žetonu mažiau, apie −0,011 procentinio punkto. Palyginti su [0,00001 bandymu](ffn-stream.md), teisingų prognozių padaugėjo 18. Tarpiniuose 64, 128 ir 192 žingsnių vertinimuose nuo pradinio modelio skyrėsi vienas iš keturių tęsinių. Trumpi kontroliniai tęsiniai neaprėpia bendros pokalbių kokybės.

## Gradientų tikslumas ir kaupimasis

**0,5 % ribos išlaikyti nepavyko.** Kiekviename iš 256 žingsnių prieš atnaujinimą tikrinamos visų 12 sluoksnių dW1, dW2 ir dW3 matricos. Kiekvienam palyginimui tenka 9 216 matricų porų. Santykinė L2 paklaida skaičiuojama kiekvienai matricai atskirai kaip ‖g − g₀‖₂ / ‖g₀‖₂.

| Didžiausia vienos matricos paklaida | 0,00001 | 0,000003 | Virš ribos su 0,000003 |
|---|---:|---:|---:|
| MLX ir ANE su tais pačiais MLX svoriais | 0,495093 % | 0,583126 % | 2/9 216 |
| MLX ir ANE su atskirai mokytais svoriais | 0,508140 % | 0,566400 % | 2/9 216 |
| ANE abiem atvejais, skiriasi tik mokant gauti svoriai | 0,048940 % | 0,018213 % | 0/9 216 |

Abu viršijimai įvyko 168-ame žingsnyje pirmame sluoksnyje. Su vienodais svoriais dW1 paklaida siekė 0,583126 %, dW3 – 0,582406 %. Mokantis atskirai gauta atitinkamai 0,566400 % ir 0,565402 %. Ankstesnė probleminė dW3 matrica 233-iame žingsnyje šįkart tilpo į ribą, jos paklaida mokantis atskirai buvo 0,464156 %.

Ankstesnių atnaujinimų įtaka sumažėjo. Didžiausios šios įtakos vienai matricai mediana per pirmus 64 žingsnius siekė 0,00119 %, per paskutinius 64 – 0,00246 %. Bendra paklaida mokantis atskirai pagal tą patį rodiklį keitėsi nuo 0,22360 % iki 0,22621 %. Galutinis FFN svorių L2 skirtumas nuo MLX sumažėjo nuo 0,000984 % iki 0,000298 %. Vien pakeitus mokymosi spartą, pavienių skaičiavimo paklaidų pašalinti nepavyko.

### Kontrolinis tekstas

Tuo pačiu vertinimo langu penkis kartus skaičiuoti gradientai, nekeičiant svorių. Visais atvejais didžiausia paklaida teko pirmo sluoksnio dW3. Šie matavimai atskirti nuo mokymo langų.

| Po žingsnio | Tie patys MLX svoriai | Atskirai mokyti svoriai |
|---|---:|---:|
| 0 | 0,507979 % | 0,507979 % |
| 64 | 0,505301 % | 0,506368 % |
| 128 | 0,506921 % | 0,506347 % |
| 192 | 0,508333 % | 0,507975 % |
| 256 | 0,500417 % | 0,499022 % |

Viršijimas matomas dar prieš pirmą atnaujinimą. Tai rodo, kad jo negalima paaiškinti vien besikaupiančiais svorių skirtumais.

[Visos matricų poros](ffn-stream-lr3-2026-12-16-gradients.csv) · [Svoriai ir „Adam“ momentai](ffn-stream-lr3-2026-12-16-states.csv) · [Mokymo nuostoliai](ffn-stream-lr3-2026-12-16-losses.csv)

## Metodas

[Bandymo programoje](ffn_stream.py) pakeistas „Adam“ žingsnio daugiklis. [Optimizuoto MLX funkcijoje](ffn_standard.py) ankstesnis 0,00001 nustatymas liko numatytasis. Iš pirmojo svorių pokyčio ir abiejų momentų nepriklausomai įvertintas daugiklis abiem režimais buvo apie 0,00000299993. Pagrindinis mokymo kodas ir modelio failai nepakeisti.

Abiem režimais atnaujinti tie patys 56 623 104 FFN parametrai. Optimizuotas MLX (`fused`) naudoja kompiliuotą asinchroninį atnaujinimą, sujungtas QKV bei W1/W3 projekcijas. Mišrus režimas (`sdpa_table`) pirmo sluoksnio fiksuotą QKV, RoPE ir SDPA vykdo ANE. Wₒ ir liekamoji jungtis lieka GPU. Kiti sluoksniai ir optimizatorius abiem atvejais naudoja tą patį MLX kodą.

Išlaikyta ankstesnė [256 mokymo ir 36 vertinimo langų tvarka bei turinys](ffn-stream-lr3-2026-12-16-windows.csv). Viena mokymo seka apima 65 536 prognozes. Svoriai ir optimizatoriaus momentai tęsiami per visus 256 atnaujinimus. Kas 12 žingsnių laukiama GPU darbų pabaigos, kad būtų galima pakartotinai naudoti buferius. Vertinant svorius naudojamas bendras CPU FP32 kodas. Kontrolinis tekstas nedalyvauja svorių atnaujinimuose.

Kiekvienam matuojamam bandymui patikrintos 256 nuostolio reikšmės, galutiniai svoriai ir abiejų „Adam“ momentų SHA-256. Jie turi sutapti su atitinkamo režimo diagnostine seka. Abiejų mokymosi spartų pradinės būsenos, langai, pradinės prognozės ir atsakymai, pirmi gradientai ir pirmojo žingsnio nuostoliai lyginami tiesiogiai. Diagnostika, kokybės vertinimas ir kontrolinių sumų skaičiavimas neįtraukiami į matuojamą laiką.

Energija apskaičiuota iš CPU, GPU, ANE ir DRAM „IOReport“ skaitiklių sumos. Ji apima kitų procesų sąnaudas. Elektros suvartojimas iš tinklo nematuotas. [Suvestinės programa](ffn_stream_summary.py) 10 000 kartų su grąžinimu atrenka visų 256 žingsnių laiko ir energijos poras atskirai kiekviename paleidime. Kokybės pokyčiui atrenkami 36 poriniai vertinimo langai. Pateikiami 2,5 ir 97,5 procentiliai. Pakartotiniai tų pačių tekstų matavimai nepadidina nepriklausomos kokybės imties.

## Atkartojimas

[Pirmas paleidimas](ffn-stream-lr3-2026-12-16.csv) · [Pirmas žurnalas](ffn-stream-lr3-2026-12-16.txt) · [Atvirkštinė eilė](ffn-stream-lr3-2026-12-16-repeat.csv) · [Antras žurnalas](ffn-stream-lr3-2026-12-16-repeat.txt)

Išsaugotiems duomenims su vietiniu tekstynu ir ankstesniais 0,00001 žurnalais patikrinti pakanka `python3 -B benchmarks/ffn_stream_summary.py --learning-rate 3e-6`. Naujiems matavimams reikia „Stories110M“ modelio, žodyno, „TinyStories“ tekstyno, MLX bei prieigos prie „Metal“, privačios ANE sąsajos ir energijos skaitiklių.

```sh
set -eu
make -C benchmarks apple
out=$(mktemp -d benchmarks/build/stream-lr3.XXXXXX)
python3 -B benchmarks/ffn_stream.py --learning-rate 3e-6 --smoke > "$out/smoke.csv" 2> "$out/smoke.txt"
python3 -B benchmarks/ffn_stream.py --learning-rate 3e-6 > "$out/first.csv" 2> "$out/first.txt"
python3 -B benchmarks/ffn_stream.py --learning-rate 3e-6 --reverse > "$out/repeat.csv" 2> "$out/repeat.txt"
python3 -B benchmarks/ffn_stream_summary.py --learning-rate 3e-6 "$out/first" "$out/repeat"
```
