# ANE įvestis iš „Metal“ ir palyginimas su optimizuotu MLX

2026-12-16 · „NeuralForge“ · „Apple M3 Ultra“ · macOS 26.2 · MLX 0.32.3 · Python 3.14.10

[Visi režimai](ffn-input-2026-12-16-summary.csv) · [Poriniai skirtumai](ffn-input-2026-12-16-pairs.csv) · [FFN gradientai](ffn-input-2026-12-16-gradients.csv)

**Įvesties paruošimas per „Metal“ sutrumpėjo iki 38 µs, o visas žingsnis prieš ankstesnį ANE variantą sutrumpėjo 54 µs.** Didžioji ankstesnio CPU darbo dalis vyko lygiagrečiai su GPU. Greičiausia buvo FP16 lentelė, mažiausią vidutinę energiją parodė tiesioginis „Metal“ skaičiavimas. Įskaičiavus naujų buferių ir programų paruošimą 960 žingsnių bandymuose laiko sutaupyti nepavyko.

## Sparta ir energija

Abiejų paleidimų vidurkiai. Įvesties laikas apima GPU komandų pateikimą ir laukimą, padalytą iš 12 žingsnių. MLX atskirai ANE įvesties neruošia.

| Variantas | ANE įvestis, µs | Žingsnis, ms | Žetonų/s | mJ/žetoną | 1 920 žingsnių, s | Energija, J |
|---|---:|---:|---:|---:|---:|---:|
| Optimizuotas MLX | – | 17,818 | 14 367 | 7,939 | 34,211 | 3 902,1 |
| ANE, įvestis per CPU | 495,5 | 17,803 | 14 379 | 7,899 | 34,182 | 3 882,7 |
| ANE, „Metal“ lentelė | 38,1 | **17,749** | **14 423** | 7,702 | 34,079 | 3 785,6 |
| ANE, tiesioginis „Metal“ | 59,3 | 17,771 | 14 406 | **7,617** | 34,120 | **3 744,0** |

| Palyginimas | Laiko sutaupyta | Trumpesnis žingsnis | Energijos sutaupyta | Mažesnė energija |
|---|---:|---:|---:|---:|
| Lentelė prieš CPU ruošiamą ANE | 0,30 % | 11/16 | 2,50 % | 11/16 |
| Tiesioginis prieš CPU ruošiamą ANE | 0,18 % | 10/16 | 3,57 % | 11/16 |
| Lentelė prieš optimizuotą MLX | 0,39 % | 11/16 | 2,99 % | 12/16 |
| Tiesioginis prieš optimizuotą MLX | 0,27 % | 10/16 | 4,05 % | 14/16 |

Įvesties paruošimui sutaupyta 92,31 % su lentele ir 88,02 % skaičiuojant tiesiogiai. Pačių „Metal“ komandų vykdymas GPU užėmė vidutiniškai 5,1 ir 10,1 µs vienam žingsniui. Komandų pateikimas CPU užėmė apie 2 µs. Visas procesas per antrą paleidimą CPU dirbo vidutiniškai 6,098 ms vienam žingsniui su MLX, 6,075 ms su ankstesniu ANE, 5,819 ms su lentele ir 6,032 ms su tiesioginiu variantu. Abu nauji variantai pagal proceso CPU laiką aplenkė ankstesnį ANE tik 4 iš 8 porų.

**Energijos įverčio neapibrėžtumas didesnis už spartos.** Tiesioginio varianto energijos skirtumas prieš MLX per pirmą paleidimą siekė 6,95 %, pakartojus – 0,92 %. Visų 16 porinių skirtumų mediana 1,85 %. Pirmo paleidimo pauzėse skaitiklių galios suma buvo 27,2, 12,1 ir 14,3 W, antro – 9,9, 9,5 ir 8,8 W. Iš vidutinio 0,322 mJ/žetoną skirtumo apie 0,277 mJ/žetoną tenka sistemos CPU skaitikliams, kuriuos veikia kiti procesai. Todėl 4,05 % negalima priskirti vien programos pakeitimui. Lyginant abu „Metal“ variantus tiesioginis naudojo mažiau energijos 7 iš 16 porų.

## Vienkartinės sąnaudos

Palyginimo pagrindas yra jau veikiantis ANE su CPU ruošiama įvestimi. Įskaičiuotas papildomas „Metal“ bibliotekos, programos, lentelės arba FP32 kopijos, buferių ir ANE užklausų paruošimas. Abu variantai dalijasi tuo pačiu pradiniu „Metal“ paruošimu. Kiekvienam atskirai priskirta visa jo kaina.

| Variantas | Papildomi duomenys | Paruošimas per abu paleidimus, ms | Vidutinė paruošimo energija | Pokytis per 960 žingsnių su paruošimu |
|---|---:|---:|---:|---:|
| Lentelė | 91,88 MiB | 65,4 ir 153,5 | 3,38 J | 57,8 ms ilgiau, 45,2 J mažiau |
| Tiesioginis | 138,76 MiB | 18,0 ir 114,9 | 1,94 J | 35,1 ms ilgiau, 67,4 J mažiau |

Abiem variantams reikia po 45 MiB dvylikai įvesties buferių ir 6 KiB žetonų ID. Prie jų prisideda 46,875 MiB FP16 lentelė arba 93,75 MiB FP32 įterpinių ir 3 KiB RMSNorm svorių. Nurodyti loginiai duomenų dydžiai. Bandymo metu abiejų variantų duomenys laikyti kartu. MLX atminties skaitiklis šių papildomų buferių neapima.

Pagal vidutinę papildomą paruošimo kainą ir vidutinį sutaupymą, suapvalinus iki pilnos 12 žingsnių sekos, abu variantai atsipirktų maždaug po 2 040 žingsnių. Tai ekstrapoliacija. Kiekvienas atskiras paleidimas turėjo po 960 matuotų žingsnių režimui. Bendra ANE programos kompiliavimo ir QKV svorių įkėlimo trukmė buvo 412,5 ir 399,7 ms. Ji papildomai svarbi paleidžiant iš naujo ir nepatenka į šį palyginimą tarp ANE variantų.

## Ką atlieka kiekvienas įrenginys

Visų režimų pagrindas yra [asinchroninis MLX su sujungtomis matricomis](ffn-apple.md). „Stories110M“ turi 12 sluoksnių. Kiekvienas žingsnis atnaujina 56 623 104 FFN parametrus, po tris matricas kiekviename sluoksnyje. „Adam“ mokymosi žingsnis 0,00001. Įterpiniai, dėmesio projekcijos ir RMSNorm svoriai fiksuoti. Pirmo sluoksnio QKV galima skaičiuoti nepriklausomai nuo ankstesnio „Adam“ atnaujinimo.

- `fused` viską skaičiuoja MLX per GPU. Sujungtos QKV ir W1/W3 matricos.
- `fused_share16` yra ankstesnis ANE variantas. CPU iš žetonų atrenka įterpinius, atlieka RMSNorm ir sudeda FP16 įvestį. ANE skaičiuoja pirmo sluoksnio QKV, MLX per bendrą FP16 buferį gauna projekcijas.
- `metal_table` vieną kartą per CPU su tais pačiais „Accelerate“ veiksmais normalizuoja 32 000 įterpinių ir paruošia FP16 lentelę. GPU atrenka eilutes, transponuoja 16 × 16 blokais ir rašo tiesiai į ANE įvestį. Pasikeitus įterpiniams arba pirmo RMSNorm svoriams lentelę reikėtų sudaryti iš naujo.
- `metal_direct` GPU atrenka pradinius FP32 įterpinius, atlieka RMSNorm ir įrašo FP16 tiesiai į ANE įvestį. Normalizuotos lentelės nereikia. Šioje versijoje GPU turi atskirą pradinių FP32 duomenų kopiją.

Abiejuose naujuose variantuose CPU pateikia „Metal“ komandas, sulaukia jų pabaigos ir iškviečia ANE. Kiekvienai 12 langų sekai GPU iš žetonų iš naujo užpildo visus 12 „IOSurface“ buferių. Kiekvienoje eilutėje keičiasi pirmos 256 reikšmės, kitos 2 304 saugo QKV svorius. Prieš bandymą patikrinti visi svoriai, įvestys ir ANE išvestys. Išvesties buferiai vėl rašomi tik sulaukus MLX pabaigos. Viena ANE programa sukompiliuota vieną kartą per paleidimą. Likusi dėmesio dalis, FFN, gradientai ir „Adam“ lieka GPU.

## Tikslumas ir atsakymai

Gradientai lyginti su optimizuotu `fused` tose pačiose 12 MLX svorių būsenų. Kiekvienai iš 36 matricų skaičiuota ‖Δg‖₂ / ‖g MLX‖₂. Patikrinta po 432 matricas kiekvienam iš trijų ANE režimų. Visos 1 296 patikros pakartotos antruoju paleidimu.

| Variantas | Didžiausia FFN gradientų L2 | Kontrolinė NLL | Teisingi žetonai |
|---|---:|---:|---:|
| Optimizuotas MLX | Atskaitos taškas | 0,662116709 | 799/1 024 |
| ANE, įvestis per CPU | 0,190489 % | 0,662116825 | 799/1 024 |
| ANE, „Metal“ lentelė | 0,190489 % | 0,662116825 | 799/1 024 |
| ANE, tiesioginis „Metal“ | 0,184918 % | 0,662116716 | 799/1 024 |

Lentelė išsaugojo visų 2 359 296 FP16 įvesties reikšmių ir visų 7 077 888 QKV reikšmių bitus, palyginti su CPU ruošiama ANE įvestimi. Sutapo ir po 12 žingsnių gautų FFN svorių SHA-256. Skaičiuojant RMSNorm GPU, skyrėsi 450 įvesties ir 30 629 QKV reikšmės. Didžiausia lango santykinė L2 atitinkamai 0,001196 % ir 0,002063 %, didžiausia absoliučioji paklaida 0,000244 ir 0,003906.

Po kiekvieno režimo 12 atnaujinimų svoriai vertinti tuo pačiu [CPU FP32 kodu](ffn_stories.h) keturiuose atskiruose kontroliniuose languose. Visur sutapo 8 pasirinkimai ir visi keturi tęsiniai po 16 žetonų. Teisingi 6/8, abu lietuviški atsakymai klaidingi. Pradžioje teisingi 797/1 024, NLL 0,661987213. Visų variantų NLL nežymiai pablogėjo. Rezultatai apima trumpą eigą su tuo pačiu modeliu ir tais pačiais pavyzdžiais.

Palyginti su MLX, didžiausias skirtumas tarp teisingo ir klaidingo atsakymo logaritminių tikimybių persvarų buvo 0,000265 su lentele ir 0,000246 skaičiuojant tiesiogiai.

## Matavimo ribos ir atkartojimas

Du atskiri paleidimai, po 8 porines serijas. Kiekviename režime per seriją 10 kartų vykdyta po 12 atnaujinimų po 256 žetonus. Kaskart pradedama nuo tų pačių svorių ir nulinės „Adam“ būsenos. Kiekvieno režimo vieta eilėje ir ankstesnis režimas subalansuoti. Vienam režimui iš viso 1 920 žingsnių ir 491 520 apdorotų žetonų. Tai kartojamos 12 atnaujinimų sekos. MLX ir „Metal“ prieš matavimą jau turi tuos pačius žetonų ID.

Viso žingsnio laikas apima įvestį, ANE, MLX, „Adam“ ir galutinį laukimą. Modelio įkėlimas, kompiliavimas, apšilimas ir kokybės tikrinimas matuotiems žingsniams nepriskirti. „IOReport“ CPU, GPU, ANE ir DRAM skaitikliai apima visos sistemos darbą. Fonas neatimtas. Proceso CPU laikas antrame paleidime yra visų proceso gijų darbo laiko suma. Jis tiesiogiai neparodo energijos.

[„Metal“ kodas](ffn_input.metal) · [Buferiai ir ANE](ffn_input.h) · [Matavimas](ffn_input.py) · [Suvestinės patikra](ffn_input_summary.py) · [Pirmas CSV](ffn-input-2026-12-16.csv) · [Pirmas žurnalas](ffn-input-2026-12-16.txt) · [Pakartojimo CSV](ffn-input-2026-12-16-repeat.csv) · [Pakartojimo žurnalas](ffn-input-2026-12-16-repeat.txt)

Esamos suvestinės atkuriamos iš abiejų vietinių matavimų komanda `python3 -B benchmarks/ffn_input_summary.py`. Naujam palyginimui reikia projekto modelio, žodyno, „TinyStories“ duomenų ir prieigos prie „Metal“, privačios ANE sąsajos bei energijos skaitiklių.

```sh
set -eu
make -C benchmarks apple
out=$(mktemp -d benchmarks/build/input.XXXXXX)
python3 -B benchmarks/ffn_input.py --smoke > "$out/smoke.csv" 2> "$out/smoke.txt"
python3 -B benchmarks/ffn_input.py > "$out/run.csv" 2> "$out/run.txt"
python3 -B benchmarks/ffn_input.py > "$out/repeat.csv" 2> "$out/repeat.txt"
python3 -B benchmarks/ffn_input_summary.py "$out/run" "$out/repeat"
```

Bandymas atskiras. Modelio failai, pagrindinė mokymo programa ir jos numatytieji nustatymai nepakeisti.
