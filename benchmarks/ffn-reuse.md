# ANE mokymas trijuose „Stories“ modeliuose

2026-12-16 · „NeuralForge“ · „Apple M3 Ultra“ · [Spartinimo planas](ffn-acceleration-plan.md) · [Parametrai ir rezultatai](ffn-reuse-summary-2026-12-16.csv) · [Visos 24 poros](ffn-reuse-pairs-2026-12-16.csv)

**Paskutinio FFN sluoksnio duomenis pavyko panaudoti dar kartą be išmatuojamo kokybės skirtumo.** Nuosekliai sutrumpėjo abiejų „Stories15M“ režimų ir „Stories42M“ kaupimo trukmė. „Stories110M“ abiem režimais serijų rezultatai skyrėsi. Paliekame `dyband16` kaip kontrolę ir `last16` kaip atskirą eksperimentą. Pagrindinis mokymo kodas nepakeistas.

## Kiek laiko sutaupėme

Lentelėse pateikti keturių porinių serijų vidurkiai. Skaičiuojama visa mokymo trukmė nuo pirmos tiesioginės eigos iki paskutinio „Adam“ atnaujinimo, įskaitant CPU darbą, ANE iškvietimus ir duomenų perdavimą. Laiko sutaupymas lygus 100 × (1 − naujo laiko vidurkis / kontrolės laiko vidurkis). Skliaustuose nurodytas atskirų porų sutaupymo intervalas. Neigiama reikšmė reiškia pailgėjimą. Visos išskirtys paliktos.

### Po vieną langą, 12 atnaujinimų

| Modelis | `dyband16`, ms | `last16`, ms | Sutaupyta | Greitesnės serijos | ANE kvietimai |
|---|---:|---:|---:|---:|---:|
| Stories15M | 408,69 | 394,84 | **3,39 %** (0,39–8,03 %) | 4/4 | 366 → 354 |
| Stories42M | 935,26 | 922,21 | 1,39 % (−0,58–3,51 %) | 3/4 | 567 → 555 |
| Stories110M | 2 150,87 | 2 127,56 | 1,08 % (−0,09–1,95 %) | 3/4 | 822 → 810 |

### Dešimt langų, vienas atnaujinimas

| Modelis | `dyband16`, ms | `last16`, ms | Sutaupyta | Greitesnės serijos | ANE kvietimai |
|---|---:|---:|---:|---:|---:|
| Stories15M | 319,63 | 310,64 | **2,81 %** (0,59–4,41 %) | 4/4 | 306 → 296 |
| Stories42M | 724,68 | 711,30 | **1,85 %** (1,17–2,64 %) | 4/4 | 472 → 462 |
| Stories110M | 1 619,72 | 1 628,76 | −0,56 % (−2,77–1,12 %) | 2/4 | 690 → 680 |

**Kur dingo „Stories110M“ sutaupymas kaupiant?** Pakartotinis svorių paruošimas sutrumpėjo 18,09 ms, perskaičiavimas 10,63 ms. Likusi mokymo dalis užtruko 37,76 ms ilgiau, iš jų „Adam“ dalis 6,18 ms. Bendras skirtumas sudarė 9,04 ms kontrolės naudai. Keturios serijos neleidžia nustatyti likusio svyravimo priežasties. [Ankstesni 19,90 %](ffn-days.md) apėmė visus 12 sluoksnių. Šis eksperimentas pašalino po vieną paruošimą ir vieną perskaičiavimą kiekviename lange.

Kompiliavimas ir kokybės tikrinimas matuoti atskirai. Abiem variantams bendrų keturių ANE programų paruošimas palyginimo procese truko 3,012 s (15M), 3,838 s (42M) ir 1,409 s (110M). Visas palyginimo procesas su abiem variantais, abiem režimais, apšilimu, keturiomis serijomis ir kokybės patikromis atitinkamai užtruko 20,380 s, 39,464 s ir 79,284 s. Šie skaičiai pateikti vienam procesui, CSV abiejose to modelio eilutėse jie vienodi. Atskiri stabilumo procesai truko 1,792 s, 3,087 s ir 5,316 s. Palyginimo metu papildomų kompiliavimų nebuvo.

## Ar pasikeitė atsakymai

Tarp variantų **neaptikta nė vieno skirtumo**. Po visų 156 porinių atnaujinimų sutapo FFN svoriai ir abu „Adam“ momentai bitų tikslumu. Prieš ir po žingsnių atlikta 180 porinių patikrų. Visų 1 024 kontrolinių pozicijų po 32 000 FP32 reikšmių prieš „softmax“ kiekvieną kartą sutapo bitų tikslumu. Vertinimas vykdytas per CPU FP32. Keturi kontrolės langai nesikirto su mokymo langais. Ar modeliai šį tekstą matė pirminio mokymo metu, nežinoma.

| Modelis | Pradinė NLL | Po 12 atnaujinimų | Po 1 atnaujinimo su kaupimu | Teisingai iš 1 024, pradžia / 12 / 1 |
|---|---:|---:|---:|---:|
| Stories15M | 0,850240 | 0,850155 | 0,849987 | 765 / 766 / 765 |
| Stories42M | 0,765222 | 0,765288 | 0,765005 | 773 / 778 / 775 |
| Stories110M | 0,661987 | 0,662120 | 0,661795 | 797 / 799 / 796 |

Mažesnė NLL reiškia didesnę tikimybę, kurią modelis priskyrė teisingam žetonui. Po 12 atnaujinimų 42M ir 110M kontrolinė NLL nežymiai pablogėjo abiem vykdymo variantais. Kaupiant visų trijų modelių NLL sumažėjo, o 110M atspėjo vienu žetonu mažiau. Vertinant spartinimą reikia lyginti tą patį modelį ir mokymo režimą. Skirtingų režimų duomenų kiekis ir atnaujinimų skaičius skiriasi.

Kiekvienos porinės serijos pabaigoje sutapo aštuonių pasirinkimų įverčiai ir keturi godžiuoju būdu sugeneruoti tęsiniai iki 16 žetonų. Iš viso patikrintos 192 pasirinkimų ir 96 tęsinių poros, kartojant tuos pačius klausimus ir pradžias. Visų modelių rezultatas 6/8. Teisingai pasirinkti šeši angliški atsakymai, klaidingai abu lietuviški be diakritinių ženklų. Lietuvių kalbos kokybei įvertinti šio rinkinio nepakanka.

## Gradientai ir išskirtys

Pirmo mokymo lango visuose 26 sluoksniuose palyginti `dx_ffn`, `dh1`, `dh3`, `dW1`, `dW2` ir `dW3`, grupių masteliai ir liekamosios jungties gradientas. Tarp vykdymo variantų rezultatai sutapo bitų tikslumu. Atskiras CPU FP32 etalonas gavo tas pačias kiekvieno sluoksnio įvestis ir aukštesnio sluoksnio gradientą. Santykinė L2 yra skirtumo norma, padalyta iš etalono normos. Kai etalonas nulinis, tikrinta, ar elementai lygūs nuliui.

| Modelis | Didžiausia šešių gradientų L2 | Liekamosios jungties gradiento L2 | FFN išėjimo L2 | Sintetinės patikros |
|---|---:|---:|---:|---:|
| Stories15M | 0,1219 % | 0,1050 % | 0,2746 % | 192/192 |
| Stories42M | 0,1255 % | 0,0944 % | 0,1927 % | 192/192 |
| Stories110M | 0,1585 % | 0,1040 % | 0,1841 % | 192/192 |

Visų trijų modelių didžiausia gradientų paklaida teko `dW2`. Visi patikrinti dydžiai išlaikė 0,5 % ribą. Sintetiniai bandymai apėmė po šešias pradines atsitiktinių skaičių reikšmes, du svorių rinkinius ir šešiolika atvejų, įskaitant nulines įvestis, išskirtis bei grįžimą prie įprastų reikšmių. Visos nulių patikros praėjo, NaN ir begalybių neaptikta. 110M bandymas atkartojo ankstesnių [192 atvejų](ffn-dy-band-dyband16-2026-12-16.csv) skaitinius rezultatus ir kontrolinius [12 atnaujinimų](ffn-stories-2026-12-16.csv) bei [kaupimo](ffn-accumulation-2026-12-16.csv) rodiklius.

## Sprendimas

Toliau išbandyti [antrojo etapo](ffn-acceleration-plan.md) pakeitimą atskirai. Pirmojoje tiesioginėje eigoje praleisti ankstesnių sluoksnių atgalinės eigos svorių įkėlimą. Lyginti su abiem esamais variantais, kad būtų matoma naujo pakeitimo nauda. Svarbu pakartoti 110M kaupimą, nes būtent ten sutaupytos FFN operacijos kol kas nesutrumpino viso mokymo. Prieš keičiant numatytąjį kelią dar reikia ilgesnio mokymo ir kitos architektūros bandymo.

## Ką tiksliai lyginome

Abu variantai naudojo tas pačias keturias dinamiškai paruoštas ANE programas. `dyband16` atgalinės eigos pradžioje iš naujo paruošia visų sluoksnių FFN svorius ir apskaičiuoja aktyvacijas. `last16` paskutiniam sluoksniui panaudoja jau įkeltus svorius, normalizuotą įvestį ir FP16 aktyvacijas. Tarp paskutinės tiesioginės ir pirmos atgalinės FFN operacijos vyksta tik CPU skaičiavimai. Kiekviename lange šiuos duomenis leidžiama panaudoti vieną kartą, prieš kitą ANE užklausą ir svorių keitimą. Kiti sluoksniai vykdomi kaip anksčiau. Naujos aktyvacijų kopijos nesukuriamos.

[„TinyLlamas“ svorių failai](https://huggingface.co/karpathy/tinyllamas/tree/main) patikrinti pagal dydžius, antraštes ir SHA-256. Naudotas tas pats 32 000 vienetų žodynas ir tie patys 256 pozicijų langai. „Stories42M“ matmenys nepakeisti. Atskira bendra `dy` įvestis leidžia išvengti senojo reikalavimo padalyti matricą į 1 376 vienodo ilgio eilutes.

| Modelis | DIM × FFN | Sluoksniai | Dėmesio galvos | Atnaujinami FFN parametrai |
|---|---:|---:|---:|---:|
| Stories15M | 288 × 768 | 6 | 6 | 3 981 312 |
| Stories42M | 512 × 1 376 | 8 | 8 | 16 908 288 |
| Stories110M | 768 × 2 048 | 12 | 12 | 56 623 104 |

Mokymo metu ANE skaičiavo FFN tiesioginę ir atgalinę eigą bei svorių gradientus. CPU atliko dėmesio, normalizavimo, klasifikatoriaus, FP32 kaupimo ir „Adam“ veiksmus. Atnaujintos tik visų sluoksnių W1, W2 ir W3 matricos. Mokymosi sparta 0,00001. Kiekviena serija ir kaupimo režimas pradedami nuo pradinio modelio ir nulinių „Adam“ momentų. Programos ir atminties buferiai prieš matavimą išbandyti abiem variantais. Pradiniai modeliai išliko nepakeisti.

Vieno lango režimas apima 12 atnaujinimų ir 3 072 žetonus. Kaupimo režimas naudoja pirmus 10 tų pačių langų, 2 560 žetonų ir vieną atnaujinimą vidutiniu gradientu. Kiekvienas režimas vertintas keturiomis poromis tame pačiame procese. Variantų vykdymo tvarka keista po kiekvieno žingsnio ir kiekvienoje serijoje. Visose serijose kartota ta pati duomenų seka. Tai leidžia vertinti laiko svyravimą, tačiau nepakeičia nepriklausomų imčių kokybės tyrimo.

## Kaip atkartoti

[Modelių patikra ir kompiliavimas](ffn_sizes.py) · [Eksperimentas](ffn_reuse.m) · [Rezultatų tikrinimas](ffn_reuse_summary.py)

Iš projekto šaknies esamus rezultatus galima patikrinti su `python3 -B benchmarks/ffn_reuse_summary.py`. Pakartotiniam bandymui „Apple Silicon“ kompiuteryje su ANE reikia vietinio `models/stories110M.bin`, žodyno ir duomenų. `--download` atsisiunčia trūkstamus 15M ir 42M failus į `benchmarks/build/`. Visos matmenų antraštės kompiliavimui sukuriamos šiame kataloge. Originalai lieka nepakeisti.

```sh
set -eu
python3 -B benchmarks/ffn_sizes.py --download
out=$(mktemp -d benchmarks/build/reuse.XXXXXX)
tag=$(date +%Y-%m-%d)
for kind in check compare; do
  for size in 15M 42M 110M; do
    weights="benchmarks/build/stories${size}.bin"
    if [ "$size" = 110M ]; then weights="models/stories110M.bin"; fi
    log="$out/ffn-reuse-$size-$kind-$tag"
    "./benchmarks/build/ffn_reuse_$size" "--$kind" "$weights" \
      vendor/ANE/training/tinystories_data00.bin models/tokenizer.bin \
      > "$log.csv" 2> "$log.txt"
  done
done
python3 -B benchmarks/ffn_reuse_summary.py --directory "$out" --date "$tag"
```

Žodyno SHA-256 yra `50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361`. „TinyStories“ failo SHA-256 yra `8fed3d0b55e1b47bbb0a854cd5988d6a4bcc2a2d48e3bee44359ce4ae84d26f1`. Tikrinimo programa lygina 110M kokybės rezultatus su šio kompiuterio gruodžio 16 d. archyvu. Kitoje sistemoje galimi FP32 bibliotekų ar ANE kompiliatoriaus skirtumai.

| Modelis | Stabilumas ir gradientai | Mokymas ir teksto prognozės |
|---|---|---|
| Stories15M | [CSV](ffn-reuse-15M-check-2026-12-16.csv) · [Žurnalas](ffn-reuse-15M-check-2026-12-16.txt) | [CSV](ffn-reuse-15M-compare-2026-12-16.csv) · [Žurnalas](ffn-reuse-15M-compare-2026-12-16.txt) |
| Stories42M | [CSV](ffn-reuse-42M-check-2026-12-16.csv) · [Žurnalas](ffn-reuse-42M-check-2026-12-16.txt) | [CSV](ffn-reuse-42M-compare-2026-12-16.csv) · [Žurnalas](ffn-reuse-42M-compare-2026-12-16.txt) |
| Stories110M | [CSV](ffn-reuse-110M-check-2026-12-16.csv) · [Žurnalas](ffn-reuse-110M-check-2026-12-16.txt) | [CSV](ffn-reuse-110M-compare-2026-12-16.csv) · [Žurnalas](ffn-reuse-110M-compare-2026-12-16.txt) |
