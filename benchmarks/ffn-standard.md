# „Stories110M“ mokymo palyginimas su MLX ir „Accelerate“

2026-12-16 · „Apple M3 Ultra“ · [192 žingsnių CSV](ffn-standard-2026-12-16.csv) · [Paleidimo žurnalas](ffn-standard-2026-12-16.txt)

**Greičiausias buvo MLX per „Metal“ GPU.** Palyginti su `dyband16`, MLX per tą patį laiką apdorojo 8,34 karto daugiau žetonų, o CPU „Accelerate“ – 1,45 karto daugiau. Su `last16` santykiai atitinkamai 8,44 ir 1,47. Tai viso mokymo žingsnio sparta skirtingai paskirsčius darbus tarp įrenginių. Pačių ANE ir GPU matricos daugybos įrenginių spartos iš šių skaičių atskirti negalima.

| Būdas | 12 žingsnių vidurkis | Keturių serijų intervalas | Vienas žingsnis | Žetonų/s | Kontrolinė NLL |
|---|---:|---:|---:|---:|---:|
| MLX 0.32.3 per GPU, FP32 | 252,08 ms | 246,22–254,35 ms | 21,01 ms | 12 186 | 0,66211670 |
| CPU „Accelerate“, FP32 | 1 450,26 ms | 1 431,18–1 463,35 ms | 120,85 ms | 2 118 | 0,66211678 |
| ANE ir CPU, `dyband16` | 2 101,38 ms | 2 073,10–2 126,19 ms | 175,11 ms | 1 462 | 0,66212026 |
| ANE ir CPU, `last16` | 2 128,29 ms | 2 058,76–2 204,43 ms | 177,36 ms | 1 443 | 0,66212026 |

Visi variantai pradėjo nuo NLL 0,66198721 ir 797 teisingų pirmųjų prognozių iš 1 024. Po 12 žingsnių visi pasiekė 799/1 024, nors kontrolinė NLL visais atvejais nežymiai pablogėjo. Didžiausias galutinis NLL skirtumas tarp vykdymo variantų 0,00000356. Vienodas teisingų prognozių skaičius nepatvirtina kiekvieno atsakymo sutapimo ar ilgalaikės kokybės. Abiejų ANE kelių NLL ir tikslumas atkartojo [ankstesnį bandymą](ffn-reuse.md).

## Bandymo sąlygos

- Tas pats „Stories110M“ modelis, 12 nesikertančių „TinyStories“ langų po 256 žetonus, 3 072 žetonai vienai serijai. Atlikta po vieną „Adam“ atnaujinimą kiekvienam langui. Mokymosi sparta 0,00001, β₁ = 0,9, β₂ = 0,999, ε = 10⁻⁸. Atnaujintos tik 12 sluoksnių W1, W2 ir W3 matricos, iš viso 56 623 104 parametrai. Visi kiti svoriai fiksuoti. Modeliai diske nepakeisti.
- Vienas procesas, keturios serijos. Kiekvienas vykdymo būdas kiekvienoje eilės pozicijoje atsidūrė vieną kartą. Prieš seriją atkurti pradiniai svoriai ir nuliniai optimizatoriaus momentai. Įtrauktos tiesioginė ir atgalinė eigos, gradientai, duomenų perdavimas skaičiavimo metu, optimizatorius ir laukimas iki žingsnio pabaigos. MLX kiekviename žingsnyje vykdo `mx.eval` ir `mx.synchronize`. Neįskaičiuotas modelio įkėlimas, kompiliavimas, apšilimas, pradinės būsenos atkūrimas ir kokybės tikrinimas.
- [MLX variantas](ffn_standard.py) naudoja `mx.compile`, automatinį diferencijavimą ir GPU visam žingsniui. [CPU ir ANE variantai](ffn_standard.m) naudoja tą patį CPU dėmesį, klasifikatorių ir „Adam“. CPU saugo visų sluoksnių FFN aktyvacijas ir matricų daugyboms naudoja „Accelerate“. ANE vykdo FFN tiesioginę ir atgalinę eigą bei svorių gradientus FP16 su FP32 kaupimu CPU. `dyband16` perskaičiuoja visų sluoksnių FFN aktyvacijas, `last16` pakartotinai naudoja paskutinio sluoksnio duomenis.
- Visų variantų galutiniai svoriai įvertinti tuo pačiu CPU FP32 kodu su tais pačiais keturiais atidėtais langais. MLX ir CPU žingsnių mokymo NLL skyrėsi daugiausia 0,00000253. Šiuo bandymu nevertinta energija, „PyTorch“, LoRA ar visų modelio parametrų mokymas.
- [Ankstesnis 3,77 karto pranašumas](ffn-days.md) gautas lyginant su senu statiniu „NeuralForge“ FFN ir įtraukiant kompiliavimą, kai dešimčiai langų tenka vienas atnaujinimas. Jis netaikomas MLX.

[Ankstesniame profilyje](ffn-steps-2026-12-16.csv) vien `other_ms` ir `adam_ms` sudarė 48,74 + 23,73 = 72,47 ms žingsniui. Jei šios dalys išliktų tokios pat ir vykdymas liktų nuoseklus, net visiškai pašalinus FFN sąnaudas nebūtų pasiektas šiame bandyme matuotas 21,01 ms MLX laikas. Vertėtų atskirai matuoti CPU darbą ir jo lygiagretinimą su ANE.

## Didesni modeliai · skaičiavimo scenarijus

Šių modelių nepaleidome. Toliau nurodyta, kiek apytikriai truktų 256 žetonų FFN mokymo žingsnis, jeigu matricos būtų apdorojamos tokia pačia sparta kaip 110M bandyme. Santykis daugiausia priklauso nuo pasirinktos prielaidos. Didesnių tenzorių, atminties ribų, galimo skaidymo ir GQA įtaką reikia patikrinti atskirai.

| Modelio konfigūracija | MLX per GPU | ANE ir CPU pagal ankstesnę prognozę |
|---|---:|---:|
| [Qwen3 0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json) | ~0,11 s | ~0,91 s |
| [Qwen3 1.7B](https://huggingface.co/Qwen/Qwen3-1.7B/blob/main/config.json) | ~0,34 s | ~3,0 s |
| [Qwen3 4B](https://huggingface.co/Qwen/Qwen3-4B/blob/main/config.json) | ~0,80 s | ~7,4 s |
| [Qwen3 8B](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json) | ~1,5 s | ~14,5 s |

Skaičiavimui naudojami modelio plotis D, FFN plotis H, sluoksnių skaičius L, dėmesio galvų skaičiai Q ir K, galvos plotis A bei žodynas V. FFN darbo matas F = 3DHL. Kitų pagrindinių matricų darbo matas C = L × (2D(Q+K)A + 2 × 256 × QA) + DV. MLX laikas yra 21,007 ms, padaugintas iš (3F + 2C) santykio su „Stories110M“. FFN priskiriamos trys daugybos kryptys, fiksuotiems svoriams dvi. Ankstesnė ANE prognozė remiasi [179,24 ms kontrole](ffn-reuse-summary-2026-12-16.csv), 73,44 % laiko keičiant proporcingai F, o 26,56 % proporcingai C. Tai supaprastinti skaičiavimai. 110M matavimas nepatvirtina kitų modelių palaikymo ar faktinės spartos.

## Atkartojimas

Projekto šaknyje, naudojant „Mac“ su ANE, „Metal“, „Apple Clang“ ir MLX turinčiu „Python“ interpretatoriumi, komandos vykdomos taip.

```sh
cd benchmarks
mkdir -p build
xcrun clang -O2 -Wall -Wextra -Werror -fobjc-arc -DACCELERATE_NEW_LAPACK \
  -dynamiclib -framework Foundation -framework Accelerate -framework IOSurface \
  -isystem ../vendor/ANE/training ffn_standard.m ffn_static.m -o build/ffn_standard.dylib
python3 -B ffn_standard.py --smoke
python3 -B ffn_standard.py > build/standard.csv 2> build/standard.txt
```
