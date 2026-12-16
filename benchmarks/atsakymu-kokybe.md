# Kaip tikrinti atsakymų kokybę spartinant ANE mokymą

2026-12-16 · Vertinimo planas. [FFN gradientų bandymas](ffn-dx.md) apima vieną sluoksnį su sintetiniais duomenimis. Atsakymai šiame bandyme negeneruoti.

[Atskirame „Stories110M“ mokymo bandyme](ffn-stories.md) jau palygintos tikro teksto NLL ir PPL, kiekvieno žingsnio svoriai, optimizatoriaus būsena, prognozės, aštuonios pasirinkimo užduotys ir keturios generavimo poros. Aklo vertinimo su žmonėmis ir ilgo mokymo šis bandymas neapima.

## Ką lyginti

1. **Ta pati mokymo užduotis.** Integravus pakeitimą, pradėti nuo to paties svorių ir optimizatoriaus būsenos failo. Abiem variantams naudoti tą patį žetonizatorių, duomenų eilę, atsitiktinių skaičių pradines reikšmes, mokymosi spartą ir kitas nuostatas. Lyginti po vienodo skaičiaus atnaujinimų ir apdorotų žetonų. Užrašyti abiejų trukmę. Du kartus įvertinus nepakeistą pradinį modelį, mokymo pakeitimo poveikis liktų nežinomas.
2. **Pirmasis skirtumas.** Po pirmo atnaujinimo ir vėlesniuose kontroliniuose taškuose palyginti svorius ir optimizatoriaus būseną. Su tais pačiais teksto priešdėliais patikrinti kito žetono prognozių skirtumus prieš atranką. Jei skiriasi, rasti pirmą išsiskyrusį žingsnį. Taip galima aptikti paklaidų kaupimąsi, kurio nerodo atskiras FFN testas.
3. **Kontrolinis tekstas.** Naudoti iš anksto atidėtą, mokyme nedalyvavusį rinkinį. Kiekvienoje pozicijoje modeliui duoti teisingą ankstesnį tekstą ir skaičiuoti tikro kito žetono tikimybę be temperatūros keitimo ar atrankos. Vidutinis nuostolis `NLL = −Σ ln p(tᵢ | t₍<ᵢ₎) / N`, o `PPL = exp(NLL)`. Skaičiuoti tik N vertinamų žetonų, praleisti užpildą, sutapatinti konteksto ribas. Mažesnė PPL reiškia geresnę kontrolinio teksto prognozę.
4. **Tie patys klausimai.** Iš anksto atrinkti realias užduotis, įskaitant lietuviškas. Kur atsakymas žinomas, skaičiuoti teisingų atsakymų dalį. Atvirus atsakymus pateikti vertintojui atsitiktine A/B tvarka, paslėpus versiją. Vertinti teisingumą, atitiktį užduočiai ir nepagrįstus teiginius. Skelbti naujos versijos pergales, lygiąsias bei pralaimėjimus. Abiem pusėms fiksuoti užklausos šabloną, kontekstą, temperatūrą, `top_p`, ilgio ribą ir tas pačias atrankos pradines reikšmes.
5. **Sprendimas.** Iš anksto sutarti, kokį nuostolio padidėjimą ir teisingumo sumažėjimą galima toleruoti. Skirtumus skaičiuoti poromis pagal tą patį dokumentą ar klausimą. Vertinti ir 95 % pasikliautinuosius intervalus, pakartojant su keliomis mokymo pradinėmis reikšmėmis. Jei intervalas leidžia didesnį už sutartą pablogėjimą, išvada dar neaiški. Papildomai lyginti, per kiek laiko pasiekiamas tas pats kontrolinis nuostolis.

## Dabartinė projekto riba

[SwiftUI paleidiklis](../app/NeuralForge/Services/CLIRunner.swift#L319) siunčia `benchmark --eval-perplexity` ir laukia `eval_done`. [CLI komanda](../cli/main.m#L1432) [sukuria atsitiktinius žetonus](../cli/main.m#L1473) ir [grąžina spartos rodiklius](../cli/main.m#L1520). Jai trūksta kontrolinio teksto nuostolio skaičiavimo. Prieš naudojant PPL reikės patikrinto vertinimo su tikrais žetonais. Atsakymų poroms galima naudoti [generate](../cli/main.m#L1583) su aiškiai nustatytais vienodais parametrais.
