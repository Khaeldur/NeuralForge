"""Rebuild the scenario tables offline with Python 3. No training or network access."""
import csv
from math import ceil
from pathlib import Path

HERE = Path(__file__).resolve().parent
S = 256
RANK = 16
GIB = 2**30
RAM = (16, 24, 32, 36, 48, 64, 96, 128, 192, 256, 512)
SPEEDS = (0.5, 1, 2)
MODES = ('full32', 'ffn32', 'lora16', 'lora4')
# ffn-stream-lr3-2026-12-16-summary.csv, scope=both, mode=fused
STEP = 4.5625414635 / 256
JOBS = tuple(ceil(n * 1_000_000 / S) for n in range(1, 11))


def estimates(D, H, L, Q, K, A, V, tied, qk_norm):
    f = 3 * D * H * L
    att = 2 * D * (Q + K) * A * L
    norms = (2 * L + 1) * D + 2 * qk_norm * L * A
    other = (2 - tied) * D * V + norms
    p = f + att + other
    r = 3 * RANK * L * (D + H)
    c = att + 2 * S * Q * A * L + D * V
    size = (16*p, 4*p + 12*f, 2*p + 16*r, 9*(f + att)/16 + 2*other + 16*r)
    work = (3*(f+c), 3*f + 2*c, 2*(f+c) + 3*r, 2*(f+c) + 3*r)
    return p, f, r, [x/GIB for x in size], work, 100*2*K/(Q+2*K)


BASE = estimates(768, 2048, 12, 12, 12, 64, 32000, 1, 0)
assert BASE[1] == 56_623_104
BASE_WORK = BASE[4][1]


def success(step, hours, speed):
    return sum(job * step <= hours * 3600 * speed for job in JOBS) * 10


def matrix():
    with (HERE/'models.csv').open(encoding='utf-8') as f:
        for name, *shape, url in list(csv.reader(f))[1:]:
            p, ffn, adapters, gib, work, reduction = estimates(*map(int, shape))
            yield name, url, p, ffn, adapters, gib, [STEP*w/BASE_WORK for w in work], reduction


def write_csv(rows):
    with (HERE/'scenarios.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['model','mode','total_params','trainable_params','ram_GiB','budget_GiB',
                         'states_GiB','states_under_budget','step_s_proxy','one_M_hours_proxy',
                         'ten_M_hours_proxy','attention_output_reduction_pct']
                        + [f'conditional_{h}h_{k}x_pct' for h in (8,24) for k in SPEEDS] + ['source'])
        for name, url, p, ffn, r, sizes, times, saving in rows:
            for mode, trainable, size, t in zip(MODES, (p, ffn, r, r), sizes, times):
                for ram in RAM:
                    ok = size <= ram*.75
                    probs = [success(t, h, k) if ok else '' for h in (8,24) for k in SPEEDS]
                    writer.writerow([name,mode,p,trainable,ram,ram*.75,round(size,5),int(ok),
                                     round(t,8),round(t*JOBS[0]/3600,6),round(t*JOBS[-1]/3600,6),
                                     round(saving,3),*probs,url])


def write_tables(rows, lt):
    def tr(a, b):
        return a if lt else b

    def fmt(x, digits=1):
        s = f'{x:.{digits}f}'
        return s.replace('.', ',') if lt else s

    def table(headers, data):
        lines.extend(['', '| ' + ' | '.join(headers) + ' |', '|---|' + '---:|' * (len(headers)-1)])
        lines.extend('| ' + ' | '.join(row) + ' |' for row in data)
        lines.append('')

    lines = [tr('# 18 modelių · teoriniai scenarijai', '# 18 models · theoretical scenarios'), '',
             tr('2026-12-16 · Kiekviena modelio nuoroda veda į matmenų šaltinį. Visų eilučių skaičiai apskaičiuoti. Vienintelis laiko atskaitos taškas yra „Stories110M“ bandymas su optimizuotu MLX.',
                '16 December 2026 · Each model links to its dimension source. All rows are projections. The only timing anchor is the optimized MLX run on Stories110M.'),
             '', tr('[Prielaidos ir interpretacija](modeliai-lt.md)', '[Assumptions and interpretation](article-en.md)') +
             ' · [CSV](scenarios.csv) · [Python](calculate.py) · [config](models.csv)', '',
             tr('## 1. Kiek GiB užima svoriai ir mokymo būsena', '## 1. Weights and training state in GiB'), '',
             tr('96 GiB įrenginiui pasirinktas 72 GiB biudžetas. Liko 24 GiB sistemai, aktyvacijoms, laikinoms kopijoms ir vykdymo aplinkai. Tai prielaida. Atminties pikas neišmatuotas. LoRA taikoma visoms trims kiekvieno FFN matricoms, rangas 16. 4 bitų variante dalis svorių lieka FP16.',
                'The 96 GiB scenario allocates 72 GiB to persistent state. The remaining 24 GiB allowance for the OS, activations, copies and runtime is an assumption. Peak memory is unknown. Rank-16 LoRA covers all three FFN projections in every layer. The 4-bit case retains some weights in FP16.')]
    model = tr('Modelis', 'Model')
    table([model, tr('Param. mlrd.', 'Params B'),tr('Visi FP32','Full FP32'),'FFN FP32','LoRA 16-bit','LoRA 4-bit',tr('LoRA mln.', 'LoRA M')],
          ([f'[{n}]({u})', fmt(p/1e9,2), *[fmt(s,2) for s in sizes], fmt(r/1e6,2)] for n,u,p,_,r,sizes,_,_ in rows))
    lines += [tr('## 2. Kiek iš 18 modelių telpa pagal būsenos dydį', '## 2. Models passing the state-size screen out of 18'), '',
              tr('75 % atminties biudžetas. Skaičiuojamos tik pasirinktos konfigūracijos. Modelių paleidimas ir ANE suderinamumas nepatikrinti.',
                 'The screen uses 75% of memory and counts only these configurations. Runtime and ANE compatibility are unverified.')]
    table(['GiB',tr('Biudžetas','Budget'),*MODES], ([str(ram),fmt(ram*.75,2),
           *[str(sum(row[5][i] <= ram*.75 for row in rows)) for i in range(4)]] for ram in RAM))
    lines += [tr('## 3. Darbo apimtis ir ANE išvestis', '## 3. Work estimates and ANE output'), '',
              tr('Valandos milijonui žetonų, jei santykinis našumas būtų 1× ir pakaktų atminties. Skaičiai apima ir konfigūracijas, kurios šiam kompiuteriui per didelės. Paskutinis stulpelis rodo galimą pirmo sluoksnio išvesties apimties sumažėjimą vietoje glaustų Q, K ir V grąžinant tik dėmesio rezultatą. Tai geometrija, spartos pokytis nežinomas.',
                 'Hours per million tokens at 1× relative efficiency, assuming sufficient memory. Includes cases too large for this machine. The last column compares one layer’s attention output with compact Q, K and V at the same precision. It describes tensor sizes only.')]
    table([model,'full32 h','ffn32 h','lora16 h','lora4 h',tr('Išvestis mažesnė','Output reduction')],
          ([n,*[fmt(t*JOBS[0]/3600,2) for t in times],fmt(saving)+'%'] for n,_,_,_,_,_,times,saving in rows))
    lines += [tr('## 4. Sąlyginė tikimybė tilpti į terminą', '## 4. Conditional probability of meeting a deadline'), '',
              tr('Tarkime, kad vienodai tikėtina kiekviena iš dešimties užduočių nuo 1 iki 10 mln. žetonų kas milijoną. Lentelėse pateikiama laiku baigiamų užduočių dalis, jei vykdymas įmanomas ir pasiekiamas nurodytas našumas. Brūkšnys reiškia viršytą 72 GiB būsenos biudžetą. 100 % apima tik šias dešimt užduočių. Realios sėkmės, kokybės ar pagreitėjimo tikimybė nežinoma.',
                 'Assume ten equally likely jobs from 1 to 10 million tokens in increments of one million. Percentages count jobs meeting the deadline given a working implementation and the specified efficiency. A dash means state exceeds 72 GiB. Even 100% covers only these ten jobs. Actual success, quality and speedup probabilities are unknown.')]
    for i, mode in enumerate(MODES):
        lines.append('### '+mode)
        table([model]+[f'{h} h · {fmt(k,1)}×' for h in (8,24) for k in SPEEDS],
              ([n, *[str(success(times[i],h,k))+'%' if sizes[i]<=72 else '—' for h in (8,24) for k in SPEEDS]]
               for n,_,_,_,_,sizes,times,_ in rows))
    (HERE/tr('tables-lt.md','tables-en.md')).write_text(chr(10).join(lines),encoding='utf-8')


if __name__ == '__main__':
    data = list(matrix())
    assert len(data) == 18
    write_csv(data)
    for lang in (True, False):
        write_tables(data, lang)
