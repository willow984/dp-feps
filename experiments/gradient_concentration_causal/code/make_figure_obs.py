"""G11: Figure 2 of the 1110 paper with the causal models added (row 1: energy share; row 2: one-step alignment).

Reuses the pgfplots helpers of analysis/observation_concentration_20261102/scripts/make_figures.py (imported, not
modified). The three masked-LM JSONs are read from that folder; GPT-2 and Qwen2.5-1.5B from ../outputs.
Writes ../figures/fig_obs_main{5,4}.{tex,pdf,png}.
"""
import json, re, sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, '/home/ly/projects/H32_1022/analysis/observation_concentration_20261102/scripts')
import make_figures as M  # noqa: E402

W = Path(__file__).resolve().parents[1]
M.FIG = W / 'figures'
NEW = [('gpt2', 'GPT-2'), ('qwen2.5-1.5b', 'Qwen2.5-1.5B')]
AXH = '2.45cm'
GAP = '3.6mm'
XL_LADDER = r'Number of trainable coefficients $k\times r$'
XL_ALIGN = r'Alignment with the reference gradient'
LEGEND_EN = r'\legend{Public-gradient, Pre-trained weight, Random (expected)}'
ROWS_EN = 'yticklabels={Full-dimensional,Random,Pre-trained weight,Public-gradient}'


def xlabel(text, show, shift):
    """Shared x label: shown once per row with zero width; other panels keep only its height."""
    if show:
        return rf'xlabel={{\makebox[0pt]{{\hspace*{{{shift}}}{text}}}}},'
    return r'xlabel={\vphantom{Ag$k$}},'


def ladder(d, lab, first, axw, xl):
    ax = M.ladder_axis(d, lab, show_ylabel=first, legend=first, width=axw, height=AXH,
                       legend_name=('obslegA' if first else None))
    ax = ax.replace('ymin=1e-8', 'ymin=3e-9')  # Qwen: 2/(Vh) = 8.6e-9
    if not first:  # all panels share the y range; tick labels only on the first
        ax = ax.replace('ytick={1e-8,1e-6,1e-4,1e-2,1},', 'ytick={1e-8,1e-6,1e-4,1e-2,1}, yticklabels={},')
    ax = ax.replace('xtick={2,32,512,8192,131072}, xticklabels={2,32,512,8192,131072}',
                    'xtick={2,512,131072}, xticklabels={2,512,131072}')
    h32 = d['A']['locked_holdout']['H32']
    ax = ax.replace(rf'H32（$8\times4$）：{h32 * 100:.1f}\%', rf'$8\times4$: {h32 * 100:.1f}\%')
    ax = ax.replace(r'xlabel={可训练系数个数 $k\times r$},', xl)
    ax = ax.replace(r'ylabel={留出平均梯度能量占比}', r'ylabel={Energy share $\eta$}')
    ax = ax.replace(r'\legend{公开梯度方向, 预训练权重奇异向量, 随机方向（期望值）}', LEGEND_EN)
    if '（' in ax or '可' in ax:
        raise RuntimeError('Chinese text left in ladder panel')
    return ax


def dumbbell(d, first, axw, xl):
    ax = M.dumbbell_axis(d, '', width=axw, height=AXH, show_yticklabels=first)
    ax = ax.replace('xtick={1e-5,1e-4,1e-3,1e-2,1e-1,1}', 'xtick={1e-4,1e-2,1}')
    for s in ('（Ew）', '（R32）', '（W32）', '（H32）'):
        ax = ax.replace(s, '')
    ax = ax.replace('yticklabels={原维训练,随机方向,权重奇异向量,公开梯度方向}', ROWS_EN)
    ax = ax.replace('xlabel={与参考梯度的对齐度},', xl)
    # full-dimensional rho label: start at the left edge so it never meets the rho0 label (GPT-2 at 2.2 cm)
    ax = re.sub(r'xshift=-4pt\] at \(axis cs:[-0-9.e+]+,1\.12\)', 'xshift=0pt] at (axis cs:1e-5,1.12)', ax)
    keep = [l for l in ax.split('\n') if '\\addlegendimage' not in l and '\\addlegendentry' not in l]
    if first:  # marker legend goes to the header row
        keep = [l.replace('legend style={at={(0.03,0.97)}, anchor=north west}',
                          'legend to name=obslegB, legend columns=2, '
                          'legend style={/tikz/every even column/.append style={column sep=8pt}}') for l in keep]
        i = next(j for j, l in enumerate(keep) if l.startswith('\\addplot'))
        keep[i:i] = [r'\addlegendimage{only marks, mark=*, mark size=2.2pt, cInk2, fill=white, line width=1pt}',
                     r'\addlegendentry{Before noise}',
                     r'\addlegendimage{only marks, mark=*, mark size=2.2pt, cInk2}',
                     r'\addlegendentry{After noise (expected)}']
    return '\n'.join(keep)


def build(name, models, D, axw):
    n = len(models)
    tp = r'\begin{tikzpicture}[trim axis right, baseline=(current axis.south west)]'  # align on the axis box
    # odd n: label under the middle panel; even n: under panel n/2, shifted right to the gap between the two middle panels
    mid, shift = (n // 2, '0pt') if n % 2 else (n // 2 - 1, rf'\dimexpr{axw}+{GAP}\relax')
    row1 = ' & '.join(tp + ladder(D[m], r'\vphantom{Qg}' + lab, i == 0, axw, xlabel(XL_LADDER, i == mid, shift)) + r'\end{tikzpicture}'
                      for i, (m, lab) in enumerate(models))
    row2 = ' & '.join(tp + dumbbell(D[m], i == 0, axw, xlabel(XL_ALIGN, i == mid, shift)) + r'\end{tikzpicture}'
                      for i, (m, _) in enumerate(models))
    if any('\u4e00' <= ch <= '\u9fff' for ch in row1 + row2):
        raise RuntimeError('Chinese text left in the figure')
    cols = '@{}' + (rf'r@{{\hspace{{{GAP}}}}}' * (n - 1)) + r'r@{\hspace{3mm}}'
    body = (r'\pgfplotsset{obs/.append style={scale only axis}}' '\n'
            rf'\begin{{tabular}}{{{cols}}}' '\n'
            rf'\multicolumn{{{n}}}{{c}}{{\ref{{obslegA}}\hspace{{7mm}}\ref{{obslegB}}}}\\[0.5mm]' '\n'
            + row1 + r'\\[1mm]' '\n' + row2 + '\n' r'\end{tabular}')
    M.compile_tex(name, body)
    print('wrote', M.FIG / f'{name}.pdf')


def main():
    M.FIG.mkdir(exist_ok=True)
    D = M.load()
    for m, _ in NEW:
        D[m] = json.loads((W / f'outputs/concentration_{m}.json').read_text())
    build('fig_obs_main5', M.MODELS + NEW, D, '2.2cm')
    build('fig_obs_main4', M.MODELS[:2] + NEW, D, '2.75cm')  # variant without BERT-base, for discussion


if __name__ == '__main__':
    main()
