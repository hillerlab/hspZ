"""The drawings of the hspZ docs.

    python3 make_figures.py [NAME ...]

For every figure this writes
    svg/NAME.svg                       the drawing with its text as text, in named layers, to edit in Inkscape
    ../public/figures/NAME.svg         the copy the pages show: text turned into outlines, so it looks the same without Arial
    ../public/figures/NAME-dark.svg    the same for the dark theme
and stops if two texts touch, a text runs into an icon, or a text leaves the page.

Needs Python with Pillow, the font Arial, and Inkscape. Drawn with figkit.py, on a page 1800 units wide.

Where the facts come from. The seed pattern 12of19 and the defaults (blocks of 500,000,000 bases, intervals of
10,000,000, batches of 250,000, threshold 3,000) are those of `hspZ run --help`. Sequences, sizes and the order in
which GPUs finish are made up for the drawing, and nothing is to scale."""
import os, random, re, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from figkit import *

PATTERN = '1110100110010101111'                                   # 12of19 = TTT0T00TT00T0T0TTTT
CARE = [i for i, c in enumerate(PATTERN) if c == '1']
assert len(PATTERN) == 19 and len(CARE) == 12
WHITE, FAINT = '#FFFFFF', '#A09E95'
YA, D, RW = 300, 45, 22; IN = D - RW / 2 - 2


def layers():
    L = []
    def layer(n, t): L.append(Layer(n, t)); return L[-1]
    return L, layer


# ---------------------------------------------------------------- where hspZ sits between the genomes and the nets
def pipeline():
    L, layer = layers(); W, H = 1800, 470
    def name(l, x, who, what): l.text(x, 128, who, 36, 600); l.text(x, 170, what, fill=GREY)
    def block(l, x, w, c=GREEN): l.rect(x, YA - IN, w, 2 * IN, c, LINE, 2, 5)

    l = layer('hspz_ground', 'What hspZ does'); l.rect(352, 60, 380, 370, BUTTER, YELLOW, 2.5, 14)
    l = layer('genomes', 'The two genomes')
    l.ribbon(f'M76 {YA + D}H1724', CORAL); l.ribbon(f'M76 {YA - D}{loop(934, YA - D, True, 24)}H1724', BLUE)
    l.text(84, YA - D - 30, 'reference', fill=GREY); l.text(84, YA + D + 52, 'query', fill=GREY)
    name(l, 76, 'Two genomes', 'FASTA or 2bit')

    l = layer('hspz', 'hspZ'); name(l, 376, 'hspZ', 'matches without gaps'); l.card(640, 96, 1.15)
    for x, w in ((384, 44), (450, 70), (546, 36), (610, 58), (686, 30)): block(l, x, w)
    l.text(376, YA + D + 52, 'HSPs', fill=MOSS)

    l = layer('lastz', 'LASTZ'); name(l, 772, 'LASTZ', 'alignments with gaps')
    block(l, 778, 132); block(l, 958, 112)
    l.text(990, YA - D - 30, 'a gap', fill=GREY)

    l = layer('chain', 'Chain'); name(l, 1130, 'Chain', 'joined in order')
    l.line(1140, YA, 1392, YA, LINE, 9); l.line(1140, YA, 1392, YA, GREEN, 5)
    for x, w in ((1134, 70), (1238, 52), (1330, 68)): block(l, x, w)

    l = layer('net', 'Net'); name(l, 1462, 'Net', 'the best chain first')
    l.line(1470, YA, 1716, YA, LINE, 9); l.line(1470, YA, 1716, YA, GREEN, 5)
    for x, w in ((1464, 78), (1650, 72)): block(l, x, w)
    y = YA + D + 44; l.line(1560, y + 14, 1632, y + 14, LINE, 7); l.line(1560, y + 14, 1632, y + 14, MID, 3.6)
    for x, w in ((1554, 30), (1608, 30)): l.rect(x, y, w, 28, MID, LINE, 2, 5)
    for x in (1546, 1646): l.line(x, YA + D + 15, x, y + 34, GREEN, 2, '6 5')
    return L, (W, H)


# ---------------------------------------------------------------- the idea in one figure
def how_it_works():
    L, layer = layers(); W, H = 1800, 790; HEAD, TOP = 204, 300
    l = layer('title', 'Title'); l.text(70, 100, 'hspZ looks closer three times: blocks, seed hits, HSPs', 53, 600)

    l = layer('step_1', '1 Pair up the blocks'); l.head(70, HEAD, 1, 'Pair up the blocks')
    gx, gy, cw, ch = 168, TOP, 86, 100; cols, rows = 4, 3
    for c in range(cols):
        for r in range(rows): l.rect(gx + c * cw, gy + r * ch, cw, ch, BUTTER if (c, r) == (2, 1) else WHITE, LINE, 1.6, 0)
    l.rect(gx + 2 * cw, gy + ch, cw, ch, BUTTER, LINE, 3, 0)
    l.ribbon(f'M{gx} {gy - 30}H{gx + cols * cw}', BLUE); l.ribbon(f'M{gx - 30} {gy}V{gy + rows * ch}', CORAL)
    for c in range(1, cols): l.line(gx + c * cw, gy - 44, gx + c * cw, gy - 16, GROUND, 4, cap='butt')
    for r in range(1, rows): l.line(gx - 44, gy + r * ch, gx - 16, gy + r * ch, GROUND, 4, cap='butt')
    l.text(gx + cols * cw + 22, gy - 20, 'reference', fill=GREY); l.text(gx - 30, gy + rows * ch + 46, 'query', fill=GREY, anchor='middle')
    l.actor(70, 700, 'chip', ['every reference block meets', 'every query block: a work unit'])

    l = layer('step_2', '2 Find seed hits, drop the weak'); l.head(640, HEAD, 2, 'Find seed hits, drop the weak')
    sx, sy, s = 690, TOP - 16, 332
    for (ax, ay), (bx, by) in (((gx + 3 * cw, gy + ch), (sx, sy)), ((gx + 3 * cw, gy + 2 * ch), (sx, sy + s))): l.line(ax, ay, bx, by, FAINT, 1.6)
    l.rect(sx, sy, s, s, BUTTER, LINE, 3, 0)
    rnd = random.Random(7); keep = [(sx + 96, sy + 112), (sx + 214, sy + 230), (sx + 258, sy + 74)]
    for _ in range(150):
        x, y = sx + 14 + rnd.random() * (s - 28), sy + 14 + rnd.random() * (s - 28)
        if all(abs(x - kx) + abs(y - ky) > 26 for kx, ky in keep): l.circle(x, y, 4.6, WHITE, FAINT, 1.5)
    for kx, ky in keep: l.circle(kx, ky, 8.4, GREEN, LINE, 2)
    l.actor(640, 700, 'card', ['a dot is a seed hit. The score', 'gate drops most of them'])

    l = layer('step_3', '3 Extend along the diagonal'); l.head(1210, HEAD, 3, 'Extend along the diagonal')
    zx, zy, z = 1236, TOP - 16, 332; kx, ky = keep[1]
    for (ax, ay), (bx, by) in (((kx + 6, ky - 6), (zx, zy)), ((kx + 6, ky + 6), (zx, zy + z))): l.line(ax, ay, bx, by, FAINT, 1.6)
    l.rect(zx, zy, z, z, WHITE, LINE, 3, 0)
    a, b = (zx + 58, zy + 58), (zx + z - 58, zy + z - 58); m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    l.tube((a, (a[0] + 60, a[1] + 60), (b[0] - 60, b[1] - 60), b), GREEN, 16, heads=(True, True))
    l.circle(*m, 11, WHITE, LINE, 2.4)
    l.text(zx + z - 16, zy + 44, 'reference', fill=GREY, anchor='end'); l.text(zx + 16, zy + z - 22, 'query', fill=GREY)
    l.arrow(zx + z - 150, zy + 62, zx + z - 20, zy + 62, GREY, 2, head=13); l.arrow(zx + 36, zy + z - 190, zx + 36, zy + z - 62, GREY, 2, head=13)
    l.actor(1210, 700, 'card', ['no gaps, so an HSP stays on one', 'diagonal. Keep 3,000 or more'])
    x, y = zx + z + 72, zy + z / 2 - 35
    l.arrow(zx + z + 14, zy + z / 2, zx + z + 58, zy + z / 2, LINE, 3, head=18); l.sheet(x, y, LEAF)
    l.text(x + 27, y - 16, 'segments', anchor='middle'); l.text(x + 27, y + 106, 'for LASTZ', fill=GREY, anchor='middle')
    return L, (W, H)


# ---------------------------------------------------------------- the seed pattern
def seed_pattern():
    L, layer = layers(); W, H = 1800, 570; p = 38; ya, d = 330, 52; inn = d - RW / 2 - 2
    ref = 'TCAGTGACTTGCAATGCAG'
    def query(swap=None):
        q = list(ref)
        for i, c in ((3, 'T'), (6, 'G'), (10, 'A'), (14, 'A')): assert i not in CARE and q[i] != c; q[i] = c
        if swap is not None: assert swap in CARE; q[swap] = {'A': 'G', 'G': 'A', 'C': 'T', 'T': 'C'}[q[swap]]
        return ''.join(q)
    def one(l, x0, n, head, swap, notes):
        l.head(x0 - 40, 110, n, head); q = query(swap); xs = [x0 + i * p for i in range(19)]
        for i, x in enumerate(xs):
            on = i in CARE; l.rect(x - 13, 170, 26, 26, INK if on else WHITE, LINE, 2, 4)
            kind = 'swap' if i == swap else 'on' if on else 'off'
            assert (ref[i] == q[i]) or kind != 'on'
            l.tooth(x, ya - inn, ya + inn, kind, 15)
            fade = GREY if not on else INK
            l.text(x, ya - d - 28, ref[i], SMALL, 600 if on else 400, fade, 'middle'); l.text(x, ya + d + 49, q[i], SMALL, 600 if on else 400, fade, 'middle')
        l.ribbon(f'M{xs[0] - 22} {ya - d}H{xs[-1] + 22}', BLUE); l.ribbon(f'M{xs[0] - 22} {ya + d}H{xs[-1] + 22}', CORAL)
        l.text(xs[0] - 40, 496, notes, fill=GREY)
        return xs
    l = layer('step_1', '1 Compare 12 of 19 positions')
    xs = one(l, 110, 1, 'Compare 12 of 19 positions', None, ['a black square: this position is compared.', 'The other 7 may hold any base'])
    l.text(xs[-1] + 44, ya - d + 10, 'reference', fill=GREY); l.text(xs[-1] + 44, ya + d + 10, 'query', fill=GREY)
    l = layer('step_2', '2 Allow one transition')
    xs = one(l, 1046, 2, 'Allow one transition', 7, ['one of the 12 may differ by a transition:', 'A for G, or C for T (yellow)'])
    return L, (W, H)


# ---------------------------------------------------------------- how a genome is cut up
def pieces():
    L, layer = layers(); W, H = 1800, 800; X0, X1 = 720, 1730; bh = 52
    def zoom(l, a, b, y0, y1): 
        for (x, xx) in ((a, X0), (b, X1)): l.line(x, y0, xx, y1, FAINT, 1.6)

    y = 150
    l = layer('step_1', '1 Pack sequences into blocks'); l.head(70, y - 20, 1, 'Pack sequences into blocks')
    l.text(130, y + 24, ['-B: about 500 million bases.', 'A sequence is never cut'], fill=GREY)
    groups = ((190, 138), (150, 100, 82), (112, 92, 60, 40)); k = (X1 - X0 - 2 * 44 - 6 * 6) / sum(sum(g) for g in groups); x = X0; ends = []
    for gi, g in enumerate(groups):
        a = x
        for w in g: l.rect(x, y - bh / 2, w * k, bh, CORAL if gi == 1 else PEACH, LINE, 2, 8); x += w * k + 6
        b = x - 6; ends.append((a, b))
        l.text((a + b) / 2, y - bh / 2 - 18, f'block {gi}', anchor='middle'); x += 44 - 6
    a1, b1 = ends[1]

    y2 = 340
    l = layer('step_2', '2 Cut a block into intervals'); l.head(70, y2 - 20, 2, 'Cut a block into intervals')
    l.text(130, y2 + 24, ['-I: 10 million bases of the query.', 'Each interval has its own file'], fill=GREY)
    zoom(l, a1, b1, y + bh / 2 + 4, y2 - bh / 2 - 4)
    cells = row(8, X0, X1, 6)
    for i, (cx, cw) in enumerate(cells):
        l.rect(cx, y2 - bh / 2, cw, bh, CORAL if i == 2 else PEACH, LINE, 2, 6)
        l.text(cx + cw / 2, y2 + 10, f'tmp{i + 1}' if i < 3 else '...', anchor='middle', fill=INK)
    a2, b2 = cells[2][0], cells[2][0] + cells[2][1]

    y3 = 530
    l = layer('step_3', '3 Cut an interval into batches'); l.head(70, y3 - 20, 3, 'Cut an interval into batches')
    l.text(130, y3 + 24, ['-C: 250,000 positions,', 'so 40 batches per interval'], fill=GREY)
    zoom(l, a2, b2, y2 + bh / 2 + 4, y3 - bh / 2 - 4)
    cells = row(40, X0, X1, 4)
    for i, (cx, cw) in enumerate(cells): l.rect(cx, y3 - bh / 2, cw, bh, CORAL if i == 13 else PEACH, LINE, 1.6, 4)
    a3, b3 = cells[13][0], cells[13][0] + cells[13][1]

    y4 = 706; h4 = 96
    l = layer('step_4', '4 Cut its seed hits into chunks'); l.head(70, y4 - 20, 4, 'Cut its seed hits into chunks')
    l.text(130, y4 + 24, ['--max-hits: about how many', 'seed hits go into one chunk'], fill=GREY)
    zoom(l, a3, b3, y3 + bh / 2 + 4, y4 - h4 / 2 - 4)
    cutx = X0 + (X1 - X0) * .56
    l.rect(X0, y4 - h4 / 2, cutx - X0 - 5, h4, WHITE, LINE, 2, 8); l.rect(cutx + 5, y4 - h4 / 2, X1 - cutx - 5, h4, WHITE, LINE, 2, 8)
    rnd = random.Random(11)
    for _ in range(170):
        x, yy = X0 + 16 + rnd.random() * (X1 - X0 - 32), y4 - h4 / 2 + 14 + rnd.random() * (h4 - 28)
        if abs(x - cutx) > 16 and not (x < X0 + 150 and yy < y4 - 6) and not (cutx < x < cutx + 190 and yy < y4 - 6): l.circle(x, yy, 4.6, WHITE, FAINT, 1.5)
    l.text(X0 + 16, y4 - 14, 'a chunk'); l.text(cutx + 21, y4 - 14, 'next chunk')
    return L, (W, H)


# ---------------------------------------------------------------- why the cuts matter
def chunks():
    L, layer = layers(); W, H = 1800, 600
    l = layer('case_0', 'Two seed hits, one HSP'); l.text(70, 104, 'Two seed hits, one HSP', 36, 600)
    zx, zy, z = 110, 170, 300
    l.rect(zx, zy, z, z, WHITE, LINE, 3, 0)
    a, b = (zx + 50, zy + 50), (zx + z - 50, zy + z - 50)
    l.tube((a, (a[0] + 60, a[1] + 60), (b[0] - 60, b[1] - 60), b), GREEN, 16)
    for t in (.36, .64): l.circle(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, 11, WHITE, LINE, 2.4)
    l.text(zx + z - 16, zy + 44, 'reference', fill=GREY, anchor='end'); l.text(zx + 16, zy + z - 22, 'query', fill=GREY)
    l.text(70, 530, ['two hits on one diagonal are', 'extended to the same HSP'], fill=GREY)

    def hits(l, x0, split):
        n, q, y = 12, 38, 250; xs = [x0 + 24 + i * q + (26 if split and i >= 6 else 0) for i in range(n)]
        boxes = [(xs[0] - 22, xs[5] + 22), (xs[6] - 22, xs[-1] + 22)] if split else [(xs[0] - 22, xs[-1] + 22)]
        for a, b in boxes: l.rect(a, y - 34, b - a, 68, BUTTER, LINE, 2, 12)
        for i, x in enumerate(xs): l.circle(x, y, 9.5 if i in (4, 7) else 6, GREEN if i in (4, 7) else WHITE, LINE if i in (4, 7) else FAINT, 2 if i in (4, 7) else 1.5)
        if split:
            cx = (xs[5] + xs[6]) / 2; l.line(cx, y - 64, cx, y + 64, LINE, 2.4, '7 6')
        for a, b in boxes:
            m = (a + b) / 2; l.arrow(m, y + 48, m, y + 118, LINE, 2.6, head=16); l.rect(m - 92, y + 130, 184, 30, GREEN, LINE, 2, 6)
        return xs, boxes
    l = layer('case_1', 'One chunk: one copy'); l.text(640, 104, 'One chunk: one copy', 36, 600)
    xs, boxes = hits(l, 640, False); l.text(640, 170, 'the seed hits of one chunk', fill=GREY)
    l.text(640, 530, ['the two HSPs are the same,', 'so one of them is removed'], fill=GREY)
    l = layer('case_2', 'Two chunks: two copies'); l.text(1230, 104, 'Two chunks: two copies', 36, 600)
    xs, boxes = hits(l, 1230, True); l.text(1230, 170, 'a cut falls between the hits', fill=GREY)
    l.text(1230, 530, ['each chunk keeps its own', 'HSP, so it is written twice'], fill=GREY)
    return L, (W, H)


# ---------------------------------------------------------------- several GPUs, one order
def gpu_order():
    L, layer = layers(); W, H = 1800, 620; s = 62
    def unit(l, x, y, n, w=s, fill=BUTTER): l.rect(x, y, w, s, fill, LINE, 2, 8); l.text(x + w / 2, y + s / 2 + 10, str(n), SMALL, 600, INK, 'middle')

    l = layer('step_1', '1 Number the work units'); l.head(70, 110, 1, 'Number the work units')
    for i in range(6): unit(l, 76 + i * (s + 10), 250, i)
    l.actor(70, 500, 'chip', ['the plan fixes the order', 'before the run starts'])

    l = layer('step_2', '2 Run them on the GPUs'); l.head(600, 110, 2, 'Run them on the GPUs')
    x0 = 700
    for lane, (y, runs) in enumerate(((196, ((0, 210), (2, 110), (4, 130))), (304, ((1, 96), (3, 230), (5, 104))))):
        l.card(612, y + 9, 1.15); x = x0
        for n, w in runs: unit(l, x, y, n, w); x += w + 8
    l.arrow(x0, 400, x0 + 470, 400, GREY, 2, head=13); l.text(x0 + 484, 410, 'time', fill=GREY)
    l.actor(600, 500, 'card', ['unit 1 is ready before unit 0,', 'so its result has to wait'])

    l = layer('step_3', '3 Write in that order'); l.head(1290, 110, 3, 'Write in that order')
    for i in range(6):
        x = 1296 + i * 70; l.sheet(x, 242, LEAF); l.text(x + 27, 352, str(i), SMALL, 600, INK, 'middle')
    l.actor(1290, 500, 'chip', ['the same files as with', 'one GPU'])
    return L, (W, H)


# ---------------------------------------------------------------- the name of a file
def file_name():
    L, layer = layers(); W, H = 1800, 430; size, y = 84, 236
    l = layer('name', 'The file name')
    parts = (('tmp3', CORAL, 'low', ['interval 3 of', 'the query block']), ('.', None, None, None), ('block1', CORAL, 'up', ['query block 1']), ('.', None, None, None),
             ('r0', BLUE, 'low', ['reference', 'block 0']), ('.', None, None, None), ('plus', STONE, 'up', ['strand of the query:', 'plus or minus']), ('.', None, None, None),
             ('segments', GREEN, 'low', ['one HSP per line,', 'for LASTZ']))
    total = sum(width(p[0], size, 600) for p in parts); x = (W - total) / 2
    for word, colour, where, note in parts:
        w = width(word, size, 600); l.text(x, y, word, size, 600, INK if colour else GREY)
        if colour:
            m = x + w / 2
            if where == 'low':
                l.rect(x, y + 24, w, 10, colour, LINE, 1.5, 4); l.text(m, y + 84, note, anchor='middle')
            else:
                l.rect(x, y - 86, w, 10, colour, LINE, 1.5, 4); l.text(m, y - 108 - (len(note) - 1) * SMALL * 1.2, note, anchor='middle')
        x += w
    return L, (W, H)


FIGURES = dict(pipeline=pipeline, **{'how-it-works': how_it_works, 'seed-pattern': seed_pattern, 'pieces': pieces, 'chunks': chunks, 'gpu-order': gpu_order, 'file-name': file_name})

# The dark theme: the same drawing on a dark ground. Paper, ink, outlines and the faint fills change; the colours with a meaning stay.
DARK = {'#FAF9F5': '#0B0B0B', '#1F1E1D': '#EDEDED', '#4A4946': '#C9C8C2', '#66655F': '#A8A7A0', '#FFFFFF': '#1B1B1A', '#FBF2D3': '#3A3320',
        '#A09E95': '#77766F', '#DDE9D0': '#26331C', '#3F6A22': '#A5CC84', '#F8DCCB': '#4A2E22', '#C9D7E3': '#26343F', '#87867F': '#A8A7A0', '#CFCDC4': '#8E8C84'}
def dark(svg): return re.sub('#[0-9A-Fa-f]{6}', lambda m: DARK.get(m.group(0).upper(), m.group(0)), svg)


def outlined(jobs):
    """[(svg with text, svg for the web)]: the text becomes outlines, and nothing of Inkscape's own stays in the file."""
    env = dict(os.environ, DBUS_SESSION_BUS_ADDRESS='disabled:'); P = []
    for src, out in jobs:
        P.append((out, subprocess.Popen(['inkscape', src, '--export-text-to-path', '--export-plain-svg', f'--export-filename={out}'], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)))
    for out, p in P:
        err = p.communicate()[1]
        if p.returncode or not os.path.exists(out): raise SystemExit(f'Inkscape did not make {out}: {err.decode()[-400:]}')
        s = open(out).read(); assert '<text' not in s and 'sodipodi' not in s and '/home/' not in s, out
        s = re.sub(r'<\?xml[^>]*\?>\s*', '', s); s = re.sub(r'<!--.*?-->\s*', '', s, flags=re.S); s = re.sub(r'<metadata.*?</metadata>\s*', '', s, flags=re.S)
        s = re.sub(r'(\d+\.\d{2})\d+', r'\1', s)
        open(out, 'w').write(s)


if __name__ == '__main__':
    names = sys.argv[1:] or list(FIGURES); web = os.path.join(HERE, '..', 'public', 'figures'); os.makedirs(web, exist_ok=True); jobs, bad = [], 0
    for n in names:
        L, (W, H) = FIGURES[n](); bad += check(L, (0, 0, W, H), n); svg = page(L, (0, 0, W, H))
        write(f'{HERE}/svg/{n}.svg', svg); write(f'{HERE}/svg/{n}-dark.svg', dark(svg))
        jobs += [(f'{HERE}/svg/{n}.svg', f'{web}/{n}.svg'), (f'{HERE}/svg/{n}-dark.svg', f'{web}/{n}-dark.svg')]
        print(f'{n}: {W} x {H}')
    if bad: raise SystemExit(f'{bad} texts touch something or leave the page')
    outlined(jobs)
