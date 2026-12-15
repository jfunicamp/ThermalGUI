"""Claude 2026-11-26: prepara um TDB para o OpenCalphad 7.
  1. quebra linhas > 110 caracteres em espaços (o OC trunca em 120);
  2. com --elements, remove as fases que ficam com alguma subrede sem constituinte nos elementos escolhidos (+VA),
     com seus parâmetros: o OC as mantém e elas estragam o sistema de equações mesmo suspensas;
  3. interação ternária dependente da composição (graus 1/2) precisa dos três graus no OC; o pycalphad aceita graus
     faltando (= zero). Os graus que faltam são acrescentados com valor 0 (mesmo modelo).
  4. o TPFUN do OC não aceita "/" ("Illegal character" e o parâmetro é descartado): divisão por constante numérica
     vira multiplicação pelo inverso; qualquer outra divisão é avisada em stderr.
  6. TYPE_DEFINITION com espaços repetidos (bug DIS_PART do OC) é normalizada.
  5. colchetes de agrupamento "w*(a+b)" em FUNCTION/PARAMETER viram forma linear (o OC sem o patch 20261127 não
     aplica o fator w aos termos do colchete).
  python tdb4oc.py origem.tdb destino.TDB [--elements AL,CO,CR,FE,NI]"""
import re, sys

args = sys.argv[1:]
els = None
if "--elements" in args:
    k = args.index("--elements")
    els = set(args[k + 1].upper().split(",")) | {"VA"}
    del args[k:k + 2]
src, dst = args
txt = open(src, encoding="utf-8", errors="replace").read()
ents, cur = [], ""
for line in txt.splitlines():
    if (line.lstrip().startswith("$") or not line.strip()) and not cur.strip():
        # comentários e linhas em branco entre entradas ficam como entradas próprias (senão grudam no PARAMETER)
        ents.append(cur + line[:110] + "\n")
        cur = ""
        continue
    cur += line + "\n"
    if "!" in line:
        ents.append(cur)
        cur = ""
if cur:
    ents.append(cur)

# 0a. Claude 2026-12-06: bug do leitor do OC 7.004: TYPE_DEFINITION ... DIS_PART com mais de um espaço seguido
#     ("B2       DIS_PART BCC_A2   ,,,!", p. ex. o alcrni_dupin.tdb) faz o OC ignorar em silêncio a parte desordenada
#     (FCC_A1/BCC_A2 não entram: L12/B2 sem os termos de referência). Espaços repetidos viram um só nessas linhas.
ents = [re.sub(r"[ \t]+", " ", e) if re.match(r"\s*TYPE_DEF", e, re.I) else e for e in ents]

# 0. sintaxe abreviada que o pycalphad aceita e o OC não: PAR/PARA/PARAM -> PARAMETER, grau ausente -> ;0,
#    temperatura inicial ausente -> 298.15, temperatura final ausente antes de "N" -> 6000
PARX = re.compile(r"^(\s*)PAR[A-Z]*\s+([A-Z0-9]+\()([^)]*)\)\s*(.*)$", re.I | re.S)


def _normalize(e):
    m = PARX.match(e)
    if not m:
        return e
    lead, ident, inside, rest = m.groups()
    if ";" not in inside:
        inside += ";0"
    if not re.match(r"[0-9.]", rest.strip()):
        rest = "298.15 " + rest.strip()
    if not re.search(r"[0-9]\s+N\b", rest):
        rest = re.sub(r";\s*N\b", "; 6000 N", rest, count=1)
    return f"{lead}PARAMETER {ident}{inside}) {rest}"


ents = [_normalize(e) for e in ents]

# 0b. divisão por constante -> multiplicação pelo inverso (Claude 2026-11-26); não converte a/b**n (precedência)
DIV = re.compile(r"/\s*([0-9]+(?:\.[0-9]*)?(?:[EeDd][+-]?[0-9]+)?)(?![0-9.]|\s*\*\*)")


def _nodiv(e):
    if e.lstrip().startswith("$") or "/" not in e:
        return e
    out = DIV.sub(lambda m: "*" + repr(1.0 / float(m.group(1).upper().replace("D", "E"))), e)
    if "/" in out:
        sys.stderr.write("tdb4oc: division left unconverted (OC will drop it): " + out.strip()[:160] + "\n")
    return out


ents = [_nodiv(e) for e in ents]

# 0c. colchetes de agrupamento "w*(a+b)" (Claude 2026-11-27): o ct1efn do OC 7.004 original não aplica o fator w
#     aos termos do colchete (soma w como constante). O OC corrigido (gtp3Z.F90, patch 20261127) já distribui o
#     fator; por segurança, e para OCs sem o patch, as expressões com colchete viram forma linear aqui.
UNARY = {"LN", "LOG", "EXP", "ERF", "GEIN", "MAX1"}
_TOK = re.compile(r"\s*(?:(?P<num>(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[EeDd][+-]?[0-9]+)?)|(?P<id>[A-Za-z_][A-Za-z0-9_]*#?)"
                  r"|(?P<op>\*\*|[-+*()^]))")


class _NoExpand(Exception):
    pass


def _toks(s):
    out, i = [], 0
    while i < len(s):
        if s[i].isspace():
            i += 1
            continue
        m = _TOK.match(s, i)
        if not m:
            raise _NoExpand(s[i:])
        kind = m.lastgroup
        out.append((kind, m.group(kind)))
        i = m.end()
    return out


def _mul(a, b):
    out = {}
    for (ta, fa), ca in a.items():
        for (tb, fb), cb in b.items():
            k = (ta + tb, tuple(sorted(fa + fb)))
            out[k] = out.get(k, 0.0) + ca * cb
    return out


class _Lin:
    """polinômio: {(potência de T, (fatores opacos ordenados)): coeficiente}"""

    def __init__(self, toks):
        self.t, self.i = toks, 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else (None, None)

    def take(self):
        tok = self.peek()
        self.i += 1
        return tok

    def power(self):
        kind, v = self.take()
        sign = 1
        if v == "(":
            kind, v = self.take()
            if v in "+-":
                sign = -1 if v == "-" else 1
                kind, v = self.take()
            if kind != "num" or self.take()[1] != ")":
                raise _NoExpand("power")
        elif kind != "num":
            raise _NoExpand("power")
        if not re.fullmatch(r"[0-9]+", v):
            raise _NoExpand("power")
        return sign * int(v)

    def raw_group(self):
        """texto de um argumento de função unária, entre parênteses (opaco)"""
        if self.take()[1] != "(":
            raise _NoExpand("unary")
        depth, txt = 1, ""
        while depth:
            kind, v = self.take()
            if kind is None:
                raise _NoExpand("unbalanced")
            depth += (v == "(") - (v == ")")
            if depth:
                txt += v
        return txt

    def factor(self):
        kind, v = self.take()
        if kind == "num":
            return {(0, ()): float(v.upper().replace("D", "E"))}
        if kind == "id":
            u = v.upper().rstrip("#")      # referência TDB "GHSERNI#": o OC também ignora o '#'
            if u in UNARY and self.peek()[1] == "(":
                return {(0, (f"{u}({self.raw_group()})",)): 1.0}
            n = 1
            if self.peek()[1] in ("**", "^"):
                self.take()
                n = self.power()
            if u == "T":
                return {(n, ()): 1.0}
            return {(0, (u if n == 1 else f"{u}**({n})",)): 1.0}
        if v == "(":
            p = self.expr()
            if self.take()[1] != ")":
                raise _NoExpand("unbalanced")
            if self.peek()[1] in ("**", "^"):
                raise _NoExpand("power of a bracket")
            return p
        raise _NoExpand(str(v))

    def term(self):
        p = self.factor()
        while self.peek()[1] == "*":
            self.take()
            p = _mul(p, self.factor())
        return p

    def expr(self):
        acc, first = {}, True
        while True:
            kind, v = self.peek()
            if v in ("+", "-"):
                self.take()
                sign = -1.0 if v == "-" else 1.0
            elif first:
                sign = 1.0
            else:
                return acc
            first = False
            for k, c in self.term().items():
                acc[k] = acc.get(k, 0.0) + sign * c


def _fmt_poly(p):
    parts = []
    for (tp, fs), c in sorted(p.items(), key=lambda kv: (len(kv[0][1]), kv[0][0], kv[0][1])):
        if c == 0.0:
            continue
        # ordem exigida pelo OC: potência de T, símbolos e, por último, a função (LN(...)*T multiplicaria o
        # argumento da função)
        tpart = [] if tp == 0 else ["T"] if tp == 1 else [f"T**{tp}" if tp > 0 else f"T**({tp})"]
        f = tpart + sorted(fs, key=lambda x: ("(" in x.split("**")[0], x))
        parts.append(f"{c:+.15g}" + "".join("*" + x for x in f))
    return " ".join(parts) or "+0"


def _has_group(expr):
    """há um "(" de agrupamento (não argumento de LN/EXP/..., nem T**(-1))?"""
    for m in re.finditer(r"\(", expr):
        before = expr[:m.start()].rstrip()
        if re.search(r"(\*\*|\^)$", before) or re.search(r"(?<![A-Za-z0-9_])(LN|LOG|EXP|ERF|GEIN|MAX1)$", before, re.I):
            continue
        return True
    return False


def _expand(expr):
    if not _has_group(expr):
        return expr
    try:
        p = _Lin(_toks(expr))
        poly = p.expr()
        if p.i != len(p.t):
            raise _NoExpand("trailing")
    except (_NoExpand, ValueError) as err:
        sys.stderr.write(f"tdb4oc: bracket not expanded ({err}): {expr.strip()[:160]}\n")
        return expr
    return " " + _fmt_poly(poly)


NEXP = [0]
# cabeçalho até o limite inferior de T (o ";" do grau fica dentro dos parênteses do PARAMETER)
_HEAD = re.compile(r"\s*(?:FUNCTION|FUNCT|FUNC|FUN)\s+\S+\s+[0-9.Ee+-]+|\s*PARAMETER\s+[A-Z0-9_]+\([^)]*\)\s+[0-9.Ee+-]+",
                   re.I)


def _nobracket(e):
    if e.lstrip().startswith("$") or "(" not in e:
        return e
    m = _HEAD.match(e)
    if not m:
        return e
    segs = e[m.end():].split(";")
    out = []
    for k, seg in enumerate(segs):
        if k == len(segs) - 1:
            out.append(seg)          # depois do último ";": Thi N ref !
            continue
        h = re.match(r"\s*[0-9.Ee+-]+\s+Y", seg, re.I) if k else None
        if k and not h:
            out.append(seg)
            continue
        lead, body = (seg[:h.end()], seg[h.end():]) if h else ("", seg)
        new = _expand(body)
        NEXP[0] += new != body
        out.append(lead + new)
    return e[:m.end()] + ";".join(out)


ents = [_nobracket(e) for e in ents]

drop = set()
if els:
    for e in ents:
        m = re.match(r"\s*CONSTITUENT\s+([A-Z0-9_]+)(?::[A-Z])?\s*:(.*?)!", e, re.S | re.I)
        if m:
            for s in [s for s in m.group(2).split(":") if s.strip()]:
                if not {c.strip().rstrip("%").upper() for c in s.split(",")} & els:
                    drop.add(m.group(1).upper())
                    break

PAR = re.compile(r"\s*PARAMETER\s+([A-Z0-9]+\(([A-Z0-9_]+),([^;]+));(\d)\)\s+([0-9.]+)", re.I)


def owner(e):
    s = e.strip().upper()
    m = re.match(r"(PHASE|CONSTITUENT)\s+([A-Z0-9_]+)", s) or re.match(r"PARAMETER\s+[A-Z0-9]+\(([A-Z0-9_]+)[,:]", s)
    return m.group(m.lastindex) if m else None


# graus por parâmetro ternário (uma subrede com 3 constituintes, as outras com 1)
degrees, first = {}, {}
for i, e in enumerate(ents):
    m = PAR.match(e)
    if not m or owner(e) in drop:
        continue
    subl = m.group(3).split(":")
    if sum(len(s.split(",")) == 3 for s in subl) == 1 and all(len(s.split(",")) in (1, 3) for s in subl):
        key = m.group(1).upper()
        degrees.setdefault(key, set()).add(int(m.group(4)))
        first.setdefault(key, (i, m.group(5)))
extra = {}
for key, ds in degrees.items():
    if ds & {1, 2} and ds != {0, 1, 2}:
        i, tlo = first[key]
        extra.setdefault(i, []).extend(
            f" PARAMETER {key};{d}) {tlo} 0; 6000 N TDB4OC !\n" for d in sorted({0, 1, 2} - ds))

# 4. bug do OC 7.004: um quaternário A,B,C,D sem o nó ternário A,B,C (os três primeiros na ordem da fase) é pendurado
#    sob o ramo errado da árvore de interações e ganha um y a mais quando outro quaternário divide o par A,B.
#    Contorno: declarar G(fase,A,B,C;0) = 0 quando não existir nenhum grau desse ternário.
order = {}
for e in ents:
    m = re.match(r"\s*CONSTITUENT\s+([A-Z0-9_]+)(?::[A-Z])?\s*:(.*?)!", e, re.S | re.I)
    if m:
        order[m.group(1).upper()] = [[c.strip().rstrip("%").upper() for c in s.split(",")]
                                     for s in m.group(2).split(":") if s.strip()]
PARQ = re.compile(r"^\s*PARAMETER\s+G\(([A-Z0-9_]+),([^;]+);(\d)\)\s+([0-9.]+)", re.I | re.M)
have, quats, before = set(), [], {}
for i, e in enumerate(ents):
    m = PARQ.search(e)
    if not m or owner(e) in drop:
        continue
    ph, spec = m.group(1).upper(), m.group(2).upper().replace(" ", "")
    have.add((ph, spec))
    subl = spec.split(":")
    big = [k for k, s in enumerate(subl) if len(s.split(",")) >= 4]
    if len(big) == 1 and len(subl[big[0]].split(",")) == 4:
        quats.append((i, ph, subl, big[0], m.group(4)))
for i, ph, subl, k, tlo in quats:
    cons = subl[k].split(",")
    ref = order.get(ph, [])
    if k < len(ref):
        cons = sorted(cons, key=lambda c: ref[k].index(c) if c in ref[k] else 99)
    pre = subl[:k] + [",".join(cons[:3])] + subl[k + 1:]
    spec = ":".join(pre)
    if (ph, spec) not in have:
        have.add((ph, spec))
        # o OC monta a árvore na ordem de leitura: o nó ternário tem de vir ANTES do quaternário
        before.setdefault(i, []).append(f" PARAMETER G({ph},{spec};0) {tlo} 0; 6000 N TDB4OC_Q !\n")

out = []
for i, e in enumerate(ents):
    if owner(e) in drop:
        continue
    for piece in before.get(i, []) + [e] + extra.get(i, []):
        for line in piece.splitlines():
            while len(line) > 110 and not line.lstrip().startswith("$"):
                cut = line.rfind(" ", 20, 110)
                cut = cut if cut > 0 else 110
                out.append(line[:cut])
                line = "   " + line[cut:].lstrip()
            out.append(line)
open(dst, "w", encoding="ascii", errors="replace").write("\n".join(out) + "\n")
nq = sum(len(v) for v in before.values())
print(f"{len(out)} linhas; fases removidas ({len(drop)}): {sorted(drop)}; parâmetros acrescentados: "
      f"{sum(len(v) for v in extra.values())} graus ternários + {nq} nós ternários de quaternários; "
      f"{NEXP[0]} expressões com colchete expandidas")
