"""Claude 2026-11-27: busca de bacias para o OpenCalphad (pyOC), usada pela pcgui (pcgui/core/oc_engine.py) e pelo
backend do refino remoto (oc_backend.py). Copiado para build/ pelo build_win.sh (e para build_pyoc/ no PC remoto).

O minimizador do OC (calceq7) mantém a ocupação de sítios de onde parte: uma fase ordenada (mu, sigma, Laves ...) que
começa na bacia errada (mu com Cr em vez de Co na 1ª subrede) termina num mínimo local, até ~1 kJ/mol acima do
verdadeiro. A grade não ajuda: os pontos da bacia certa ficam ~0,2 RT acima do plano tangente final e só o ótimo
dentro da bacia fica abaixo dele.

Para fases estáveis com várias subredes misturadas e fases com partição ordem/desordem, usa a grade
como fonte de constituições. Para fases metaestáveis, considera também partidas ricas em cada elemento.
  1. pygridcand (OC, gtp3Y.F90 grid_candidates) devolve os pontos de grade mais próximos do plano final, diferentes
     entre si e da constituição atual;
  2. cada candidato é refinado com o potencial químico fixo: minimiza F(y) = G(y)/RT - sum_i mu_i n_i(y)/RT (por
     fórmula), Newton com as restrições sum y = 1 por subrede (tqcph1 dá G, dG/dy e d2G/dy2);
  3. se F < 0 (abaixo do plano), recalcula o equilíbrio sem a grade, a partir do melhor estado até agora, com a fase
     nessa constituição e uma quantidade inicial; fica o menor G.
"""
import numpy as np

YMIN = 1e-12
DEBUG = False


def phase_struct(raw, eq, tup):
    cinsub = np.zeros(10, np.int32); spix = np.zeros(300, np.int32); y = np.zeros(300); sites = np.zeros(10)
    extra = np.zeros(10)
    nsub = raw.pytqgphc1(tup, cinsub, spix, y, sites, extra, eq)
    cin = [int(c) for c in cinsub[:nsub]]
    n = sum(cin)
    names = []
    for k in range(n):
        c = raw.pytqgpcn2(tup, k + 1)
        names.append((c.decode() if isinstance(c, bytes) else c).strip())
    return y[:n].copy(), cin, sites[:nsub].copy(), names


def atoms_fu(y, cin, sites, names):
    """átomos por unidade fórmula (sem as vacâncias): NP (mol de átomos) = amfu * atoms_fu"""
    k, na = 0, 0.0
    for s, m in enumerate(cin):
        na += sites[s] * sum(y[k + j] for j in range(m) if names[k + j] != "VA")
        k += m
    return na


def phase_info(raw, eq, tup):
    """(y, átomos por fórmula) da tupla; (None, None) se o OC der erro (zerado)"""
    try:
        y, cin, sites, names = phase_struct(raw, eq, tup)
    except Exception:  # noqa: BLE001
        y = None
    if _err(raw, "phase_info") or y is None:
        return None, None
    return y, atoms_fu(y, cin, sites, names)


def refine(raw, eq, tup, y0, cin, sites, names, mu_rt, iters=40, mix=0.15):
    """minimiza F(y) = G/RT - sum mu/RT * n(y) por fórmula, com sum y = 1 em cada subrede; devolve (y, F/átomo)"""
    n = len(y0)
    # n_i(y) = sum_s a_s y_si  ->  dF/dy_si = dG/dy_si - a_s mu_c(si)
    lin = np.zeros(n); atoms = np.zeros(n); k = 0
    for s, m in enumerate(cin):
        for j in range(m):
            c = names[k]
            if c in mu_rt:
                lin[k] = sites[s] * mu_rt[c]
                atoms[k] = sites[s]
            k += 1
    A = np.zeros((len(cin), n)); k = 0
    for s, m in enumerate(cin):
        A[s, k:k + m] = 1.0; k += m
    gtp = np.zeros(6); dgdy = np.zeros(n); dt = np.zeros(n); dp = np.zeros(n); h = np.zeros(n * (n + 1) // 2)
    # d2G/dy2 empacotada como no OC: ixsym(i,j) = i + j(j-1)/2 (1-based, i <= j), triângulo superior por colunas
    ii, jj = np.triu_indices(n)
    pos = ii + jj * (jj + 1) // 2

    def evalf(y):
        raw.pytqsphc1(tup, y.copy(), np.zeros(10), eq)
        err = raw.pygeterr()
        if err:       # com um erro pendente o tqcph1 não pode ser chamado
            raw.pyseterr(0)
            raise RuntimeError(f"tqsphc1 error {err}")
        raw.pytqcph1(tup, 2, 0, gtp, dgdy, dt, dp, h, eq)
        err = raw.pygeterr()
        if err:
            raw.pyseterr(0)
            raise RuntimeError(f"tqcph1 error {err}")
        H = np.zeros((n, n))
        H[ii, jj] = h[pos]
        H = H + np.triu(H, 1).T
        return gtp[0] - lin @ y, dgdy[:n] - lin, H

    # ponto interior: os candidatos da grade estão na fronteira (frações 1e-12) e lá o passo de Newton fica
    # limitado a ~1e-12
    y = np.clip(np.asarray(y0, float), YMIN, 1.0).copy(); k = 0
    for m in cin:
        if m > 1:
            y[k:k + m] = (1 - mix) * y[k:k + m] / y[k:k + m].sum() + mix / m
        k += m
    f, g, H = evalf(y)
    for _ in range(iters):
        # Newton com restrições lineares (KKT); regulariza H até ficar positiva no espaço nulo
        lam = 0.0
        for _try in range(8):
            K = np.block([[H + lam * np.eye(n), A.T], [A, np.zeros((len(cin), len(cin)))]])
            try:
                sol = np.linalg.solve(K, np.concatenate([-g, np.zeros(len(cin))]))
            except np.linalg.LinAlgError:
                lam = max(1.0, 10 * lam); continue
            d = sol[:n]
            if g @ d < 0:
                break
            lam = max(1.0, 10 * lam)
        else:
            break
        # passo truncado por componente: uma fração pode cair no máximo 10x por iteração (a truncagem uniforme
        # no primeiro componente que chega a zero deixa o passo em ~1e-2); depois renormaliza cada subrede
        tmax = 1.0
        t = tmax
        while t > 1e-6:
            yn = np.maximum(y + t * d, 0.1 * y)
            yn = np.maximum(yn / (A.T @ (A @ yn)), YMIN)
            fn, gn, Hn = evalf(yn)
            if fn < f - 1e-4 * t * abs(g @ d):
                break
            t *= 0.5
        else:
            break
        conv = abs(f - fn) < 1e-10
        if DEBUG:
            print("refine", _, round(f, 6), "->", round(fn, 6), "t", t, "tmax", round(tmax, 4), "lam", lam)
        y, f, g, H = yn, fn, gn, Hn
        if conv:
            break
    na = float(atoms @ y) or 1.0
    raw.pytqsphc1(tup, y.copy(), np.zeros(10), eq)
    return y, f / na


R = 8.31451   # constante dos gases do OC
PHMFS = 8     # bit de fase com conjunto de frações desordenado
RESTORE_GM_TOL = 0.05  # J/mol, variação de GM por reconvergir o mesmo estado


def _tuples(raw, eq, entered, base):
    """(tupla, nome) das fases entradas (entered=None: todas), com os conjuntos de composição criados pela grade"""
    out = []
    for tup in range(1, raw.pytqgnp(eq) + 1):
        nm = raw.pytqgpn(tup, eq)
        nm = (nm.decode() if isinstance(nm, bytes) else nm).strip()
        if entered is None or base(nm) in entered:
            out.append((tup, nm))
    return out


def phase_list(oc, raw, eq):
    """fases estáveis do equilíbrio atual: [{tname, y, amount, subl}] (y na ordem do OC, subl como no pyOC)"""
    res = oc.getPhasesAtEquilibrium()
    amounts, const = res.getPhaseMolarAmounts(), res.getPhaseConstituentComposition()
    out = []
    for name, amount in amounts.items():
        amount = float(amount)
        if not np.isfinite(amount) or amount <= 0:
            continue
        c = const.get(name, {})
        subl = [c[k] for k in sorted(c, key=lambda s: int(s.split()[-1]))] if c and "sublattice 0" in c else [c]
        y, afu = phase_info(raw, eq, raw.pytqgpi(name, eq))
        out.append(dict(tname=name, y=y, afu=afu, amount=amount,
                        subl=[{k: float(v) for k, v in s.items()} for s in subl]))
    return out


def restore(oc, raw, eq, state, entered=None, base=lambda s: s):
    """valores de partida para um cálculo sem a grade: as fases estáveis de state com suas constituições e quantidades,
    as outras fases entradas com quantidade 0 (o calceq7 toma como estáveis as fases com quantidade positiva)"""
    stable = {p["tname"]: p for p in state["phases"] if p.get("tname")}
    for tup, tname in _tuples(raw, eq, entered, base):
        p = stable.get(tname)
        if p is not None and p.get("y") is not None:
            raw.pytqsphc1(tup, p["y"].copy(), np.zeros(10), eq)
        # pytqphsts grava a quantidade em amfu (mol de unidades fórmula); NP é mol de átomos
        amfu = 0.0
        if p is not None:
            afu = p.get("afu")
            amfu = float(p["amount"]) / afu if afu else float(p["amount"])
        raw.pytqphsts(tup, 0, amfu, eq)
        _err(raw, f"restore {tname}")


def _err(raw, where, debug=False):
    """zera o código de erro do OC (um erro pendente faz todo calcg seguinte falhar e a releitura do banco abortar)"""
    e = raw.pygeterr()
    if e:
        raw.pyseterr(0)
        if debug:
            print("OC basin erro", e, "em", where, flush=True)
    return e


def rich_starts(cin, names, elements, rich=0.6):
    """uma constituição por elemento: fração `rich` dele em cada subrede que o contém, o resto dividido entre os
    outros elementos da subrede (vacância com 1e-4 quando há elementos)"""
    out = []
    for e in elements:
        if e not in names:
            continue
        y = []; k = 0
        for m in cin:
            sub = names[k:k + m]; k += m
            els = [c for c in sub if c != "VA"]
            if m == 1 or not els:
                y += [1.0] * m if m == 1 else [1.0 / m] * m
                continue
            w = {}
            for c in sub:
                if c == "VA":
                    w[c] = 1e-4
                elif e in els:
                    w[c] = rich if c == e else (1 - rich) / max(1, len(els) - 1)
                else:
                    w[c] = 1.0 / len(els)
            t = sum(w.values())
            y += [w[c] / t for c in sub]
        out.append(np.array(y))
    return out


def grid_candidates(raw, eq, tup, nbest, debug=False):
    # os buffers têm de ter mxy*nbest e nbest posições: o Fortran (tamanho assumido) não confere; ny > mxy dá erro
    mxy = 300
    yc = np.zeros(mxy * nbest); dgc = np.zeros(nbest)
    ny, nc = raw.pygridcand(tup, nbest, mxy, yc, dgc, eq)
    if _err(raw, f"pygridcand {tup}", debug):
        return []
    return [yc[k * mxy:k * mxy + ny].copy() for k in range(nc)]


def basin_search(oc, raw, eq, first, T, entered, read, restore, grid_off, base=lambda s: s, rounds=2, nbest=6,
                 maxtries=6, debug=False):
    """first: resultado (dict com phases[tname, y, amount, subl], MU em J/mol, GM em J/mol, N = 1); read(oc) -> dict
    no mesmo formato; restore(state) deixa o OC pronto para recalcular sem a grade a partir de state;
    entered: nomes-base das fases entradas (None: todas). Devolve o melhor dict."""
    best = first
    for _round in range(rounds):
        mu_rt = {e: v / (R * T) for e, v in best["MU"].items()}
        stable = {p["tname"]: p for p in best["phases"] if p.get("tname")}
        cands = []    # (F/átomo, tname, y, estável?)
        for tup, tname in _tuples(raw, eq, entered, base):
            try:
                y0, cin, sites, names = phase_struct(raw, eq, tup)
            except Exception:  # noqa: BLE001
                _err(raw, f"phase_struct {tname}", debug)
                continue
            if _err(raw, f"phase_struct {tname}", debug):
                continue
            if not any(m > 1 for m in cin):
                continue
            # o refine só sabe a estequiometria de constituintes que são elementos (ou VA)
            if any(c != "VA" and c not in mu_rt for c in names):
                continue
            p = stable.get(tname)
            starts = []
            if p is None:
                # metastável: a constituição atual e uma partida rica em cada elemento (o BCC rico em W da
                # CoCrFeNiW0.5 fica longe da constituição metaestável que o OC deixa, rica em Cr)
                starts = [y0] + rich_starts(cin, names, mu_rt)
            partitioned = hasattr(raw, "pyphasebit") and raw.pyphasebit(tup, PHMFS)
            if partitioned or (p is not None and sum(m > 1 for m in cin) >= 2):
                starts.extend(grid_candidates(raw, eq, tup, nbest, debug))
            seen = [p["y"]] if p is not None and p.get("y") is not None else []
            for ys in starts:
                if len(ys) != len(y0):
                    continue
                if debug:
                    print("OC basin refine", tname, cin, flush=True)
                try:
                    y, f = refine(raw, eq, tup, ys, cin, sites, names, mu_rt)
                except Exception:  # noqa: BLE001
                    _err(raw, f"refine {tname}", debug)
                    continue
                if _err(raw, f"refine {tname}", debug):
                    continue
                if not np.isfinite(f) or f > -1e-6:
                    continue
                if any(len(q) == len(y) and np.max(np.abs(q - y)) < 0.05 for q in seen):
                    continue
                seen.append(y)
                cands.append((f, tname, tup, y, p is not None))
        cands.sort(key=lambda c: c[0])
        if debug:
            print("OC basin candidatos", [(c[1], round(c[0], 5)) for c in cands], flush=True)
        improved = False
        for f, tname, tup, y, was_stable in cands[:maxtries]:
            restore(best)
            _err(raw, "restore", debug)
            raw.pytqsphc1(tup, y.copy(), np.zeros(10), eq)
            if not was_stable:
                afu = atoms_fu(y, *phase_struct(raw, eq, tup)[1:])
                raw.pytqphsts(tup, 0, 0.05 / afu if afu > 0 else 0.05, eq)
            if _err(raw, f"start {tname}", debug):
                continue
            oc.calculateEquilibrium(grid_off)
            if _err(raw, f"equilibrium {tname}", debug):
                continue
            try:
                r = read(oc)
            except Exception:  # noqa: BLE001
                oc.resetErrorCode(); continue
            if debug:
                print("OC basin", tname, round(f, 5), round(r["GM"], 2),
                      [(q.get("name", q.get("tname")), round(q["amount"], 4)) for q in r["phases"]], flush=True)
            if r["GM"] < best["GM"] - 1e-3 and abs(sum(q["amount"] for q in r["phases"]) - 1.0) < 1e-6:
                best, improved = r, True
        # o estado do OC tem de voltar a ser o melhor: a próxima rodada usa o plano tangente dele, e um cálculo
        # seguinte sem a grade parte dele (a geração dos candidatos e o refine também mexem no registro)
        restore(best)
        _err(raw, "restore", debug)
        oc.calculateEquilibrium(grid_off)
        if _err(raw, "equilibrium best", debug):
            return dict(best, state_restored=False)
        try:
            restored = read(oc)
        except Exception:  # noqa: BLE001
            oc.resetErrorCode()
            return dict(best, state_restored=False)
        if (not np.isfinite(restored["GM"]) or restored["GM"] > best["GM"] + RESTORE_GM_TOL
                or abs(sum(p["amount"] for p in restored["phases"]) - 1.0) >= 1e-6):
            return dict(best, state_restored=False)
        # A reconvergência pode arredondar as frações e deslocar ligeiramente GM e MU.
        # Mantém a identidade do dicionário que o refino usa para detectar um novo mínimo.
        best.update(restored)
        if not improved:
            break
    _err(raw, "end", debug)
    return best
