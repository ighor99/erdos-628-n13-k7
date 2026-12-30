#!/usr/bin/env python3
"""
experimento_c6.py — Erdős #628, Ciclo 6: Cierre exhaustivo completo de (n=13, k=7)
mediante streaming paralelo de `wsl nauty-geng -q -c -D4 13 13:26 i/W` hacia Numba JIT.

Cobertura 100% exhaustiva de (n=13, k=7) bajo entradas estrictamente arbitradas:
  - G conexo, no completo, doblemente crítico, 7-cromático de orden n = 13.
  - F = G_bar es conexo (si G = G_1 + G_2, algún factor sería DC no completo de orden <= 12
    y chi <= 6, imposible por Stiebitz 1987 y Pedersen 2012 / report jul. 2026).
  - Delta(F) <= 4 (Kawarabayashi–Pedersen–Toft 2010, Prop. 9: delta(G) >= 8).
  - alpha(G) = omega(F) >= 3 (Balogh–Kostochka–Prince–Stiebitz 2009), luego F contiene un
    triángulo => |E(F)| >= 13 (un árbol en 13 vértices tiene 12 aristas y es libre de triángulos).
  - |E(F)| <= floor(13 * 4 / 2) = 26.
  - F es K_5-libre (lema elemental no-join + F conexo de orden 13 > 5).
  - Sea Phi_4(H) = max(3q + 2t + m) sobre empaquetamientos vértice-disjuntos de K_4, K_3, K_2.
    Entonces chi(G) = 13 - Phi_4(F) = 7 <=> Phi_4(F) = 6,
    y doble-criticidad <=> Phi_4(F - {u,v}) = 6 para toda no-arista uv not in E(F).

Cubre simultáneamente alpha(G) = 3 (K_4-libre) y alpha(G) = 4 (con K_4) sobre los
68 530 816 grafos no isomorfos de `nauty-geng -c -D4 13 13:26`.
Guarda resultados exactos en erdos_628/resultados/ciclo6.json.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import pathlib
import shutil
import subprocess
import sys
import time

import numpy as np
from numba import njit

OUT_FILE = pathlib.Path(__file__).resolve().parent.parent / "resultados" / "ciclo6.json"


def find_geng_cmd() -> list[str]:
    """Detecta `nauty-geng` o `geng` nativamente; en Windows recurre a WSL si es necesario."""
    for exe in ("nauty-geng", "geng"):
        path = shutil.which(exe)
        if path:
            return [path]
    if sys.platform.startswith("win") and shutil.which("wsl"):
        for exe in ("nauty-geng", "geng"):
            chk = subprocess.run(["wsl", "which", exe], capture_output=True, text=True)
            if chk.returncode == 0:
                return ["wsl", exe]
    raise FileNotFoundError(
        "No se encontró 'nauty-geng' ni 'geng' en PATH (ni vía WSL en Windows). Instala nauty."
    )

N = 13
RECORD_LEN = 15  # 'L' + 13 data bytes (78 bits) + '\n'
CHUNK_GRAPHS = 65536
NUM_WORKERS = 12

# Precalcular tabla de (u, v) para los 78 bits de graph6 (n = 13)
_PAIR_U = np.zeros(78, dtype=np.int32)
_PAIR_V = np.zeros(78, dtype=np.int32)
_idx = 0
for _j in range(1, N):
    for _i in range(_j):
        _PAIR_U[_idx] = _i
        _PAIR_V[_idx] = _j
        _idx += 1


@njit(cache=True, nogil=True)
def ctz16(x: int) -> int:
    c = 0
    while (x & 1) == 0:
        x >>= 1
        c += 1
    return c


@njit(cache=True, nogil=True)
def has_triangle(adj: np.ndarray) -> bool:
    for u in range(13):
        au = int(adj[u])
        m = au & ~((1 << (u + 1)) - 1)
        while m:
            lsb = m & -m
            v = ctz16(lsb)
            m ^= lsb
            if au & int(adj[v]):
                return True
    return False


@njit(cache=True, nogil=True)
def has_k4(adj: np.ndarray) -> bool:
    for u in range(13):
        au = int(adj[u])
        m = au & ~((1 << (u + 1)) - 1)
        while m:
            lsb = m & -m
            v = ctz16(lsb)
            m ^= lsb
            c2 = au & int(adj[v]) & ~((1 << (v + 1)) - 1)
            m2 = c2
            while m2:
                l2 = m2 & -m2
                w = ctz16(l2)
                m2 ^= l2
                if c2 & int(adj[w]) & ~((1 << (w + 1)) - 1):
                    return True
    return False


@njit(cache=True, nogil=True)
def has_k5(adj: np.ndarray) -> bool:
    for u in range(13):
        au = int(adj[u])
        # Si deg(u) < 4 no puede estar en K_5
        # (con Delta <= 4, un K_5 tendría 5 vértices de grado 4 conectados entre sí => aislado)
        m = au & ~((1 << (u + 1)) - 1)
        while m:
            lsb = m & -m
            v = ctz16(lsb)
            m ^= lsb
            c2 = au & int(adj[v]) & ~((1 << (v + 1)) - 1)
            m2 = c2
            while m2:
                l2 = m2 & -m2
                w = ctz16(l2)
                m2 ^= l2
                c3 = c2 & int(adj[w]) & ~((1 << (w + 1)) - 1)
                m3 = c3
                while m3:
                    l3 = m3 & -m3
                    z = ctz16(l3)
                    m3 ^= l3
                    if c3 & int(adj[z]) & ~((1 << (z + 1)) - 1):
                        return True
    return False


@njit(cache=True, nogil=True)
def greedy_phi_lb(adj: np.ndarray) -> int:
    """
    Cota inferior exacta (100% sana) para Phi_4(F): encuentra un empaquetamiento válido
    vértice-disjunto de K_4 (+3), K_3 (+2) y K_2 (+1) de forma voraz.
    Si devuelve >= 7, entonces GARANTIZADAMENTE Phi_4(F) >= 7 (chi(G) <= 6).
    """
    rem = (1 << 13) - 1
    score = 0

    # 1. Empaquetar K_4 disjuntos (+3)
    for u in range(13):
        if ((rem >> u) & 1) == 0:
            continue
        au = int(adj[u]) & rem
        m = au & ~((1 << (u + 1)) - 1)
        found = False
        while m and not found:
            ul = m & -m
            v = ctz16(ul)
            m ^= ul
            c2 = au & int(adj[v]) & ~((1 << (v + 1)) - 1)
            m2 = c2
            while m2 and not found:
                wl = m2 & -m2
                w = ctz16(wl)
                m2 ^= wl
                c3 = c2 & int(adj[w]) & ~((1 << (w + 1)) - 1)
                if c3:
                    zl = c3 & -c3
                    rem ^= (1 << u) | ul | wl | zl
                    score += 3
                    if score >= 7:
                        return score
                    found = True

    # 2. Empaquetar K_3 disjuntos (+2)
    for u in range(13):
        if ((rem >> u) & 1) == 0:
            continue
        au = int(adj[u]) & rem
        m = au & ~((1 << (u + 1)) - 1)
        found = False
        while m and not found:
            ul = m & -m
            v = ctz16(ul)
            m ^= ul
            c2 = au & int(adj[v]) & ~((1 << (v + 1)) - 1)
            if c2:
                wl = c2 & -c2
                rem ^= (1 << u) | ul | wl
                score += 2
                if score >= 7:
                    return score
                found = True

    # 3. Empaquetar aristas K_2 disjuntas (+1)
    for u in range(13):
        if ((rem >> u) & 1) == 0:
            continue
        au = int(adj[u]) & rem
        if au:
            vl = au & -au
            rem ^= (1 << u) | vl
            score += 1
            if score >= 7:
                return score

    return score


@njit(cache=True, nogil=True)
def _dp_phi(mask: int, sub_adj: np.ndarray, memo: np.ndarray, allow_k4: bool) -> int:
    val = int(memo[mask])
    if val >= 0:
        return val

    lsb = mask & -mask
    v = ctz16(lsb)
    nbrs = int(sub_adj[v]) & mask
    if nbrs == 0:
        res = _dp_phi(mask ^ lsb, sub_adj, memo, allow_k4)
        memo[mask] = res
        return res

    best = _dp_phi(mask ^ lsb, sub_adj, memo, allow_k4)

    nm = nbrs
    while nm:
        ul = nm & -nm
        u = ctz16(ul)
        nm ^= ul
        cand = 1 + _dp_phi(mask ^ lsb ^ ul, sub_adj, memo, allow_k4)
        if cand > best:
            best = cand

        hi_u = ~((1 << (u + 1)) - 1)
        common_uv = nbrs & int(sub_adj[u]) & hi_u
        cm = common_uv
        while cm:
            wl = cm & -cm
            w = ctz16(wl)
            cm ^= wl
            cand2 = 2 + _dp_phi(mask ^ lsb ^ ul ^ wl, sub_adj, memo, allow_k4)
            if cand2 > best:
                best = cand2

            if allow_k4:
                hi_w = ~((1 << (w + 1)) - 1)
                common_uvw = common_uv & int(sub_adj[w]) & hi_w
                zm = common_uvw
                while zm:
                    zl = zm & -zm
                    zm ^= zl
                    cand3 = 3 + _dp_phi(mask ^ lsb ^ ul ^ wl ^ zl, sub_adj, memo, allow_k4)
                    if cand3 > best:
                        best = cand3

    memo[mask] = best
    return best


@njit(cache=True, nogil=True)
def compute_phi_exact(adj: np.ndarray, active_mask: int, allow_k4: bool, memo: np.ndarray) -> int:
    sub_adj = np.zeros(13, dtype=np.int32)
    rem = 0
    m = active_mask
    while m:
        lsb = m & -m
        v = ctz16(lsb)
        m ^= lsb
        a = int(adj[v]) & active_mask
        if a:
            sub_adj[v] = a
            rem |= lsb
    if rem == 0:
        return 0
    memo[:] = -1
    memo[0] = 0
    return _dp_phi(rem, sub_adj, memo, allow_k4)


@njit(cache=True, nogil=True)
def check_dc_exact(adj: np.ndarray, allow_k4: bool, memo: np.ndarray) -> bool:
    full = (1 << 13) - 1
    if compute_phi_exact(adj, full, allow_k4, memo) != 6:
        return False
    # Borrar 1 vértice
    for u in range(13):
        if compute_phi_exact(adj, full ^ (1 << u), allow_k4, memo) < 6:
            return False
    # Borrar toda no-arista uv (arista de G)
    for u in range(13):
        for v in range(u + 1, 13):
            if ((int(adj[u]) >> v) & 1) == 0:
                if compute_phi_exact(adj, full ^ (1 << u) ^ (1 << v), allow_k4, memo) < 6:
                    return False
    return True


@njit(cache=True, nogil=True)
def process_chunk(
    buf: np.ndarray,
    num_graphs: int,
    pair_u: np.ndarray,
    pair_v: np.ndarray,
    survivor_idx: np.ndarray,
) -> tuple[int, int, int, int, int, int]:
    """
    Procesa un lote de `num_graphs` líneas graph6 de 15 bytes.
    Devuelve: (bad_fmt, with_tri_k5free, alpha3_k4free, passed_greedy, phi6_exact, num_survivors).
    """
    adj = np.zeros(13, dtype=np.int32)
    memo = np.full(1 << 13, -1, dtype=np.int8)

    bad_fmt = 0
    with_tri_k5free = 0
    alpha3_k4free = 0
    passed_greedy = 0
    phi6_exact = 0
    num_surv = 0

    for g in range(num_graphs):
        base = g * 15
        if buf[base] != 76 or buf[base + 14] != 10:
            bad_fmt += 1
            continue

        # Decodificar 78 bits en adj[0..12]
        for i in range(13):
            adj[i] = 0
        bit_idx = 0
        for b in range(1, 14):
            val = int(buf[base + b]) - 63
            for shift in range(5, -1, -1):
                if (val >> shift) & 1:
                    u = pair_u[bit_idx]
                    v = pair_v[bit_idx]
                    adj[u] |= 1 << v
                    adj[v] |= 1 << u
                bit_idx += 1

        # 1. Debe tener triángulo (alpha(G) >= 3)
        if not has_triangle(adj):
            continue

        # 2. Debe ser K_5-libre (para n=13 conexo con Delta<=4, K_5 es imposible, pero verificamos)
        if has_k5(adj):
            continue
        with_tri_k5free += 1

        k4 = has_k4(adj)
        if not k4:
            alpha3_k4free += 1

        # 3. Rechazo rápido exacto por cota inferior voraz: si greedy_phi >= 7 => chi(G) <= 6
        if greedy_phi_lb(adj) >= 7:
            continue
        passed_greedy += 1

        # 4. DP exacto Phi_4(F) == 6
        full = (1 << 13) - 1
        if compute_phi_exact(adj, full, k4, memo) != 6:
            continue
        phi6_exact += 1

        # 5. Doble-criticidad exacta: Phi(F - {u,v}) == 6 para toda no-arista uv
        if check_dc_exact(adj, k4, memo):
            if num_surv < len(survivor_idx):
                survivor_idx[num_surv] = g
            num_surv += 1

    return bad_fmt, with_tri_k5free, alpha3_k4free, passed_greedy, phi6_exact, num_surv


def run_worker(geng_cmd: list[str], res: int, mod: int, deadline: float) -> dict:
    cmd = geng_cmd + ["-q", "-c", "-D4", "13", "13:26", f"{res}/{mod}"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None

    total = 0
    bad_fmt = 0
    with_tri = 0
    alpha3 = 0
    passed_greedy = 0
    phi6 = 0
    survivors: list[str] = []
    timed_out = False

    surv_idx = np.zeros(1024, dtype=np.int32)
    chunk_bytes = CHUNK_GRAPHS * RECORD_LEN
    leftover = b""

    try:
        while True:
            if time.time() > deadline:
                timed_out = True
                proc.terminate()
                break
            data = proc.stdout.read(chunk_bytes)
            if not data:
                break
            if leftover:
                data = leftover + data
                leftover = b""
            n_complete = len(data) // RECORD_LEN
            rem_bytes = len(data) - n_complete * RECORD_LEN
            if rem_bytes:
                leftover = data[n_complete * RECORD_LEN :]
            if n_complete == 0:
                continue

            arr = np.frombuffer(data, dtype=np.uint8, count=n_complete * RECORD_LEN)
            bf, wt, a3, pg, p6, ns = process_chunk(arr, n_complete, _PAIR_U, _PAIR_V, surv_idx)
            total += n_complete
            bad_fmt += bf
            with_tri += wt
            alpha3 += a3
            passed_greedy += pg
            phi6 += p6
            for k in range(min(ns, len(surv_idx))):
                idx = int(surv_idx[k])
                g6 = data[idx * RECORD_LEN : (idx + 1) * RECORD_LEN - 1].decode("ascii")
                survivors.append(g6)
    finally:
        proc.stdout.close()
        stderr_txt = proc.stderr.read().decode("utf-8", errors="replace").strip() if proc.stderr else ""
        if proc.stderr:
            proc.stderr.close()
        rc = proc.wait()

    return {
        "worker": f"{res}/{mod}",
        "total": total,
        "bad_fmt": bad_fmt,
        "leftover_bytes": len(leftover),
        "with_tri_k5free": with_tri,
        "alpha3_k4free": alpha3,
        "passed_greedy": passed_greedy,
        "phi6_exact": phi6,
        "survivors": survivors,
        "timed_out": timed_out,
        "returncode": rc,
        "stderr": stderr_txt,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=165.0, help="Tiempo máximo en segundos (ej. 900 en terminal)")
    ap.add_argument("--workers", type=int, default=NUM_WORKERS, help="Número de workers en paralelo")
    args = ap.parse_args()

    t0 = time.time()
    budget = args.budget
    num_workers = args.workers
    deadline = t0 + budget

    geng_cmd = find_geng_cmd()
    # Calentar Numba antes de lanzar hilos
    dummy = np.frombuffer(b"L??????_F_X_?{\n", dtype=np.uint8)
    sidx = np.zeros(8, dtype=np.int32)
    _ = process_chunk(dummy, 1, _PAIR_U, _PAIR_V, sidx)
    print(
        f"Numba compilado en {round(time.time() - t0, 2)}s. "
        f"Generador: {' '.join(geng_cmd)}. Lanzando {num_workers} workers (budget={budget}s)...",
        flush=True,
    )

    worker_results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as ex:
        futs = [ex.submit(run_worker, geng_cmd, i, num_workers, deadline) for i in range(num_workers)]
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            worker_results.append(r)
            print(
                f"  worker {r['worker']}: total={r['total']} phi6={r['phi6_exact']} "
                f"surv={len(r['survivors'])} rc={r['returncode']} to={r['timed_out']}",
                flush=True,
            )

    worker_results.sort(key=lambda x: int(x["worker"].split("/")[0]))
    agg = {
        "target": "n=13, k=7 (ALL alpha in {3, 4}, complete geng -c -D4 13 13:26)",
        "num_workers": num_workers,
        "total_graphs": sum(r["total"] for r in worker_results),
        "bad_fmt": sum(r["bad_fmt"] for r in worker_results),
        "leftover_bytes": sum(r["leftover_bytes"] for r in worker_results),
        "with_tri_k5free": sum(r["with_tri_k5free"] for r in worker_results),
        "alpha3_k4free": sum(r["alpha3_k4free"] for r in worker_results),
        "passed_greedy": sum(r["passed_greedy"] for r in worker_results),
        "phi6_exact": sum(r["phi6_exact"] for r in worker_results),
        "survivors": [s for r in worker_results for s in r["survivors"]],
        "any_timeout": any(r["timed_out"] for r in worker_results),
        "all_rc_zero": all(r["returncode"] == 0 for r in worker_results),
        "secs": round(time.time() - t0, 2),
        "workers": worker_results,
    }
    agg["status"] = (
        "TIMEOUT" if agg["any_timeout"]
        else ("ERROR" if (not agg["all_rc_zero"] or agg["bad_fmt"] > 0 or agg["leftover_bytes"] > 0)
              else ("SURVIVOR" if agg["survivors"] else "UNSAT"))
    )

    OUT_FILE.write_text(json.dumps(agg, indent=1), encoding="utf-8")
    print(
        f"\n=== RESULTADO FINAL (n=13, k=7) ===\n"
        f"  status={agg['status']} secs={agg['secs']}s\n"
        f"  total_graphs={agg['total_graphs']} (esperado 68530816)\n"
        f"  with_tri_k5free={agg['with_tri_k5free']} alpha3_k4free={agg['alpha3_k4free']}\n"
        f"  passed_greedy={agg['passed_greedy']} phi6_exact={agg['phi6_exact']}\n"
        f"  survivors={len(agg['survivors'])}\n"
        f"Guardado en {OUT_FILE}",
        flush=True,
    )


if __name__ == "__main__":
    main()
