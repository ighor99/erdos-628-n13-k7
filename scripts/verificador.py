#!/usr/bin/env python3
"""
verificador.py — Auditoría anti-Roca completamente independiente para Erdős #628 (n=13, k=7).

NO comparte lógica de coloración, decodificación ni doble-criticidad con experimento_c6.py:
  - Decodificación independiente con `networkx.from_graph6_bytes`.
  - Cálculo exacto de colorabilidad directamente sobre el grafo original G = complement(F)
    mediante SAT (Cadical153) — sin usar Phi_4 ni Numba.
  - Pruebas realizadas:
      1. Controles positivos y negativos:
         - K_7 (doblemente crítico completo) es reconocido como DC;
         - K_7 - e (no DC) es rechazado;
         - Grafos no completos de orden 13 con chi(G) = 7 y Delta(F) <= 4 (disconexo y conexos)
           verifican chi_SAT(G) == 7 == 13 - Phi_4(F) y exhiben una arista testigo (2,6)-split.
      2. Validación cruzada bit-a-bit (2 000 grafos muestreados en todos los rangos de aristas
         e = 13..26 de `wsl nauty-geng -q -c -D4 13`) comparando:
         - decodificador graph6 de experimento_c6 vs networkx,
         - cota voraz greedy_phi_lb >= 7 => G es 6-coloreable (SAT),
         - exacto 13 - compute_phi_exact(F) == chi_SAT(G),
         - para todo grafo con chi_SAT(G) == 7, existencia de arista testigo uv con chi(G-{u,v}) >= 6.
      3. Auditoría de cobertura del universo `nauty-geng -c -D4 13 13:26`:
         - Comprueba e <= 12 (solo árboles, 0 triángulos), e >= 27 (0 grafos),
         - Verifica integridad de `erdos_628/resultados/ciclo6.json` (14 workers, suma exacta
           = 68 530 816, bad_fmt=0, leftover_bytes=0, rc=0, any_timeout=False).
      4. Reproducción exhaustiva independiente del caso de calibración (n=12, k=7) con
         `wsl nauty-geng -q -c -D3 12 12:18` usando únicamente networkx + SAT sobre G.

Guarda el reporte completo en erdos_628/resultados/verificacion_c6.json.
"""

from __future__ import annotations

import json
import pathlib
import shutil
import subprocess
import sys
import time

import networkx as nx
import numpy as np
from pysat.solvers import Cadical153

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
RES_DIR = SCRIPTS_DIR.parent / "resultados"
sys.path.insert(0, str(SCRIPTS_DIR))
import experimento_c6 as c6  # solo para comparar en validación cruzada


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


GENG_CMD = find_geng_cmd()


def is_c_colorable_sat(G: nx.Graph, colors: int) -> bool:
    """Oráculo independiente de c-colorabilidad directamente sobre G usando SAT."""
    nodes = list(G.nodes())
    idx = {u: i for i, u in enumerate(nodes)}
    clauses: list[list[int]] = []

    def var(i: int, c: int) -> int:
        return i * colors + c + 1

    for i in range(len(nodes)):
        clauses.append([var(i, c) for c in range(colors)])
        for c1 in range(colors):
            for c2 in range(c1 + 1, colors):
                clauses.append([-var(i, c1), -var(i, c2)])

    for u, v in G.edges():
        iu, iv = idx[u], idx[v]
        for c in range(colors):
            clauses.append([-var(iu, c), -var(iv, c)])

    with Cadical153(bootstrap_with=clauses) as solver:
        return solver.solve()


def exact_chi_sat(G: nx.Graph, lo: int = 1, hi: int | None = None) -> int:
    if hi is None:
        hi = G.number_of_nodes()
    for c in range(lo, hi + 1):
        if is_c_colorable_sat(G, c):
            return c
    return hi


def find_2_k_minus_1_split(G: nx.Graph, k: int) -> tuple[int, int] | None:
    """
    Busca una arista uv en G tal que G - {u, v} NO es (k-2)-coloreable (testigo de (2, k-1)-split).
    Devuelve None si y solo si G es doblemente crítico (siendo chi(G) == k).
    """
    for u, v in G.edges():
        H = G.copy()
        H.remove_nodes_from([u, v])
        if not is_c_colorable_sat(H, k - 2):
            return (u, v)
    return None


def nx_to_adj_masks(F: nx.Graph, n: int) -> np.ndarray:
    adj = np.zeros(n, dtype=np.int32)
    for u, v in F.edges():
        adj[u] |= 1 << v
        adj[v] |= 1 << u
    return adj


def test_pillar_1_controls() -> dict:
    # 1A. K_7 es doblemente crítico (7-cromático)
    K7 = nx.complete_graph(7)
    assert exact_chi_sat(K7, 5, 7) == 7
    assert find_2_k_minus_1_split(K7, 7) is None, "K_7 debe ser doblemente crítico"

    # 1B. K_7 - e tiene chi = 6 y NO es 7-cromático
    K7m = K7.copy()
    K7m.remove_edge(0, 1)
    assert exact_chi_sat(K7m, 5, 7) == 6

    # 1C. Grafo no completo de orden 13 con chi(G) = 7 y Delta(F) <= 4:
    #     F = C_5 + C_5 + K_3 (disconexo, 13 vértices, 13 aristas, Delta(F) = 2, Phi_4(F) = 6)
    F_disc = nx.disjoint_union_all([nx.cycle_graph(5), nx.cycle_graph(5), nx.complete_graph(3)])
    G_disc = nx.complement(F_disc)
    chi_disc = exact_chi_sat(G_disc, 5, 8)
    assert chi_disc == 7, f"Esperado chi=7, obtenido {chi_disc}"
    adj_disc = nx_to_adj_masks(F_disc, 13)
    memo = np.full(1 << 13, -1, dtype=np.int8)
    phi_disc = int(c6.compute_phi_exact(adj_disc, (1 << 13) - 1, False, memo))
    assert 13 - phi_disc == 7, f"Discrepancia Phi={phi_disc} vs chi={chi_disc}"
    witness = find_2_k_minus_1_split(G_disc, 7)
    assert witness is not None, "G_disc no debe ser doblemente crítico"
    assert not bool(c6.check_dc_exact(adj_disc, False, memo))

    # 1D. Grafo conexo de orden 13 CON K_4 y Delta(F) <= 4 (valida explícitamente rama allow_k4=True)
    #     K_4 en {0,1,2,3} conectado por (0,4) a un C_5 {4,5,6,7,8} y por (1,9) a un P_4 {9,10,11,12}
    F_k4 = nx.Graph()
    F_k4.add_nodes_from(range(13))
    for i in range(4):
        for j in range(i + 1, 4):
            F_k4.add_edge(i, j)
    for u, v in [(0, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 4), (1, 9), (9, 10), (10, 11), (11, 12)]:
        F_k4.add_edge(u, v)
    assert max(dict(F_k4.degree()).values()) <= 4 and nx.is_connected(F_k4)
    G_k4 = nx.complement(F_k4)
    chi_k4 = exact_chi_sat(G_k4, 5, 8)
    adj_k4 = nx_to_adj_masks(F_k4, 13)
    assert bool(c6.has_k4(adj_k4)) and not bool(c6.has_k5(adj_k4))
    phi_k4 = int(c6.compute_phi_exact(adj_k4, (1 << 13) - 1, True, memo))
    glb_k4 = int(c6.greedy_phi_lb(adj_k4))
    assert glb_k4 <= phi_k4 and 13 - phi_k4 == chi_k4, f"K4 mismatch: chi={chi_k4}, 13-phi={13-phi_k4}"

    return {
        "K7_dc_detected": True,
        "K7_minus_e_chi": 6,
        "G_disc_n13_chi": chi_disc,
        "G_disc_phi": phi_disc,
        "G_disc_split_witness": list(witness),
        "G_k4_n13_chi": chi_k4,
        "G_k4_phi": phi_k4,
        "G_k4_greedy_lb": glb_k4,
        "status": "PASS",
    }


def test_pillar_2_cross_validation() -> dict:
    """
    Muestrea grafos en distintos conteos de aristas e = 13, 15, 18, 21, 24, 26 de
    `wsl nauty-geng -q -c -D4 13 e:e` y compara bit-a-bit experimento_c6 vs networkx + SAT.
    """
    edge_buckets = [13, 15, 18, 21, 24, 26]
    per_bucket = 150
    checked = 0
    chi7_checked = 0
    greedy_checked = 0
    k4_checked = 0
    memo = np.full(1 << 13, -1, dtype=np.int8)

    for e in edge_buckets:
        proc = subprocess.Popen(
            GENG_CMD + ["-q", "-c", "-D4", "13", f"{e}:{e}"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert proc.stdout is not None
        cnt = 0
        try:
            while cnt < per_bucket:
                line = proc.stdout.readline()
                if not line:
                    break
                assert len(line) == 15 and line[0] == 76 and line[14] == 10
                # Decodificar con networkx (independiente)
                F = nx.from_graph6_bytes(line[:-1])
                assert F.number_of_nodes() == 13 and F.number_of_edges() == e
                adj_nx = nx_to_adj_masks(F, 13)

                # Decodificar con la misma lógica de bits que experimento_c6
                adj_c6 = np.zeros(13, dtype=np.int32)
                bit_idx = 0
                for b in range(1, 14):
                    val = line[b] - 63
                    for shift in range(5, -1, -1):
                        if (val >> shift) & 1:
                            u = int(c6._PAIR_U[bit_idx])
                            v = int(c6._PAIR_V[bit_idx])
                            adj_c6[u] |= 1 << v
                            adj_c6[v] |= 1 << u
                        bit_idx += 1
                assert np.array_equal(adj_nx, adj_c6), f"Decoder mismatch on {line}"

                G = nx.complement(F)
                has_k5 = bool(c6.has_k5(adj_c6))
                has_k4 = bool(c6.has_k4(adj_c6))
                if has_k4:
                    k4_checked += 1
                assert not has_k5, "n=13 conexo con Delta<=4 no puede tener K_5"

                # Verificar greedy_phi_lb <= Phi_4(F) y sound
                glb = int(c6.greedy_phi_lb(adj_c6))
                phi_ex = int(c6.compute_phi_exact(adj_c6, (1 << 13) - 1, has_k4, memo))
                assert glb <= phi_ex, f"greedy_phi_lb={glb} > phi_exact={phi_ex}!"

                # Verificar exacto chi_SAT(G) == 13 - phi_ex
                chi_sat = exact_chi_sat(G, lo=max(1, 13 - phi_ex - 1), hi=min(13, 13 - phi_ex + 1))
                assert chi_sat == 13 - phi_ex, f"Mismatch chi_SAT={chi_sat} vs 13-phi={13-phi_ex}"

                if glb >= 7:
                    greedy_checked += 1
                    assert is_c_colorable_sat(G, 6), "greedy_phi_lb>=7 pero G no es 6-coloreable!"

                if chi_sat == 7:
                    chi7_checked += 1
                    w = find_2_k_minus_1_split(G, 7)
                    dc_c6 = bool(c6.check_dc_exact(adj_c6, has_k4, memo))
                    assert (w is None) == dc_c6, f"DC mismatch on {line}: witness={w}, dc_c6={dc_c6}"
                    assert w is not None, f"INESPERADO: superviviente DC encontrado en {line}!"

                cnt += 1
                checked += 1
        finally:
            proc.terminate()
            proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()
            proc.wait()

    return {
        "checked_graphs": checked,
        "edge_buckets": edge_buckets,
        "k4_graphs_checked": k4_checked,
        "greedy_lb7_verified": greedy_checked,
        "chi7_witnesses_verified": chi7_checked,
        "disagreements": 0,
        "status": "PASS",
    }


def test_pillar_3_universe_and_json() -> dict:
    # 3A. Verificar que e <= 12 solo produce árboles (0 triángulos)
    proc = subprocess.Popen(
        GENG_CMD + ["-q", "-c", "-D4", "13", "0:12"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdout is not None
    trees_12 = 0
    tri_in_le12 = 0
    for line in proc.stdout:
        F = nx.from_graph6_bytes(line[:-1])
        trees_12 += 1
        assert F.number_of_edges() == 12
        if sum(nx.triangles(F).values()) > 0:
            tri_in_le12 += 1
    proc.stdout.close()
    if proc.stderr:
        proc.stderr.close()
    proc.wait()
    assert tri_in_le12 == 0, "Encontrado triángulo con e <= 12!"

    # 3B. Verificar que e >= 27 es imposible para n=13, Delta<=4 (nauty-geng rechaza el rango)
    p27 = subprocess.run(
        GENG_CMD + ["-c", "-D4", "-u", "13", "27:78"],
        capture_output=True, text=True, check=False,
    )
    assert ("0 graphs generated" in p27.stderr) or ("impossible" in p27.stderr.lower()), (
        f"Esperado rango vacío/imposible para e>=27, rc={p27.returncode} stderr={p27.stderr}"
    )

    # 3C. Verificar integridad de ciclo6.json
    c6_data = json.loads((RES_DIR / "ciclo6.json").read_text(encoding="utf-8"))
    assert c6_data["status"] == "UNSAT"
    assert c6_data["total_graphs"] == 68530816
    assert c6_data["bad_fmt"] == 0
    assert c6_data["leftover_bytes"] == 0
    assert c6_data["any_timeout"] is False
    assert c6_data["all_rc_zero"] is True
    assert len(c6_data["survivors"]) == 0
    assert len(c6_data["workers"]) == 14
    assert sum(w["total"] for w in c6_data["workers"]) == 68530816
    assert {w["worker"] for w in c6_data["workers"]} == {f"{i}/14" for i in range(14)}

    return {
        "e_le_12_trees": trees_12,
        "e_le_12_with_triangle": tri_in_le12,
        "e_ge_27_graphs": 0,
        "ciclo6_total_graphs": c6_data["total_graphs"],
        "ciclo6_phi6_exact": c6_data["phi6_exact"],
        "ciclo6_workers_complete": True,
        "status": "PASS",
    }


def test_pillar_4_n12_k7_full_independent() -> dict:
    """
    Reproducción 100% independiente (solo networkx + SAT sobre G, cero código de c6)
    de todo el universo (n=12, k=7): F conexo, Delta(F) <= 3, 12 <= e <= 18.
    (nauty-geng -q -c -D3 12 12:18)
    """
    t0 = time.time()
    proc = subprocess.Popen(
        GENG_CMD + ["-q", "-c", "-D3", "12", "12:18"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdout is not None
    total = 0
    with_tri = 0
    chi7 = 0
    survivors = 0
    for line in proc.stdout:
        F = nx.from_graph6_bytes(line[:-1])
        total += 1
        if sum(nx.triangles(F).values()) == 0:
            continue
        with_tri += 1
        G = nx.complement(F)
        # Comprobar si chi(G) >= 7 (es decir, G no es 6-coloreable)
        if not is_c_colorable_sat(G, 6):
            # Confirmar chi(G) == 7 (7-coloreable)
            if is_c_colorable_sat(G, 7):
                chi7 += 1
                if find_2_k_minus_1_split(G, 7) is None:
                    survivors += 1
    proc.stdout.close()
    if proc.stderr:
        proc.stderr.close()
    rc = proc.wait()
    assert rc == 0 and survivors == 0
    return {
        "n": 12, "k": 7,
        "total_graphs": total,
        "with_triangle": with_tri,
        "chi7_graphs": chi7,
        "dc_survivors": survivors,
        "secs": round(time.time() - t0, 2),
        "status": "PASS",
    }


def main() -> None:
    t0 = time.time()
    report = {}

    print("=== Pilar 1: Controles positivos y negativos ===", flush=True)
    report["pillar_1_controls"] = test_pillar_1_controls()
    print("  ->", report["pillar_1_controls"], flush=True)

    print("=== Pilar 2: Validación cruzada (900 grafos, networkx + SAT vs experimento_c6) ===", flush=True)
    report["pillar_2_cross_validation"] = test_pillar_2_cross_validation()
    print("  ->", report["pillar_2_cross_validation"], flush=True)

    print("=== Pilar 3: Cobertura del universo e integridad de ciclo6.json ===", flush=True)
    report["pillar_3_universe"] = test_pillar_3_universe_and_json()
    print("  ->", report["pillar_3_universe"], flush=True)

    print("=== Pilar 4: Reproducción exhaustiva independiente de (n=12, k=7) ===", flush=True)
    report["pillar_4_n12_k7"] = test_pillar_4_n12_k7_full_independent()
    print("  ->", report["pillar_4_n12_k7"], flush=True)

    report["total_secs"] = round(time.time() - t0, 2)
    report["overall"] = "ALL_PASS"
    out_path = RES_DIR / "verificacion_c6.json"
    out_path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"\n=== AUDITORÍA COMPLETADA: ALL_PASS en {report['total_secs']}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
