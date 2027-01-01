# Erdős #628 — Cierre abierto y reproducible de grafos doblemente críticos de orden 13 con $\chi = 7$

> **Alcance:** Resultado parcial computacional para el caso finito $n = 13, k = 7$ — par $(2, 6)$ de la **Conjetura de Erdős–Lovász–Tihany** ([erdosproblems.com/628](https://erdosproblems.com/628)). No resuelve la conjetura general ni el orden $n \ge 14$ para $k = 7$. El caso $(13, 7)$ fue reportado previamente en `erdosproblemaday.com/submission/ffmdvt` (nov. 2026) sin código publicado y sin reejecución del orden 13 por el sitio; este repositorio aporta una **verificación abierta, independiente y reproducible en ~5 minutos** en una CPU de escritorio, auditada mediante un segundo programa independiente.

## 1. Teorema certificado (condicional solo a entradas arbitradas)

**Teorema.** *No existe ningún grafo conexo, no completo, doblemente crítico y $7$-cromático de orden $n = 13$. Equivalentemente, todo grafo $7$-cromático $K_7$-libre de orden $13$ es $(2, 6)$-particionable (contiene una arista $uv$ tal que $\chi(G - \{u, v\}) \ge 6$).*

### Reducción exacta al complemento $F = \overline{G}$
Sea $G$ un grafo conexo, no completo, doblemente crítico con $\chi(G) = 7$ y $|V(G)| = 13$, y sea $F = \overline{G}$.
1. **$F$ es conexo:** Si $F$ fuera disconexo, entonces $G = G_1 + G_2$ sería un *join* de dos grafos no vacíos con $\chi(G_1) + \chi(G_2) = 7$; por doble-criticidad de $G$, ambos factores $G_1, G_2$ son doblemente críticos y al menos uno es no completo con $\chi \le 6$ y $|V| \le 12$, lo cual es imposible por Stiebitz (*Combinatorica* 7, 1987, $k \le 5$) y Pedersen (2012) / `erdosproblemaday.com/report/628` ($n \le 12$ completo).
2. **$\Delta(F) \le 4$:** Por Kawarabayashi–Pedersen–Toft (*EJC* 2010, Prop. 9 / 3.9), todo grafo doblemente crítico no completo con $k \ge 6$ cumple $\delta(G) \ge k + 1 = 8$, luego $\Delta(F) \le 12 - 8 = 4$.
3. **$\omega(F) = \alpha(G) \in \{3, 4\}$:** Por Balogh–Kostochka–Prince–Stiebitz (*Discrete Mathematics* 309, 2009), $\alpha(G) \ge 3$, luego $F$ contiene al menos un triángulo. Como $F$ es conexo de orden $13 > 5$ y $\Delta(F) \le 4$, $F$ es necesariamente $K_5$-libre ($\omega(F) \le 4$).
4. **Rango exacto de aristas $13 \le |E(F)| \le 26$:** Todo grafo conexo en 13 vértices con $\le 12$ aristas es un árbol (sin triángulos), luego $|E(F)| \ge 13$; y $\Delta(F) \le 4$ implica $|E(F)| \le \lfloor 13 \cdot 4 / 2 \rfloor = 26$.
5. **Caracterización exacta vía $\Phi_4$:** Para todo grafo $K_5$-libre $H$, sea
   $$\Phi_4(H) = \max \{3q + 2t + m : H \text{ contiene } q\ K_4,\ t\ K_3 \text{ y } m\ K_2 \text{ vértice-disjuntos}\}.$$
   Entonces $\chi(\overline{H}) = \theta(H) = |V(H)| - \Phi_4(H)$. En particular:
   - $\chi(G) = 7 \iff \Phi_4(F) = 6$,
   - $G$ es doblemente crítico $\iff \Phi_4(F - \{u, v\}) = 6$ para toda no-arista $uv \notin E(F)$.

## 2. Resultado computacional exhaustivo (`scripts/experimento_c6.py`)

Barrido completo de los **68 530 816** grafos no isomorfos generados por `nauty-geng -q -c -D4 13 13:26` (14 *workers* en paralelo, streaming directo a Numba JIT):

| Métrica | Valor exacto |
| --- | ---: |
| Universo generado (`nauty-geng -c -D4 13 13:26`) | **68 530 816** |
| Errores de formato / bytes sobrantes / timeouts | `0` / `0` / `False` |
| Grafos con triángulo y $K_5$-libres ($\alpha(G) \in \{3, 4\}$) | 65 872 289 |
| — de ellos $K_4$-libres ($\alpha(G) = 3$) | 64 388 616 |
| — de ellos con $K_4$ ($\alpha(G) = 4$) | 1 483 673 |
| Superan cota inferior voraz ($\Phi_{\text{voraz}} \le 6$) | 23 836 652 |
| Cumplen exactamente $\Phi_4(F) = 6$ ($\chi(G) = 7$) | **6 745 115** |
| **Supervivientes doblemente críticos** | **0 (`UNSAT`)** |
| Tiempo total (14 *workers*, CPU 16 hilos) | **297.93 s** |

## 3. Verificación independiente (`scripts/verificador.py`, `ALL_PASS`)

Sin compartir código ni lógica de coloración con `experimento_c6.py` (decodificador `networkx.from_graph6_bytes` + oráculo exacto de colorabilidad SAT `Cadical153` directamente sobre $G = \overline{F}$):
1. **Controles positivos/negativos:** $K_7$ detectado como doblemente crítico; $K_7 - e$ tiene $\chi = 6$; $F = C_5 \sqcup C_5 \sqcup K_3$ ($n=13$) confirma $\chi_{\text{SAT}}(G) = 7 = 13 - \Phi_4(F)$ y arista testigo $(2, 6)$-split `[0, 2]`; grafo conexo de orden 13 con $K_4$ y $\Delta(F) \le 4$ valida la rama `allow_k4=True` ($\chi_{\text{SAT}} = 6 = 13 - \Phi_4$).
2. **Validación cruzada bit a bit:** 900 grafos muestreados en $e \in \{13, 15, 18, 21, 24, 26\}$ (155 con `greedy_lb >= 7` y 249 con $\chi = 7$ y arista testigo explícita) → **0 discrepancias**.
3. **Cobertura de bordes e integridad:** `e <= 12` genera exactamente 802 árboles y **0** triángulos; `e >= 27` es imposible/vacío en `nauty-geng`; `resultados/ciclo6.json` suma exactamente `68 530 816` entre los 14 *workers* `0/14..13/14`.
4. **Reproducción exhaustiva independiente de $(n=12, k=7)$:** `nauty-geng -c -D3 12 12:18` (19 295 grafos, 12 021 con triángulo, 448 con $\chi(G) = 7$) → **0** supervivientes DC.

## 4. Estructura y reproducción

```text
.
├── README.md
├── requirements.txt
├── scripts/
│   ├── experimento_c6.py   # Barrido exhaustivo paralelo (nauty-geng + Numba)
│   └── verificador.py      # Auditoría independiente (networkx + SAT Cadical153)
└── resultados/
    ├── ciclo6.json         # Certificado completo del barrido (68 530 816 grafos)
    └── verificacion_c6.json # Reporte completo de auditoría (ALL_PASS)
```

Ambos scripts detectan automáticamente `nauty-geng` o `geng` en `PATH` (nativo en Linux/macOS) y recurren a `wsl nauty-geng` / `wsl geng` únicamente en Windows.

### Linux / macOS
```bash
# Instalar nauty (Debian/Ubuntu: sudo apt install nauty | macOS: brew install nauty)
python3 -m pip install -r requirements.txt
python3 -u scripts/experimento_c6.py --budget 900 --workers 14
python3 -u scripts/verificador.py
```

### Windows (PowerShell, con `nauty` instalado en WSL o en `PATH`)
```powershell
python -m pip install -r requirements.txt
python -u scripts/experimento_c6.py --budget 900 --workers 14
python -u scripts/verificador.py
```

## 5. Límites y frontera de confianza
- **Dependencias teóricas:** KPT (2010, Prop. 9), Balogh–Kostochka–Prince–Stiebitz (*Discrete Mathematics* 309, 2009), Stiebitz (1987) y cierre de $n \le 12$ (Pedersen 2012 / `erdosproblemaday.com/report/628`).
- **Dependencia de software:** `nauty-geng` / `geng` para enumeración canónica no isomorfa.
- **No implica:** $(4, 4)$-particionabilidad para todos los grafos de orden 13 (la cota $\delta \ge 8$ aplica solo al caso doblemente crítico $a = 2$), ni el cierre de $n \ge 14$ para $k = 7$.

## 6. Herramientas utilizadas
El código de enumeración (`experimento_c6.py`) y el verificador independiente (`verificador.py`) fueron generados y auditados con asistencia de **Gemini** (Google DeepMind). El autor supervisó el diseño y las reducciones matemáticas, ejecutó el barrido exhaustivo completo en local y revisó los resultados y la verificación independiente.

## 7. Hashes SHA-256

- `FDC18EF1381D0D1622690EFF53771CB6F5AE125FFC2CCB13974FAD76353BDAA8` `scripts/experimento_c6.py`
- `7C0CFC5CF4E8E7446DC531633F2718921AA8A1654E7BD16996042D7EDB03846D` `scripts/verificador.py`
- `459DB06B29E77043B3697E582526C47529C656585B5FA66716F10A2EEAF53B86` `resultados/ciclo6.json`
- `F27B28FFAD42CD8870F5A8A1BBE402EC38573E3B1F9159DE570524727A65B09A` `resultados/verificacion_c6.json`
