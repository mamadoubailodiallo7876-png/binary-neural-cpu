# Rapport Physique Silicium 3/4 — Crossbar 1T1R HfO₂ ReRAM + CMOS SkyWater 130nm

Ce rapport documente la modélisation analogique (sans aucun fichier Verilog `.v`) du cœur **RV32IMA 100 % Neuronal INT8 sans multiplication** (`neural_silicon/`).

## 1. Hypothèses Physiques
- **Technologie** : SkyWater 130nm CMOS + intégration BEOL memristors 1T1R HfO₂
- **Encodage différentiel** : $G_{\text{off}} = 10\,\mu\text{S}$ (`100 kΩ`), $\Delta G = 10\,\mu\text{S}/\text{LSB}$
- **Tension de lecture** : $V_{\text{read}} = 0.20\,\text{V}$ ($I_{\text{LSB}} = 2.0\,\mu\text{A}$)
- **Chute résistive (IR drop)** : $R_{\text{wire}} = 0.15\,\Omega/\text{cellule}$
- **Bruit thermique Johnson-Nyquist** : $T = 300\,\text{K}$ (27 °C) et $358\,\text{K}$ (85 °C), bande passante `500 MHz`

## 2. Exactitude Analogique (Loi d'Ohm / KCL)
- `FA_I8`, `BW_I8`, `MX_I8`, `DFF_I8`, `BR_I8` : **100 % exact** en nominal (tables exhaustives).
- `DEC_I8` (16 sous-cellules `12 -> H_k -> 1`) : **4096/4096 nominal**, **4096/4096 @ 300 K**, **4096/4096 @ 358 K**.

## 3. Rendement Fonderie Monte-Carlo (`N = 200` puces / σ)
> *Note honnête :* `FA_I8`, `BW_I8`, `MX_I8`, `DFF_I8`, `BR_I8` sont testés de façon exhaustive à chaque puce ; `DEC_I8` est vérifié sur 114 vecteurs critiques RV32IMA+Zicsr/frontières par puce (et sur 4096/4096 en nominal/bruit thermique).

| $\sigma_G / G$ | `FA_I8` | `BW_I8` | `MX_I8` | `DFF_I8` | `BR_I8` | `DEC_I8` |
|---|---|---|---|---|---|---|
| 1.0 % | 98.5 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 99.5 % |
| 2.0 % | 87.5 % | 100.0 % | 100.0 % | 100.0 % | 99.5 % | 68.5 % |
| 3.0 % | 69.5 % | 99.0 % | 99.5 % | 96.5 % | 99.0 % | 27.5 % |
| 5.0 % | 36.5 % | 93.0 % | 89.5 % | 83.5 % | 79.5 % | 0.5 % |
| 8.0 % | 9.5 % | 65.5 % | 72.0 % | 69.5 % | 36.5 % | 0.0 % |

## 4. Estimation PPA Honnête (1 cœur RV32IMA neuronal complet @ 130nm)
| Paramètre | Valeur estimée |
|---|---|
| Cellules ReRAM 1T1R | `46,770` |
| Transistors CMOS (incluant ~18k bus/CSR/CLINT/UART) | `210,834` |
| Surface totale die (marge padring +25 %) | `0.846 mm²` |
| Chemin critique (retenue 32 bits `FA_I8`) | `64.0 ns` |
| Fréquence d'horloge physique réaliste | `15.62 MHz` |
| Énergie typique par instruction | `15.62 pJ/op` |
| Puissance active estimée | `0.24 mW` |

## 5. Artefacts générés
- Netlist SPICE analogique : `neural_silicon/neural_core_reram_130nm.sp`
- Floorplan du die + courbe yield : `neural_silicon/neural_silicon_3_4_die.png`

> **Distinction 3/4 vs 4/4** : ce modèle apporte la validation analogique (KCL, IR drop, bruit thermique, dispersion Monte-Carlo, netlist SPICE et PPA réaliste), mais le palier **4/4** resterait le tape-out physique en fonderie (fabrication réelle sur wafer silicium et mesures à l'oscilloscope).
