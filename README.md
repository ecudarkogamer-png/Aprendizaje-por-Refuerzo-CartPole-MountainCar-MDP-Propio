# Aprendizaje por Refuerzo: Diagnóstico CartPole, MountainCar-v0 y Entorno MDP Propio

[![Abrir en Google Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ecudarkogamer-png/Aprendizaje-por-Refuerzo-CartPole-MountainCar-MDP-Propio/blob/main/Tarea_RL_CartPole_MountainCar_Entorno_Propio.ipynb)

- **Video demostrativo (pantalla + cámara en vivo):** [Ver / descargar Video_Demostrativo_Aprendizaje_por_Refuerzo.mp4](https://github.com/ecudarkogamer-png/Aprendizaje-por-Refuerzo-CartPole-MountainCar-MDP-Propio/blob/main/video/Video_Demostrativo_Aprendizaje_por_Refuerzo.mp4)

- **Estudiante:** Olmer Mateo Armijos Coronel (Cód. 7604)
- **Institución:** Escuela Superior Politécnica de Chimborazo (ESPOCH) · Carrera de Software (7mo Semestre)
- **Asignatura:** Base de Conocimiento · **Docente:** Ing. Isaac Torres
- **Fecha:** 19 de diciembre de 2026

## Descripción
Solución completa de **Aprendizaje por Refuerzo (Q-Learning tabular)** organizada en tres partes:
1. **Parte A — Diagnóstico del agente roto (`CartPole-v1`):** identificación y corrección de los 4 errores conceptuales deliberados (`GAMMA=0.0` [retorno], `EPS_DECAY=1.0` sin actualización [exploración], `np.argmax` sin $\varepsilon$-greedy [política] y sobrescritura `=` sin `+=` ni manejo terminal [función Q]), con curvas comparativas suavizadas (media móvil 100 episodios) y evaluación de 20 episodios sin exploración.
2. **Parte B — `MountainCar-v0` (8 000 episodios):** exploración aleatoria inicial (`-200,0`), discretización `20 × 20` (`Q-table` de forma `(20, 20, 3) = 1 200` entradas), hiperparámetros específicos distintos a CartPole (`GAMMA = 0,995`, $\alpha$ con decaimiento lineal `0,20 → 0,05`, exploración lineal 80 % e inicialización optimista `Q = 0`) logrando **20/20 éxitos (100 %)** en evaluación.
3. **Parte C — Entorno MDP propio en Python puro (`EntornoInventario`, sin Gymnasium):** gestión diaria de stock en episodios de 30 días (`63` estados `(stock, regimen_demanda)`, `4` acciones discretas `[0, 4, 8, 12]`, `Q-table` de `252` entradas), con contraste empírico entre recompensa v1 defectuosa (*reward hacking*) y v2 calibrada.

## Resultados principales verificados

### Parte A — `CartPole-v1` (20 episodios sin exploración, $\varepsilon = 0$)
| Agente | Recompensa promedio | Mínima | Máxima | Últimos 100 ep. (train) |
| :--- | :---: | :---: | :---: | :---: |
| Agente roto (4 errores) | 9,50 | 8,0 | 11,0 | 9,39 |
| **Agente corregido** | **275,55** | **127,0** | **459,0** | **238,22** |

### Parte B — `MountainCar-v0` (`20 × 20 × 3 = 1 200` entradas, 8 000 episodios)
| Política | Recompensa promedio | Mínima | Máxima | Tasa de éxito |
| :--- | :---: | :---: | :---: | :---: |
| Agente aleatorio (5 ep.) | -200,00 | -200,0 | -200,0 | 0 / 5 (0 %) |
| **Q-Learning (20 ep., $\varepsilon = 0$)** | **-155,75** | **-168,0** | **-148,0** | **20 / 20 (100 %)** |

### Parte C — `EntornoInventario` (Python puro, evaluación 50 episodios de 30 días)
| Política | Utilidad prom. (USD) | Stock medio (u.) | Quiebres / mes |
| :--- | :---: | :---: | :---: |
| Política aleatoria | $259,98 | 9,78 | 11,64 |
| Q-Learning v1 (sin costo almacén, en negocio real) | $421,74 | 10,29 | 1,44 |
| Heurística fija (`pedir 8 si stock < 10`) | $534,78 | 8,40 | 0,02 |
| **Q-Learning v2 (recompensa calibrada)** | **$597,86** | **5,41** | **1,74** |

## Estructura del repositorio
- `Tarea_RL_CartPole_MountainCar_Entorno_Propio.ipynb`: Notebook autocontenido (Partes A, B y C) compatible con Google Colab y VS Code, ejecutado con `0` errores.
- `entrenar_agentes_rl.py`: Script reproducible que entrena las tres partes, guarda las 3 figuras (300 DPI) y exporta `resultados_experimentos.json`.
- `figuras/`: `fig_01_cartpole_roto_vs_corregido.png`, `fig_02_mountaincar_aprendizaje.png`, `fig_03_entorno_propio_inventario.png`.
- `video/Video_Demostrativo_Aprendizaje_por_Refuerzo.mp4`: Video demostrativo sincronizado con cámara y ejecución en vivo del entorno propio.
- `requirements.txt`: Dependencias mínimas (`gymnasium`, `numpy`, `pandas`, `matplotlib`).

## Ejecución rápida
```bash
pip install -r requirements.txt
python entrenar_agentes_rl.py
```
O abrir directamente en Google Colab desde el botón superior.
