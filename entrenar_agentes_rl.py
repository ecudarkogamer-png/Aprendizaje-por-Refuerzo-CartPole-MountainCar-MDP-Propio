"""
Tarea Complementaria - Aprendizaje por Refuerzo (Base de Conocimiento)
Parte A: Diagnóstico y corrección del agente roto en CartPole-v1.
Parte B: Entrenamiento de Q-Learning en MountainCar-v0 (8 000 episodios).
Parte C: Diseño de entorno MDP propio en Python puro (EntornoInventario, sin Gymnasium).
Autor: Olmer Mateo Armijos Coronel · ESPOCH · Ingeniería de Software (7mo Semestre)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# Configuración global y rutas
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR / "figuras"
FIG_DIR.mkdir(parents=True, exist_ok=True)
JSON_PATH = BASE_DIR / "resultados_experimentos.json"

RANDOM_STATE = 42

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.8,
    "axes.grid": True,
    "grid.alpha": 0.35,
})


def media_movil(valores: List[float], ventana: int = 100) -> np.ndarray:
    arr = np.asarray(valores, dtype=float)
    if len(arr) < ventana:
        return arr
    kernel = np.ones(ventana, dtype=float) / ventana
    return np.convolve(arr, kernel, mode="valid")


# ===========================================================================
# PARTE A — Diagnóstico del Agente Roto (CartPole-v1)
# ===========================================================================
def ejecutar_parte_a(seed: int = RANDOM_STATE) -> Dict[str, Any]:
    # --- A1. Código roto exacto de la guía (4 errores conceptuales deliberados) ---
    env_r = gym.make("CartPole-v1")
    N_BINS = 10
    limites = [(-2.4, 2.4), (-3.0, 3.0), (-0.3, 0.3), (-3.0, 3.0)]
    bins = [np.linspace(l, h, N_BINS - 1) for l, h in limites]

    def disc(obs: np.ndarray) -> Tuple[int, ...]:
        return tuple(int(np.digitize(obs[i], bins[i])) for i in range(4))

    Q_roto = np.zeros([N_BINS] * 4 + [2])
    ALPHA = 0.1
    GAMMA = 0.0        # Error 1 (retorno): miope, ignora recompensas futuras
    EPSILON = 1.0
    EPS_MIN = 0.01
    EPS_DECAY = 1.0    # Error 2 (exploración): nunca decae epsilon (ni se actualiza)
    hist_roto: List[float] = []

    for ep in range(3000):
        obs, _ = env_r.reset(seed=seed + ep)
        s = disc(obs)
        total = 0.0
        done = False
        while not done:
            a = int(np.argmax(Q_roto[s]))  # Error 3 (política): siempre explotar, sin epsilon-greedy
            obs2, r, done, trunc, _ = env_r.step(a)
            s2 = disc(obs2)
            done = done or trunc
            # Error 4 (función Q): sobrescribe Q[s][a] en vez de sumar (+=) y no distingue terminal
            Q_roto[s][a] = ALPHA * (r + GAMMA * np.max(Q_roto[s2]) - Q_roto[s][a])
            s = s2
            total += float(r)
        hist_roto.append(total)

    eval_roto: List[float] = []
    for ep in range(20):
        obs, _ = env_r.reset(seed=9000 + ep)
        s = disc(obs)
        total = 0.0
        done = False
        while not done:
            obs, r, term, trunc, _ = env_r.step(int(np.argmax(Q_roto[s])))
            s = disc(obs)
            done = term or trunc
            total += float(r)
        eval_roto.append(total)
    env_r.close()

    # --- A2. Versión corregida (reparando exactamente los 4 errores conceptuales) ---
    rng = np.random.default_rng(seed)
    env_c = gym.make("CartPole-v1")
    Q_corr = np.zeros([N_BINS] * 4 + [2])
    ALPHA_C = 0.1
    GAMMA_C = 0.99          # Corrección 1: horizonte largo en retorno G_t
    EPSILON_C = 1.0
    EPS_MIN_C = 0.01
    EPS_DECAY_C = 0.9985    # Corrección 2: decaimiento exponencial gradual
    hist_corr: List[float] = []
    hist_eps: List[float] = []

    for ep in range(3000):
        obs, _ = env_c.reset(seed=seed + ep)
        s = disc(obs)
        total = 0.0
        done = False
        while not done:
            # Corrección 3: política epsilon-greedy
            if rng.random() < EPSILON_C:
                a = int(rng.integers(2))
            else:
                a = int(np.argmax(Q_corr[s]))
            obs2, r, term, trunc, _ = env_c.step(a)
            s2 = disc(obs2)
            done = term or trunc
            # Corrección 4: actualización incremental (+=) de Bellman con manejo terminal
            target = float(r) if term else float(r) + GAMMA_C * float(np.max(Q_corr[s2]))
            Q_corr[s][a] += ALPHA_C * (target - Q_corr[s][a])
            s = s2
            total += float(r)
        hist_eps.append(EPSILON_C)
        EPSILON_C = max(EPS_MIN_C, EPSILON_C * EPS_DECAY_C)
        hist_corr.append(total)

    eval_corr: List[float] = []
    for ep in range(20):
        obs, _ = env_c.reset(seed=9000 + ep)
        s = disc(obs)
        total = 0.0
        done = False
        while not done:
            obs, r, term, trunc, _ = env_c.step(int(np.argmax(Q_corr[s])))
            s = disc(obs)
            done = term or trunc
            total += float(r)
        eval_corr.append(total)
    env_c.close()

    # Punto de despegue (primer episodio donde la media móvil de 100 ep supera 50 puntos)
    mm_roto = media_movil(hist_roto, 100)
    mm_corr = media_movil(hist_corr, 100)
    x_mm = np.arange(100, 3001)

    idx_despegue = int(np.argmax(mm_corr >= 50.0))
    ep_despegue = int(x_mm[idx_despegue]) if mm_corr[idx_despegue] >= 50.0 else 1000
    eps_despegue = round(float(hist_eps[ep_despegue - 1]), 3)

    # Gráfico 1: Curva de aprendizaje roto vs corregido (media móvil 100 ep) + curva de epsilon
    fig, ax1 = plt.subplots(figsize=(8.6, 4.7))
    ax1.plot(range(1, 3001), hist_corr, color="#93C5FD", alpha=0.22, lw=0.7)
    ax1.plot(x_mm, mm_roto, color="#DC2626", lw=2.3, label=f"Agente roto (media móvil 100 ep., final={mm_roto[-1]:.1f})")
    ax1.plot(x_mm, mm_corr, color="#1D4ED8", lw=2.4, label=f"Agente corregido (media móvil 100 ep., final={mm_corr[-1]:.1f})")
    ax1.axvline(ep_despegue, color="#059669", linestyle="--", lw=1.4)
    ax1.annotate(
        f"Despegue ≈ ep. {ep_despegue}\n(ε ≈ {eps_despegue:.2f})",
        xy=(ep_despegue, mm_corr[idx_despegue]),
        xytext=(ep_despegue - 780, max(110, mm_corr[idx_despegue] + 65)),
        arrowprops={"arrowstyle": "->", "color": "#059669", "lw": 1.3},
        fontsize=8.8, fontweight="bold", color="#065F46",
        bbox={"boxstyle": "round,pad=0.25", "fc": "#ECFDF5", "ec": "#059669", "lw": 0.9},
    )
    ax1.set_xlabel("Episodio de entrenamiento")
    ax1.set_ylabel("Recompensa por episodio (CartPole-v1)")
    ax1.set_title("Parte A: CartPole-v1 — Agente Roto vs. Agente Corregido (media móvil 100 episodios)")
    ax1.set_ylim(0, max(260, float(mm_corr.max()) * 1.25))

    ax2 = ax1.twinx()
    ax2.plot(range(1, 3001), hist_eps, color="#64748B", linestyle=":", lw=1.6, label="Exploración ε (corregido)")
    ax2.set_ylabel("Tasa de exploración ε", color="#475569")
    ax2.set_ylim(0, 1.08)
    ax2.grid(False)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, fontsize=8.4)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig_01_cartpole_roto_vs_corregido.png", bbox_inches="tight")
    plt.close(fig)

    return {
        "q_shape": list(Q_corr.shape),
        "q_entradas": int(Q_corr.size),
        "episodios": 3000,
        "hiperparametros_corregido": {
            "alpha": ALPHA_C, "gamma": GAMMA_C, "epsilon_init": 1.0,
            "epsilon_min": EPS_MIN_C, "eps_decay": EPS_DECAY_C, "n_bins": N_BINS,
        },
        "despegue": {"episodio": ep_despegue, "epsilon": eps_despegue, "media_movil": round(float(mm_corr[idx_despegue]), 2)},
        "train_ultimos_100": {"roto": round(float(mm_roto[-1]), 2), "corregido": round(float(mm_corr[-1]), 2)},
        "eval_20_episodios": {
            "roto": {
                "promedio": round(float(np.mean(eval_roto)), 2),
                "minima": round(float(np.min(eval_roto)), 2),
                "maxima": round(float(np.max(eval_roto)), 2),
            },
            "corregido": {
                "promedio": round(float(np.mean(eval_corr)), 2),
                "minima": round(float(np.min(eval_corr)), 2),
                "maxima": round(float(np.max(eval_corr)), 2),
            },
        },
    }


# ===========================================================================
# PARTE B — Nuevo Entorno: MountainCar-v0 (8 000 episodios)
# ===========================================================================
def ejecutar_parte_b(episodes: int = 8000, n_bins: int = 20, seed: int = RANDOM_STATE) -> Dict[str, Any]:
    rng_rand = np.random.default_rng(seed)
    env = gym.make("MountainCar-v0")

    obs_low = [round(float(x), 4) for x in env.observation_space.low]
    obs_high = [round(float(x), 4) for x in env.observation_space.high]
    n_actions = int(env.action_space.n)

    # Paso 5: 5 episodios aleatorios de línea base
    aleatorios: List[float] = []
    for ep in range(5):
        obs, _ = env.reset(seed=seed + ep)
        tot = 0.0
        done = False
        while not done:
            obs, r, term, trunc, _ = env.step(int(rng_rand.integers(n_actions)))
            done = term or trunc
            tot += float(r)
        aleatorios.append(tot)

    rng = np.random.default_rng(seed)

    # Paso 6: Discretización 20 x 20 -> Q-table (20, 20, 3) = 1 200 entradas
    low, high = env.observation_space.low, env.observation_space.high
    bins = [np.linspace(low[0], high[0], n_bins - 1), np.linspace(low[1], high[1], n_bins - 1)]

    def disc(obs: np.ndarray) -> Tuple[int, int]:
        return (int(np.digitize(obs[0], bins[0])), int(np.digitize(obs[1], bins[1])))

    # Inicialización en ceros = inicialización optimista frente a recompensas -1 por paso
    Q = np.zeros((n_bins, n_bins, n_actions), dtype=float)
    ALPHA_INIT, ALPHA_MIN = 0.20, 0.05
    GAMMA = 0.995
    EPS_START, EPS_END = 1.0, 0.01
    decay_lin = (EPS_START - EPS_END) / (episodes * 0.80)
    eps = EPS_START

    hist_mc: List[float] = []
    primer_exito = None

    for ep in range(episodes):
        alpha = max(ALPHA_MIN, ALPHA_INIT - (ALPHA_INIT - ALPHA_MIN) * (ep / episodes))
        obs, _ = env.reset(seed=seed + ep)
        s = disc(obs)
        tot = 0.0
        done = False
        while not done:
            a = int(rng.integers(n_actions)) if rng.random() < eps else int(np.argmax(Q[s]))
            obs2, r, term, trunc, _ = env.step(a)
            s2 = disc(obs2)
            done = term or trunc
            target = 0.0 if term else float(r) + GAMMA * float(np.max(Q[s2]))
            Q[s][a] += alpha * (target - Q[s][a])
            s = s2
            tot += float(r)
        if tot > -200.0 and primer_exito is None:
            primer_exito = ep + 1
        eps = max(EPS_END, eps - decay_lin)
        hist_mc.append(tot)

    # Evaluación 20 episodios sin exploración (epsilon = 0)
    eval_mc: List[float] = []
    for ep in range(20):
        obs, _ = env.reset(seed=9000 + ep)
        s = disc(obs)
        tot = 0.0
        done = False
        while not done:
            obs, r, term, trunc, _ = env.step(int(np.argmax(Q[s])))
            s = disc(obs)
            done = term or trunc
            tot += float(r)
        eval_mc.append(tot)
    env.close()

    exitos_eval = sum(1 for x in eval_mc if x > -200.0)
    exitos_ult500 = sum(1 for x in hist_mc[-500:] if x > -200.0)
    mm_mc = media_movil(hist_mc, 100)
    x_mm = np.arange(100, episodes + 1)

    # Gráfico 2: Curva de aprendizaje MountainCar-v0 con media móvil 100 ep
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ax.plot(range(1, episodes + 1), hist_mc, color="#FDE68A", alpha=0.45, lw=0.6, label="Recompensa por episodio")
    ax.plot(x_mm, mm_mc, color="#B45309", lw=2.3, label=f"Media móvil 100 ep. (final={mm_mc[-1]:.1f})")
    ax.axhline(-200.0, color="#DC2626", linestyle="--", lw=1.4, label="Agente aleatorio (-200,0 · 0 % éxito)")
    ax.axhline(float(np.mean(eval_mc)), color="#059669", linestyle="-.", lw=1.5,
               label=f"Evaluación sin exploración: {np.mean(eval_mc):.1f} ({exitos_eval}/20 éxitos)")
    if primer_exito is not None:
        ax.axvline(primer_exito, color="#1D4ED8", linestyle=":", lw=1.4)
        ax.annotate(
            f"Primer éxito\n(ep. {primer_exito})",
            xy=(primer_exito, -198),
            xytext=(primer_exito + 350, -135),
            arrowprops={"arrowstyle": "->", "color": "#1D4ED8", "lw": 1.2},
            fontsize=8.6, fontweight="bold", color="#1E3A8A",
            bbox={"boxstyle": "round,pad=0.22", "fc": "#EFF6FF", "ec": "#1D4ED8", "lw": 0.8},
        )
    ax.set_xlabel("Episodio de entrenamiento")
    ax.set_ylabel("Recompensa acumulada (-1 por paso)")
    ax.set_title(f"Parte B: MountainCar-v0 — Curva de aprendizaje Q-Learning ({episodes:,} episodios, Q={n_bins}×{n_bins}×3)")
    ax.set_ylim(-205, -90)
    ax.legend(loc="lower right", frameon=True, fontsize=8.3)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig_02_mountaincar_aprendizaje.png", bbox_inches="tight")
    plt.close(fig)

    return {
        "observation_space_low": obs_low,
        "observation_space_high": obs_high,
        "n_actions": n_actions,
        "aleatorio_5_episodios": aleatorios,
        "aleatorio_promedio": round(float(np.mean(aleatorios)), 2),
        "n_bins_por_dim": n_bins,
        "q_shape": list(Q.shape),
        "q_entradas": int(Q.size),
        "episodios": episodes,
        "hiperparametros": {
            "alpha_init": ALPHA_INIT, "alpha_min": ALPHA_MIN, "gamma": GAMMA,
            "eps_start": EPS_START, "eps_end": EPS_END, "eps_decay_tipo": "lineal 80% episodios",
        },
        "primer_exito_episodio": primer_exito,
        "train_ultimos_100": round(float(mm_mc[-1]), 2),
        "exitos_ultimos_500_pct": round(exitos_ult500 / 500.0 * 100.0, 1),
        "eval_20_episodios": {
            "promedio": round(float(np.mean(eval_mc)), 2),
            "minima": round(float(np.min(eval_mc)), 2),
            "maxima": round(float(np.max(eval_mc)), 2),
            "exitos": int(exitos_eval),
            "tasa_exito_pct": round(exitos_eval / 20.0 * 100.0, 1),
        },
    }


# ===========================================================================
# PARTE C — Entorno Propio en Python Puro (sin Gymnasium): EntornoInventario
# ===========================================================================
class EntornoInventario:
    """
    Entorno MDP de gestión diaria de inventario en Python puro (sin Gymnasium).
    Estado S: tupla discreta (stock, regimen_demanda) -> 21 x 3 = 63 estados.
    Acciones A: {0: pedir 0 u., 1: pedir 4 u., 2: pedir 8 u., 3: pedir 12 u.}.
    """

    ACCIONES_UNIDADES = [0, 4, 8, 12]
    NOMBRES_REGIMEN = {0: "Baja (1-3)", 1: "Media (4-6)", 2: "Alta (7-9)"}
    STOCK_MAX = 20
    HORIZONTE = 30

    def __init__(
        self,
        costo_almacen: float = 1.0,
        penalizacion_quiebre: float = 12.0,
        costo_fijo_pedido: float = 6.0,
        seed: int = RANDOM_STATE,
    ) -> None:
        self.costo_almacen = costo_almacen
        self.penalizacion_quiebre = penalizacion_quiebre
        self.costo_fijo_pedido = costo_fijo_pedido
        self.rng = np.random.default_rng(seed)
        self.stock = 8
        self.regimen_demanda = 1
        self.dia = 0
        self.ultimo_detalle: Dict[str, Any] = {}

    def reset(self) -> Tuple[int, int]:
        self.stock = int(self.rng.integers(6, 13))
        self.regimen_demanda = int(self.rng.integers(0, 3))
        self.dia = 0
        return (self.stock, self.regimen_demanda)

    def step(self, action: int) -> Tuple[Tuple[int, int], float, bool]:
        if action not in (0, 1, 2, 3):
            raise ValueError(f"Acción fuera de rango: {action}")

        pedido = self.ACCIONES_UNIDADES[action]
        stock_prev = self.stock
        reg_prev = self.regimen_demanda
        stock_disp = min(self.STOCK_MAX, stock_prev + pedido)
        pedido_efectivo = stock_disp - stock_prev

        rangos = {0: (1, 4), 1: (4, 7), 2: (7, 10)}
        lo, hi = rangos[reg_prev]
        demanda = int(self.rng.integers(lo, hi))

        ventas = min(stock_disp, demanda)
        quiebre = max(0, demanda - stock_disp)
        stock_final = stock_disp - ventas

        ingreso = 10.0 * ventas
        costo_compra = 4.0 * pedido_efectivo
        costo_fijo = self.costo_fijo_pedido if pedido > 0 else 0.0
        costo_alm = self.costo_almacen * stock_final
        pen_quiebre = self.penalizacion_quiebre * quiebre
        recompensa = float(ingreso - costo_compra - costo_fijo - costo_alm - pen_quiebre)

        # Dinámica de Markov del régimen de demanda (70% persiste, 30% cambia a vecino)
        u = float(self.rng.random())
        if u > 0.70:
            if self.regimen_demanda == 0:
                self.regimen_demanda = 1
            elif self.regimen_demanda == 2:
                self.regimen_demanda = 1
            else:
                self.regimen_demanda = 0 if u < 0.85 else 2

        self.stock = stock_final
        self.dia += 1
        done = self.dia >= self.HORIZONTE

        self.ultimo_detalle = {
            "dia": self.dia,
            "stock_ini": stock_prev,
            "regimen": self.NOMBRES_REGIMEN[reg_prev],
            "accion": action,
            "pedido": pedido,
            "demanda": demanda,
            "ventas": ventas,
            "quiebre": quiebre,
            "stock_fin": stock_final,
            "recompensa": recompensa,
        }
        return (self.stock, self.regimen_demanda), recompensa, done


def _entrenar_inventario(env: EntornoInventario, episodios: int = 4000, seed: int = RANDOM_STATE) -> Tuple[np.ndarray, List[float]]:
    rng = np.random.default_rng(seed)
    Q = np.zeros((21, 3, 4), dtype=float)
    alpha, gamma = 0.12, 0.95
    eps, eps_min, eps_decay = 1.0, 0.02, 0.9988
    hist: List[float] = []
    for _ in range(episodios):
        s = env.reset()
        tot = 0.0
        done = False
        while not done:
            a = int(rng.integers(4)) if rng.random() < eps else int(np.argmax(Q[s]))
            s2, r, done = env.step(a)
            target = r if done else r + gamma * float(np.max(Q[s2]))
            Q[s][a] += alpha * (target - Q[s][a])
            s = s2
            tot += r
        eps = max(eps_min, eps * eps_decay)
        hist.append(tot)
    return Q, hist


def _evaluar_inventario(Q: np.ndarray | None, politica: str, n_eps: int = 50) -> Dict[str, float]:
    env = EntornoInventario(costo_almacen=1.0, penalizacion_quiebre=12.0, costo_fijo_pedido=6.0, seed=999)
    rng = np.random.default_rng(999)
    recomp, stock_m, quiebres_m = [], [], []
    for _ in range(n_eps):
        s = env.reset()
        tot = 0.0
        done = False
        st_ep, q_ep = [], 0
        while not done:
            if politica == "random":
                a = int(rng.integers(4))
            elif politica == "heuristica":
                a = 2 if s[0] < 10 else 0
            else:
                assert Q is not None
                a = int(np.argmax(Q[s]))
            s2, r, done = env.step(a)
            st_ep.append(s2[0])
            q_ep += env.ultimo_detalle["quiebre"]
            s = s2
            tot += r
        recomp.append(tot)
        stock_m.append(float(np.mean(st_ep)))
        quiebres_m.append(float(q_ep))
    return {
        "recompensa_promedio": round(float(np.mean(recomp)), 2),
        "recompensa_min": round(float(np.min(recomp)), 2),
        "recompensa_max": round(float(np.max(recomp)), 2),
        "stock_promedio": round(float(np.mean(stock_m)), 2),
        "quiebres_mes_promedio": round(float(np.mean(quiebres_m)), 2),
    }


def ejecutar_parte_c(episodios: int = 4000, seed: int = RANDOM_STATE) -> Dict[str, Any]:
    # Versión v2 (calibrada)
    env_v2 = EntornoInventario(costo_almacen=1.0, penalizacion_quiebre=12.0, costo_fijo_pedido=6.0, seed=seed)
    Q_v2, hist_v2 = _entrenar_inventario(env_v2, episodios=episodios, seed=seed)

    # Versión v1 (fallida sin costo de almacenamiento ni costo fijo -> reward hacking / sobre-stock)
    env_v1 = EntornoInventario(costo_almacen=0.0, penalizacion_quiebre=12.0, costo_fijo_pedido=0.0, seed=seed)
    Q_v1, _ = _entrenar_inventario(env_v1, episodios=episodios, seed=seed)

    ev_rand = _evaluar_inventario(None, "random", 50)
    ev_heur = _evaluar_inventario(None, "heuristica", 50)
    ev_v1 = _evaluar_inventario(Q_v1, "q", 50)
    ev_v2 = _evaluar_inventario(Q_v2, "q", 50)

    # Traza completa de 1 episodio de demostración (30 días) para Pregunta 23 del video
    env_demo = EntornoInventario(costo_almacen=1.0, penalizacion_quiebre=12.0, costo_fijo_pedido=6.0, seed=777)
    s = env_demo.reset()
    done = False
    traza_demo: List[Dict[str, Any]] = []
    while not done:
        a = int(np.argmax(Q_v2[s]))
        s, _, done = env_demo.step(a)
        traza_demo.append(dict(env_demo.ultimo_detalle))

    mm_v2 = media_movil(hist_v2, 100)
    x_mm = np.arange(100, episodios + 1)

    # Gráfico 3: Curva de aprendizaje del entorno propio con media móvil 100 ep
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ax.plot(range(1, episodios + 1), hist_v2, color="#A7F3D0", alpha=0.38, lw=0.65, label="Utilidad mensual por episodio")
    ax.plot(x_mm, mm_v2, color="#047857", lw=2.4, label=f"Q-Learning v2 calibrado (media móvil 100 ep., final=${mm_v2[-1]:.1f})")
    ax.axhline(ev_heur["recompensa_promedio"], color="#1D4ED8", linestyle="--", lw=1.6,
               label=f"Heurística fija (pedir 8 si stock<10): ${ev_heur['recompensa_promedio']:.1f}")
    ax.axhline(ev_v1["recompensa_promedio"], color="#D97706", linestyle=":", lw=1.8,
               label=f"Q-Learning v1 sin costo almacén (evaluado en negocio real): ${ev_v1['recompensa_promedio']:.1f}")
    ax.axhline(ev_rand["recompensa_promedio"], color="#DC2626", linestyle="-.", lw=1.4,
               label=f"Política aleatoria: ${ev_rand['recompensa_promedio']:.1f}")
    ax.set_xlabel("Episodio de entrenamiento (1 episodio = 30 días)")
    ax.set_ylabel("Utilidad económica acumulada (USD)")
    ax.set_title("Parte C: Entorno Propio (EntornoInventario) — Curva de aprendizaje Q-Learning (media móvil 100 ep.)")
    ax.legend(loc="lower right", frameon=True, fontsize=8.1)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig_03_entorno_propio_inventario.png", bbox_inches="tight")
    plt.close(fig)

    return {
        "estados": 63,
        "acciones": 4,
        "q_shape": list(Q_v2.shape),
        "q_entradas": int(Q_v2.size),
        "horizonte_dias": 30,
        "gamma": 0.95,
        "alpha": 0.12,
        "episodios": episodios,
        "train_primeros_100": round(float(np.mean(hist_v2[:100])), 2),
        "train_ultimos_100": round(float(mm_v2[-1]), 2),
        "evaluacion_50_episodios": {
            "aleatoria": ev_rand,
            "heuristica_fija": ev_heur,
            "q_v1_fallida_en_real": ev_v1,
            "q_v2_calibrada": ev_v2,
        },
        "episodio_demo_utilidad_total": round(float(sum(d["recompensa"] for d in traza_demo)), 2),
        "episodio_demo_primeros_8_dias": traza_demo[:8],
    }


def main() -> None:
    print("1. Ejecutando Parte A — CartPole-v1 (Agente Roto vs. Corregido, 3 000 episodios)...")
    res_a = ejecutar_parte_a()
    print(f"   Train últimos 100 ep -> Roto: {res_a['train_ultimos_100']['roto']} | Corregido: {res_a['train_ultimos_100']['corregido']}")
    print(f"   Eval 20 ep (eps=0)   -> Roto: {res_a['eval_20_episodios']['roto']} | Corregido: {res_a['eval_20_episodios']['corregido']}")
    print(f"   Despegue corregido   -> ep={res_a['despegue']['episodio']} (epsilon={res_a['despegue']['epsilon']})")

    print("2. Ejecutando Parte B — MountainCar-v0 (8 000 episodios, Q-table 20x20x3 = 1 200)...")
    res_b = ejecutar_parte_b()
    print(f"   Aleatorio (5 ep)     -> {res_b['aleatorio_5_episodios']} (prom={res_b['aleatorio_promedio']})")
    print(f"   Primer éxito         -> episodio {res_b['primer_exito_episodio']} | últimos 100 ep: {res_b['train_ultimos_100']}")
    print(f"   Eval 20 ep (eps=0)   -> {res_b['eval_20_episodios']}")

    print("3. Ejecutando Parte C — Entorno Propio EntornoInventario (Python puro, 4 000 episodios)...")
    res_c = ejecutar_parte_c()
    print(f"   Train 100 ini -> fin -> ${res_c['train_primeros_100']} -> ${res_c['train_ultimos_100']}")
    print(f"   Eval 50 ep (eps=0)   -> {res_c['evaluacion_50_episodios']}")
    print(f"   Demo 30 días         -> utilidad total = ${res_c['episodio_demo_utilidad_total']}")

    salida = {"parte_a": res_a, "parte_b": res_b, "parte_c": res_c}
    JSON_PATH.write_text(json.dumps(salida, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"4. Resultados completos exportados a: {JSON_PATH}")


if __name__ == "__main__":
    main()
