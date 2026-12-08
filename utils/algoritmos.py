"""Algoritmos de Cálculo Numérico usados nas semanas 9 a 13.

Métodos implementados:
    * Interpolação: Newton, Lagrange e polinomial
    * Regressão: mínimos quadrados (genérica, recebe a base)
    * Derivação numérica: diferenças finitas progressiva, regressiva e central
    * Integração numérica: ponto médio, trapézio e Simpson
"""

import numpy as np


# --------------------------------------------------------------- interpolação
def newton_coef(x, y):
    """Coeficientes das diferenças divididas de Newton."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    a = np.array(y, dtype=float).copy()
    for j in range(1, n):
        a[j:n] = (a[j:n] - a[j - 1:n - 1]) / (x[j:n] - x[0:n - j])
    return a


def newton(x, y):
    """Coeficientes do polinômio de Newton (ordem decrescente de grau)."""
    x = np.asarray(x, dtype=float)
    a = newton_coef(x, y)
    p = np.array([a[-1]])
    for k in range(len(a) - 2, -1, -1):
        p = np.convolve(p, np.array([1.0, -x[k]]))
        p[-1] += a[k]
    return p


def lagrange(x, y):
    """Coeficientes do polinômio de Lagrange (ordem decrescente de grau)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    p = np.array([0.0])
    for i in range(n):
        m = np.array([1.0])
        d = 1.0
        for j in range(n):
            if j == i:
                continue
            m = np.convolve(m, np.array([1.0, -x[j]]))
            d *= x[i] - x[j]
        p = np.polyadd(p, m * (y[i] / d))
    return p


def polinomial(x, y):
    """Coeficientes do polinômio que passa por todos os pontos (ordem decrescente)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    V = np.vander(x, N=n, increasing=False)
    return np.linalg.solve(V, y)


# ------------------------------------------------------------------ regressão
def regressao(x, y, v):
    """Mínimos quadrados para a base dada por ``v(x)``.

    ``v`` recebe o vetor x e devolve a matriz das funções de base
    (uma coluna por coeficiente). Exemplo, reta::

        v = lambda x: np.column_stack((np.ones(len(x)), x))

    Retorna os coeficientes na ordem das colunas de ``v``.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    V = v(x)
    Vt = V.T
    return np.linalg.solve(Vt @ V, Vt @ y)


# ------------------------------------------------------- derivação numérica
def dp(f, x, h):
    """Diferença finita progressiva de ordem 1."""
    return (f(x + h) - f(x)) / h


def dr(f, x, h):
    """Diferença finita regressiva de ordem 1."""
    return (f(x) - f(x - h)) / h


def dc(f, x, h):
    """Diferença finita central de ordem 2."""
    return (f(x + h) - f(x - h)) / (2 * h)


# ------------------------------------------------------- integração numérica
def medio(f, a, b):
    """Regra do ponto médio em um único intervalo [a, b]."""
    h = b - a
    return h * f((a + b) / 2)


def trapezio(f, a, b):
    """Regra do trapézio em um único intervalo [a, b]."""
    h = b - a
    return h * (0.5 * f(a) + 0.5 * f(b))


def simpson(f, a, b):
    """Regra de Simpson em um único intervalo [a, b]."""
    h = (b - a) / 2
    return h * ((1 / 3) * f(a) + (4 / 3) * f((a + b) / 2) + (1 / 3) * f(b))


def integral(metodo, f, a, b, n=1e-3):
    """Integral composta, aplicando ``metodo`` em subintervalos de tamanho n."""
    s = 0.0
    c = a
    d = a + n
    while d <= b:
        s += metodo(f, c, d)
        c = d
        d += n
    return s
