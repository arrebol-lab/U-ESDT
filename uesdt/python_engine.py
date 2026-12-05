"""Pure-Python reference implementation of the U-ESDT algorithm.

Implements the exact manuscript algorithm (Algorithm 1):
- Persistent Monte Carlo Tree Search (MCTS) with UCT selection, expansion,
  uniform random rollout, and reward backpropagation over homogeneous binary
  EML (Exp-Minus-Log) expression trees.
- Restricted Basin-Hopping + L-BFGS-B parameter estimation inside rollouts with
  Metropolis cooling ``T / log(1 + k)``.
- Analytical Ridge-regularized affine wrapper profiling ``alpha * T(t) + beta``.
- Global NFE budget reservation (default 20% heavy polish on the best AST).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.optimize import minimize

Tree = tuple
HOLE = ("hole",)
VAR = ("var",)       # omega * t; omega is optimized
CONST = ("const",)   # optimized continuous placeholder c


def eml(left: Tree, right: Tree) -> Tree:
    return ("eml", left, right)


def is_terminal(tree: Tree) -> bool:
    if tree[0] == "hole":
        return False
    if tree[0] == "eml":
        return is_terminal(tree[1]) and is_terminal(tree[2])
    return True


def _leftmost_hole_depth(tree: Tree, depth: int = 0) -> Optional[int]:
    if tree[0] == "hole":
        return depth
    if tree[0] == "eml":
        left = _leftmost_hole_depth(tree[1], depth + 1)
        return left if left is not None else _leftmost_hole_depth(tree[2], depth + 1)
    return None


def _replace_leftmost(tree: Tree, action: Tree) -> tuple[Tree, bool]:
    if tree[0] == "hole":
        return action, True
    if tree[0] != "eml":
        return tree, False
    left, changed = _replace_leftmost(tree[1], action)
    if changed:
        return eml(left, tree[2]), True
    right, changed = _replace_leftmost(tree[2], action)
    return eml(tree[1], right), changed


def actions(tree: Tree, max_depth: int) -> list[Tree]:
    depth = _leftmost_hole_depth(tree)
    if depth is None:
        return []
    terminal_actions = [VAR, CONST]
    return [eml(HOLE, HOLE), *terminal_actions] if depth < max_depth else terminal_actions


def rollout(tree: Tree, max_depth: int, rng: np.random.Generator) -> Tree:
    state = tree
    while not is_terminal(state):
        options = actions(state, max_depth)
        state, _ = _replace_leftmost(state, options[int(rng.integers(len(options)))])
    return state


def n_constants(tree: Tree) -> int:
    if tree[0] in {"var", "const"}:
        return 1
    return n_constants(tree[1]) + n_constants(tree[2])


def _base_nodes(tree: Tree) -> int:
    return 1 if tree[0] != "eml" else 1 + _base_nodes(tree[1]) + _base_nodes(tree[2])


def evaluate_base(tree: Tree, t: np.ndarray, theta: np.ndarray,
                  cursor: list[int]) -> np.ndarray:
    kind = tree[0]
    if kind == "var":
        value = theta[cursor[0]]; cursor[0] += 1
        return value * t
    if kind == "const":
        value = theta[cursor[0]]; cursor[0] += 1
        return np.full_like(t, value)
    left = evaluate_base(tree[1], t, theta, cursor)
    right = evaluate_base(tree[2], t, theta, cursor)
    return np.exp(np.clip(left, -50.0, 50.0)) - np.log(np.maximum(np.abs(right), 1e-12))


def predict_tree(tree: Tree, theta: np.ndarray, alpha: float, beta: float,
                 t: np.ndarray, use_affine: bool = True) -> np.ndarray:
    """Evaluate a fitted EML tree and optional affine wrapper on ``t``."""
    t_arr = np.asarray(t, dtype=float)
    base = evaluate_base(tree, t_arr, np.asarray(theta, dtype=float), [0])
    return alpha * base + beta if use_affine else base


def profiled(tree: Tree, theta: np.ndarray, t: np.ndarray, y: np.ndarray,
             ridge_lambda: float, use_affine: bool = True) -> tuple[float, np.ndarray, float, float]:
    try:
        base = evaluate_base(tree, t, theta, [0])
        if not np.all(np.isfinite(base)):
            raise FloatingPointError
        if not use_affine:
            loss = float(np.mean((y - base) ** 2)) + ridge_lambda * float(theta @ theta)
            if not np.isfinite(loss):
                raise FloatingPointError
            return loss, base, 1.0, 0.0
        design = np.column_stack((base, np.ones_like(base)))
        if ridge_lambda == 0:
            # The unregularized affine model permits rank-deficient designs.
            alpha, beta = np.linalg.lstsq(design, y, rcond=None)[0]
        else:
            gram = design.T @ design + len(y) * ridge_lambda * np.eye(2)
            alpha, beta = np.linalg.solve(gram, design.T @ y)
        pred = alpha * base + beta
        mse = float(np.mean((y - pred) ** 2))
        loss = mse + ridge_lambda * (alpha * alpha + beta * beta + float(theta @ theta))
        if not np.isfinite(loss):
            raise FloatingPointError
        return loss, pred, float(alpha), float(beta)
    except (FloatingPointError, np.linalg.LinAlgError, OverflowError, ValueError):
        return 1e100, np.full_like(y, np.mean(y)), 0.0, float(np.mean(y))


@dataclass
class Counter:
    limit: int
    calls: int = 0

    def objective(self, fn, x):
        if self.calls >= self.limit:
            return 1e100
        self.calls += 1
        return fn(x)


@dataclass
class PolishResult:
    theta: np.ndarray
    loss: float
    pred: np.ndarray
    alpha: float
    beta: float
    nfe: int


def basin_hopping(tree: Tree, t: np.ndarray, y: np.ndarray, rng: np.random.Generator,
                  nfe_limit: int, temperature: float, ridge_lambda: float,
                  initial: Optional[np.ndarray] = None, local_maxfun: int = 24,
                  use_affine: bool = True) -> PolishResult:
    dim = n_constants(tree)
    x = np.ones(dim) if initial is None else np.asarray(initial, float).copy()
    if nfe_limit < 1:
        raise ValueError("nfe_limit must be positive")

    # Reserve one counted call for the final prediction/affine parameters.
    if nfe_limit == 1:
        final_loss, pred, alpha, beta = profiled(tree, x, t, y, ridge_lambda, use_affine)
        return PolishResult(x, final_loss, pred, alpha, beta, 1)
    counter = Counter(nfe_limit - 1)

    def loss(z):
        return profiled(tree, np.asarray(z), t, y, ridge_lambda, use_affine)[0]

    def local(start):
        before = counter.calls
        remaining = counter.limit - before
        if remaining <= 0:
            return start, loss(start)
        result = minimize(
            lambda z: counter.objective(loss, z),
            start,
            method="L-BFGS-B",
            bounds=[(-10.0, 10.0)] * dim,
            options={"maxfun": min(local_maxfun, remaining), "maxiter": min(20, remaining), "ftol": 1e-10},
        )
        return np.asarray(result.x), float(result.fun)

    current, current_loss = local(x)
    best, best_loss = current.copy(), current_loss
    hop = 0
    while counter.calls < counter.limit:
        hop += 1
        proposal = np.clip(current + rng.normal(0, 0.5, dim), -10, 10)
        candidate, candidate_loss = local(proposal)
        cooling = temperature / math.log(1.0 + hop)
        delta = candidate_loss - current_loss
        if delta <= 0 or rng.random() < math.exp(-min(delta / max(cooling, 1e-12), 700.0)):
            current, current_loss = candidate, candidate_loss
        if candidate_loss < best_loss:
            best, best_loss = candidate.copy(), candidate_loss
    final_loss, pred, alpha, beta = profiled(tree, best, t, y, ridge_lambda, use_affine)
    return PolishResult(best, final_loss, pred, alpha, beta, counter.calls + 1)


@dataclass
class MCTSNode:
    state: Tree
    parent: Optional["MCTSNode"] = None
    children: list["MCTSNode"] = field(default_factory=list)
    untried: list[Tree] = field(default_factory=list)
    visits: int = 0
    value_sum: float = 0.0

    def mean_value(self) -> float:
        return self.value_sum / self.visits if self.visits else 0.0


@dataclass
class UESDTResult:
    predictions: np.ndarray
    expression: str
    complexity: int
    observed_nfe: int
    diagnostics: dict
    tree: Optional[Tree] = field(default=None, repr=False)
    theta: Optional[np.ndarray] = field(default=None, repr=False)
    alpha: float = field(default=1.0, repr=False)
    beta: float = field(default=0.0, repr=False)
    use_affine: bool = field(default=True, repr=False)


def _expression(tree: Tree, theta: np.ndarray, alpha: float, beta: float,
                use_affine: bool = True) -> str:
    cursor = [0]

    def visit(node):
        if node[0] == "var":
            v = theta[cursor[0]]; cursor[0] += 1; return f"({v:.8g}*t)"
        if node[0] == "const":
            v = theta[cursor[0]]; cursor[0] += 1; return f"{v:.8g}"
        return f"eml({visit(node[1])},{visit(node[2])})"

    base = visit(tree)
    return f"({alpha:.8g}*{base}+{beta:.8g})" if use_affine else base


def _count_mcts(node: MCTSNode) -> int:
    return 1 + sum(_count_mcts(child) for child in node.children)


def fit(t: np.ndarray, y: np.ndarray, seed: int, max_nfe: int = 20000,
        max_depth: int = 5, c_puct: float = 1.0, temperature: float = 1.0,
        ridge_lambda: float = 1e-4, fast_nfe: int = 32,
        heavy_fraction: float = 0.20, use_affine: bool = True,
        schedule: str = "dual", heavy_rollout_nfe: int = 256) -> UESDTResult:
    """Fit exactly the manuscript pipeline under a finite global NFE cap."""
    t = np.asarray(t, float); y = np.asarray(y, float)
    if max_nfe < 2:
        raise ValueError("max_nfe must be at least 2")
    if not 0.0 < heavy_fraction < 1.0:
        raise ValueError("heavy_fraction must lie strictly between 0 and 1")
    if schedule not in {"dual", "fast", "heavy"}:
        raise ValueError("schedule must be dual, fast, or heavy")
    if fast_nfe < 1 or heavy_rollout_nfe < 1:
        raise ValueError("rollout budgets must be positive")
    fast_nfe = min(fast_nfe, max_nfe // 2)
    rng = np.random.default_rng(seed)
    heavy_reserve = min(max_nfe - fast_nfe,
                        max(fast_nfe, int(max_nfe * heavy_fraction)))
    search_budget = max_nfe - heavy_reserve
    rollout_nfe = fast_nfe
    rollout_maxfun = max(8, fast_nfe // 2)
    if schedule != "dual":
        search_budget = max_nfe
        if schedule == "heavy":
            rollout_nfe = min(heavy_rollout_nfe, max_nfe)
            rollout_maxfun = 128
    root = MCTSNode(HOLE, untried=actions(HOLE, max_depth))
    rng.shuffle(root.untried)
    best_tree, best_fast = None, None
    search_nfe = 0
    iterations = 0

    while search_nfe + rollout_nfe <= search_budget:
        node = root
        path = [node]
        while not node.untried and node.children and not is_terminal(node.state):
            log_parent = math.log(max(1, node.visits))
            node = max(
                node.children,
                key=lambda child: (
                    child.mean_value() + c_puct * math.sqrt(2 * log_parent / max(1, child.visits))
                ),
            )
            path.append(node)
        if node.untried and not is_terminal(node.state):
            action = node.untried.pop()
            child_state, _ = _replace_leftmost(node.state, action)
            child = MCTSNode(child_state, parent=node, untried=actions(child_state, max_depth))
            rng.shuffle(child.untried)
            node.children.append(child); node = child; path.append(node)
        simulated = rollout(node.state, max_depth, rng)
        polished = basin_hopping(
            simulated, t, y, rng, rollout_nfe, temperature,
            ridge_lambda, local_maxfun=rollout_maxfun, use_affine=use_affine,
        )
        search_nfe += polished.nfe; iterations += 1
        if best_fast is None or polished.loss < best_fast.loss:
            best_tree, best_fast = simulated, polished
        reward = 1.0 / (1.0 + polished.loss)
        for visited in path:
            visited.visits += 1; visited.value_sum += reward

    if best_tree is None:
        best_tree = rollout(HOLE, max_depth, rng)
        best_fast = basin_hopping(
            best_tree, t, y, rng, rollout_nfe, temperature, ridge_lambda,
            use_affine=use_affine,
        )
        search_nfe = best_fast.nfe
    remaining = max(1, max_nfe - search_nfe)
    heavy = (
        basin_hopping(
            best_tree, t, y, rng, remaining, temperature,
            ridge_lambda, initial=best_fast.theta, local_maxfun=128,
            use_affine=use_affine,
        )
        if schedule == "dual"
        else best_fast
    )
    final_nfe = heavy.nfe if schedule == "dual" else 0
    observed = search_nfe + final_nfe
    return UESDTResult(
        predictions=heavy.pred,
        expression=_expression(best_tree, heavy.theta, heavy.alpha, heavy.beta, use_affine),
        complexity=_base_nodes(best_tree) + (2 if use_affine else 0),
        observed_nfe=observed,
        diagnostics={
            "mcts_iterations": iterations,
            "mcts_nodes": _count_mcts(root),
            "fast_nfe": search_nfe,
            "heavy_nfe": final_nfe,
            "max_depth": max_depth,
            "c_puct": c_puct,
            "temperature": temperature,
            "ridge_lambda": ridge_lambda,
        },
        tree=best_tree,
        theta=heavy.theta.copy(),
        alpha=heavy.alpha,
        beta=heavy.beta,
        use_affine=use_affine,
    )
