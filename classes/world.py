import numpy as np
from itertools import permutations


# Action deltas as (d_row, d_col), in the same order as the original code.
# 4-move: down, left, up, right
# 8-move: down, down-left, left, up-left, up, up-right, right, down-right
DELTAS_4 = np.array([(1, 0), (0, -1), (-1, 0), (0, 1)])
DELTAS_8 = np.array([(1, 0), (1, -1), (0, -1), (-1, -1),
                     (-1, 0), (-1, 1), (0, 1), (1, 1)])


class EasyGridWorld():
    def __init__(self, grid_shape, starting_position,
                 obstacles, finish_line, waypoints, diagonal_moves, map):
        """Initialize the EasyGridWorld environment.

        Args:
            grid_shape (tuple): (rows, columns) of the 2d world.
            starting_position (list): The starting position of the agent.
            obstacles (list): List of obstacle positions in the grid.
            finish_line (list): The coordinates of the finish line.
            waypoints (list): States the agent must visit before the finish.
            diagonal_moves (bool): Whether diagonal moves are allowed.
            map (array): Per-cell reward.
        """
        self.rows, self.columns = grid_shape
        self.starting_position = starting_position
        self.state_space = np.zeros((self.rows, self.columns))
        self.diagonal_moves = diagonal_moves
        self.deltas = DELTAS_8 if diagonal_moves else DELTAS_4
        self.action_space = np.arange(len(self.deltas))
        self.state = starting_position
        self.obstacles = obstacles
        self.finish_line = finish_line
        self.waypoints = waypoints
        self.map = np.asarray(map, dtype=float)

        self._build_transition_tables()

    def _build_transition_tables(self):
        """Precompute, for every (state, action) pair, the resulting next
        state and reward.

        This replaces the per-call if/elif chain in perform_action with
        three lookup tables built once at construction:

            next_row, next_col : (rows, columns, n_actions) int
            next_flat          : (rows, columns, n_actions) int
            rewards            : (rows, columns, n_actions) float

        Every downstream computation becomes an array index instead of a
        Python loop over states.
        """
        rows, cols = self.rows, self.columns
        n_actions = len(self.deltas)

        # coords[r, c] == (r, c)
        rr, cc = np.meshgrid(np.arange(rows), np.arange(cols), indexing='ij')
        coords = np.stack([rr, cc], axis=-1)                    # (R, C, 2)

        # Candidate next states for every action: (R, C, A, 2)
        candidate = coords[:, :, None, :] + self.deltas[None, None, :, :]

        # A move is only legal if BOTH components stay in bounds; otherwise
        # the agent stays put. This matches the original all-or-nothing
        # behaviour rather than clipping each axis independently.
        in_bounds = (
            (candidate[..., 0] >= 0) & (candidate[..., 0] < rows) &
            (candidate[..., 1] >= 0) & (candidate[..., 1] < cols)
        )
        nxt = np.where(in_bounds[..., None], candidate, coords[:, :, None, :])

        # Moving into an obstacle also leaves the agent where it was.
        obstacle_mask = np.zeros((rows, cols), dtype=bool)
        if len(self.obstacles):
            obs = np.asarray(self.obstacles)
            obstacle_mask[obs[:, 0], obs[:, 1]] = True
        blocked = obstacle_mask[nxt[..., 0], nxt[..., 1]]
        nxt = np.where(blocked[..., None], coords[:, :, None, :], nxt)

        self.obstacle_mask = obstacle_mask
        self.next_row = nxt[..., 0]
        self.next_col = nxt[..., 1]
        self.next_flat = self.next_row * cols + self.next_col
        self.rewards = self.map[self.next_row, self.next_col]

    def perform_action(self, action):
        """Perform a single action from the current state.

        Kept for API compatibility; now a table lookup rather than a
        branch chain.

        Args:
            action (int): Index into the action space.

        Returns:
            (state, reward)
        """
        action = int(action)
        r, c = self.state
        self.state = [int(self.next_row[r, c, action]),
                      int(self.next_col[r, c, action])]
        return self.state, float(self.rewards[r, c, action])


class Agent():
    def __init__(self, environment, discount, theta, convergence_error):
        """Initialize the Agent.

        Args:
            environment (EasyGridWorld): Environment the agent lives in.
            discount (float): Discount factor for the infinite horizon.
            theta (float): Convergence threshold for policy evaluation.
            convergence_error (float): Convergence threshold for policy
                iteration.
        """
        self.environment = environment
        self.discount = discount
        self.theta = theta
        self.convergence_error = convergence_error

        rows, columns = environment.state_space.shape
        self.V = np.zeros((rows, columns))
        self.policy = -np.ones((rows, columns), dtype=int)
        self.path = []
        self._policy_cache = {}

    def reset_value_function(self):
        """Reset the value function and the policy."""
        rows, columns = self.environment.state_space.shape
        self.V = np.zeros((rows, columns))
        self.policy = -np.ones((rows, columns), dtype=int)

    def reset_state(self):
        """Reset the state to the starting position."""
        self.environment.state = self.environment.starting_position

    def _frozen_mask(self, finish_line):
        """States whose value is held fixed: obstacles and the terminal."""
        mask = self.environment.obstacle_mask.copy()
        mask[finish_line[0], finish_line[1]] = True
        return mask

    def _action_values(self):
        """Q(s, a) for every state and action at once.

        Returns:
            (rows, columns, n_actions) array of
            reward(s, a) + discount * V(next(s, a))
        """
        env = self.environment
        return env.rewards + self.discount * self.V.ravel()[env.next_flat]

    def greedy_policy(self, finish_line=None):
        """Update the policy greedily with respect to the value function.

        Vectorised: one argmax over the full (rows, columns, n_actions)
        array of action values, replacing the triple loop over rows,
        columns and actions.
        """
        q = self._action_values()
        policy = q.argmax(axis=-1).astype(int)

        if finish_line is not None:
            frozen = self._frozen_mask(finish_line)
            policy[frozen] = -1

        self.policy = policy

    def fixed_point_iteration(self, finish_line):
        """Policy evaluation by fixed point iteration.

        Vectorised: each sweep is a single gather plus one array
        operation, replacing the per-state Python loop.
        """
        env = self.environment
        frozen = self._frozen_mask(finish_line)
        free = ~frozen

        # Gather the transition and reward for the action the policy picks
        # in each state. Masked-out states use action 0 as a placeholder;
        # their values are never written.
        rows_idx, cols_idx = np.indices(self.V.shape)

        while True:
            pi = np.where(self.policy >= 0, self.policy, 0)
            next_flat_pi = env.next_flat[rows_idx, cols_idx, pi]
            reward_pi = env.rewards[rows_idx, cols_idx, pi]

            new_V = reward_pi + self.discount * self.V.ravel()[next_flat_pi]
            new_V = np.where(free, new_V, self.V)

            delta = np.abs(new_V - self.V).max()
            self.V = new_V

            if delta < self.theta:
                break

    def optimal_policy(self, finish_line):
        """Find the optimal policy and value function for a given target.

        Args:
            finish_line (list): Terminal state the agent must reach.
        """
        self.reset_value_function()

        rows, cols = self.environment.state_space.shape
        self.V[finish_line[0], finish_line[1]] = max(rows, cols)

        # Seed the policy so the first evaluation sweep is meaningful.
        self.greedy_policy(finish_line)

        while True:
            previous = self.V.copy()

            self.fixed_point_iteration(finish_line)
            self.greedy_policy(finish_line)

            if np.abs(self.V - previous).max() < self.convergence_error:
                break

        return self.policy

    def _policy_for(self, target):
        """Return a cached optimal policy for a target state.

        The permutation search in optimal_path re-solves the same targets
        many times. Caching by target reduces the number of policy
        iterations from O(n! * n) to O(n).
        """
        key = (int(target[0]), int(target[1]))
        if key not in self._policy_cache:
            self.optimal_policy(list(target))
            self._policy_cache[key] = self.policy.copy()
        return self._policy_cache[key]

    def _walk(self, start, target, max_steps=None):
        """Follow a policy from start to target, returning the actions taken.

        Args:
            start (list): Starting state.
            target (list): State to reach.
            max_steps (int): Safety cap; defaults to the number of cells.

        Returns:
            list of actions.
        """
        env = self.environment
        rows, cols = env.state_space.shape
        if max_steps is None:
            max_steps = rows * cols

        policy = self._policy_for(target)
        state = list(start)
        actions = []

        for _ in range(max_steps):
            if state == list(target):
                return actions

            action = int(policy[state[0], state[1]])
            if action < 0:
                break

            actions.append(action)
            state = [int(env.next_row[state[0], state[1], action]),
                     int(env.next_col[state[0], state[1], action])]

        if state != list(target):
            raise RuntimeError(
                f"No path from {start} to {target} within {max_steps} steps"
            )
        return actions

    def optimal_path_unordered(self, starting_position,
                               waypoints, finish_line):
        """Path visiting the waypoints in the order given, then the finish.

        Args:
            starting_position (list): Where the agent starts.
            waypoints (list): Waypoints to visit, in order.
            finish_line (list): Final target.

        Returns:
            list of actions.
        """
        path = []
        current = list(starting_position)

        for waypoint in waypoints:
            path.extend(self._walk(current, waypoint))
            current = list(waypoint)

        path.extend(self._walk(current, finish_line))

        self.environment.state = current
        return path

    def optimal_path(self):
        """Shortest path visiting all waypoints in any order.

        Still factorial in the number of waypoints, but each permutation
        now reuses cached policies instead of re-running policy iteration,
        so the cost per permutation is a short walk rather than a solve.
        """
        waypoints = self.environment.waypoints
        start = self.environment.starting_position
        finish = self.environment.finish_line

        best = None
        for order in permutations(waypoints):
            candidate = self.optimal_path_unordered(start, order, finish)
            if best is None or len(candidate) < len(best):
                best = candidate

        self.path = best
        return best

    def greedy_path(self):
        """Nearest-waypoint heuristic: repeatedly walk to the closest
        remaining waypoint, then to the finish line.

        Avoids the factorial blow-up of optimal_path at the cost of
        optimality.
        """
        remaining = [list(w) for w in self.environment.waypoints]
        current = list(self.environment.starting_position)
        path = []

        while remaining:
            legs = [(len(self._walk(current, w)), i)
                    for i, w in enumerate(remaining)]
            _, best_i = min(legs)
            nearest = remaining.pop(best_i)

            path.extend(self._walk(current, nearest))
            current = nearest

        path.extend(self._walk(current, self.environment.finish_line))

        self.path = path
        return path