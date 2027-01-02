"""Whether LeWorldModel's plans, made by campello_jepa, solve the Push-T task.

As in the paper: each test starts from a recorded situation, its goal is the one 25 steps
later, and there are 50 steps to reach it. A plan has 25 steps, 5 for each step of the model.

    python evaluate.py <lewm_push_t program> <model.safetensors> <situations.npz>

Make the situations with situations.py.
"""

import argparse
import subprocess
import time

import numpy as np

from simulator import IMAGE, PushT, reached

HORIZON, SKIP = 5, 5  # steps of a plan, and steps of the simulation for each
OFFSET, BUDGET = 25, 50

# Of the actions of the whole dataset, which training normalized them with (DINO-WM's repository has
# them). Those of some episodes won't do: an error in the mean adds up over the steps of a plan.
MEAN, DEVIATION = np.array([-0.0087, 0.0068]), np.array([0.2019, 0.2002])


class Planner:
    def __init__(self, program, model, device, candidates, iterations, seed):
        self.process = subprocess.Popen([program, model, device, str(candidates), str(iterations), str(seed)],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.seconds = []

    def plan(self, image, goal, start):
        begin = time.time()
        assert image.shape == goal.shape == (IMAGE, IMAGE, 3)
        for part in (image, goal, np.int32(len(start)), np.asarray(start, dtype=np.float32)):
            self.process.stdin.write(part.tobytes())
        self.process.stdin.flush()
        size = HORIZON * SKIP * 2 * 4
        answer = self.process.stdout.read(size)
        if len(answer) != size:
            raise RuntimeError("the planner stopped")
        self.seconds.append(time.time() - begin)
        return np.frombuffer(answer, dtype=np.float32).reshape(HORIZON, SKIP * 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("program")
    parser.add_argument("model")
    parser.add_argument("situations")
    parser.add_argument("--policy", choices=["plan", "still", "random", "recorded"], default="plan",
                        help="the others are for comparison: not moving, random actions, and the recorded ones")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--candidates", type=int, default=300)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--execute", type=int, default=HORIZON, help="steps of each plan to take before the next one")
    parser.add_argument("--tests", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data = np.load(args.situations)
    state, action, step, episode = data["state"], data["action"], data["step"], data["episode"]
    length = {e: n for e, n in zip(*np.unique(episode, return_counts=True))}
    valid = np.nonzero([s + OFFSET < length[e] for s, e in zip(step, episode)])[0]
    random = np.random.default_rng(args.seed)
    starts = np.sort(random.choice(valid, args.tests, replace=False))

    planner = None
    if args.policy == "plan":
        planner = Planner(args.program, args.model, args.device, args.candidates, args.iterations, args.seed)
    simulation = PushT()
    solved = 0
    for number, start in enumerate(starts):
        goal = state[start + OFFSET]
        simulation.set_state(goal)
        goal_image = simulation.render()
        simulation.set_state(state[start])
        queue, rest, done = [], [], None
        for t in range(BUDGET):
            if args.policy == "recorded":
                queue = [action[start + t]] if t < OFFSET else [np.zeros(2)]
            elif args.policy == "still":
                queue = [np.zeros(2)]
            elif args.policy == "random":
                queue = [random.normal(size=2) * DEVIATION + MEAN]
            elif not queue:
                plan = planner.plan(simulation.render(), goal_image, rest)
                rest = plan[args.execute:]
                queue = list(plan[:args.execute].reshape(-1, 2) * DEVIATION + MEAN)
            if reached(goal, simulation.step(queue.pop(0))):
                done = t + 1
                break
        solved += done is not None
        if planner:
            off = np.abs(goal - simulation.state())
            print(f"{number + 1:3d}: {f'solved in {done}' if done else 'NOT solved'}; the block is "
                  f"{np.hypot(*off[2:4]):.0f} px and {np.degrees(min(off[4], 2 * np.pi - off[4])):.0f} degrees off, "
                  f"{solved} of {number + 1} so far", flush=True)
    print(f"{args.policy}: {solved} of {len(starts)} solved ({100 * solved / len(starts):.0f}%)")
    if planner:
        print(f"{args.device}, {args.candidates} candidates, {args.iterations} iterations: "
              f"{np.median(planner.seconds):.2f} s per plan (median of {len(planner.seconds)})")


if __name__ == "__main__":
    main()
