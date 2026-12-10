# Tuning the LQR path follower

The controller is `δ = δ_ff(κ) − K·[e_y, e_θ, e_β]` (see `truck_trailer/lqr.py`). K is computed from two weight matrices:

- **Q** = the price of error, one weight per state: lateral offset `e_y`, heading error `e_θ`, hitch-angle error `e_β`.
- **R** = the price of steering effort.

You never touch K directly. Tuning means choosing Q and R, and only the ratios matter: scaling Q and R together gives the same K.

## Step 1: Start from Bryson's rule

Set each weight to `1 / (largest acceptable value)²`. This puts every term in comparable units, so no state dominates just because of how it's measured.

| Term | Largest acceptable | Weight |
|---|---|---|
| `e_y` | 0.5 m | 4.0 |
| `e_θ` | 10° | 32.8 |
| `e_β` | 15° | 14.6 |
| `δ` | 30° (the steering limit) | R = 3.65 |

This is `default_weights()` in `truck_trailer/lqr.py`. Change the limits to match what your application can tolerate.

## Step 2: Check the linear design

`scripts/run_scenarios.py` prints the reverse gains and the closed-loop eigenvalues of `A − BK`.

- All real parts must be negative (LQR guarantees this for valid weights).
- The slowest eigenvalue sets the recovery time: settling time ≈ 4 / |Re(slowest)|.

## Step 3: Sweep the two main knobs

```bash
python scripts/tune_lqr.py
```

This scales the baseline along two directions and runs every setting on all four paths, plus 20 random starting errors on the straight path (up to ±1.5 m, ±15° heading, ±10° hitch angle):

- **ρ (R multiplier):** overall aggressiveness. Lower ρ = harder steering and faster correction; higher ρ = smoother and slower.
- **q_β (hitch-angle weight multiplier):** how hard the controller fights to keep the trailer straight behind the truck.

It prints a table and saves `outputs/tuning_tradeoff.png`, which plots tracking error against steering activity.

**How to read it:** each curve is a trade-off frontier. Pick a point near the **knee**, where making the steering more aggressive stops buying much tracking accuracy, and **only among settings with 100% success**. Hollow red markers mean some runs failed (and their averages only count the runs that succeeded, so ignore how good they look).

## Step 4: Fine-tune individual weights

| What you see in the plots | Change |
|---|---|
| Steering saturates (`sat` > 0) or jerks | Increase R (or ρ) |
| Too slow to get back onto the path | Increase the `e_y` weight |
| Hitch angle swings large, or jackknifes from big offsets | Increase the `e_β` weight |
| Trailer overshoots the path and oscillates | Increase the `e_θ` weight (acts like damping) |
| Steady offset on curves | Not a weight problem: check the feedforward `δ_ff` |

Change one weight at a time, by a factor of 2–10, and rerun `scripts/run_scenarios.py` to look at the plots.

## Step 5: Stress-test the choice

- Larger starting errors: `python scripts/run_scenarios.py --lateral 1.5 --heading 15 --beta 10`
- Other speeds: `--speed 2`. K is designed for one speed, so performance shifts when you change it.
- Harder paths: tighter radii in `truck_trailer/paths.py`. The steady hitch angle on a curve is `atan(L₂/R)`, and the reference needs to stay well below the jackknife limit.

## What the sweep shows

With the MuJoCo truck (`L₁ = 3.6 m`, `L₂ = 8 m`, steering ±30° at up to 45°/s), reversing at 1 m/s:

- **The longer trailer leaves less margin.** Every setting with ρ ≤ 0.3 fails some runs (62–83% success at q_β × 0.3 and × 1): the steering saturates on large starting errors and the trailer hits the 70° hitch limit. With the earlier 5 m trailer, only the most aggressive corner failed.
- **Raising q_β buys robustness.** At ρ = 0.3, q_β × 3 brings success from 83% to 100% and caps max |β| at 45°, at the cost of slower recovery.
- **The baseline (ρ = 1, q_β × 1) still works but sits at the edge.** 100% success, max |β| 45° on the worst random start, ~20 s settling, but one step more aggressive starts failing. For more margin, ρ = 3 (or ρ = 1 with q_β × 3) gives 100% with max |β| under 40°.
- **The 45°/s rate limit barely matters without noise**: the controller asks for 3–8°/s. It only binds during the initial transient and at direction changes (see `scripts/rate_limit_study.py`; below ~10°/s the wheels lag enough to jackknife on the direction-change path).

## Known limits of this basic approach

- **One fixed K per direction**, designed for a straight path. It works on these curves thanks to the feedforward, but gain scheduling over curvature would help on tighter turns.
- **The steering limit is enforced by clipping,** not inside the design. If saturation becomes a problem, the next step is MPC, which handles limits explicitly.
- **No steering-rate limit or actuator lag** in the model, so real-truck steering would be slower than simulated.
