# Truck–trailer kinematics

A high-level walkthrough of the 2D kinematic model we use to simulate a truck backing up with one trailer. This is the model the simulator, the classical controller and the RL environment all share.

## Assumptions

- Planar (2D) motion, rigid bodies, low speed.
- **No-slip:** each axle's midpoint moves only in the direction its wheels point; it never slides sideways.
- Front-wheel steering on the truck, modeled as a single front wheel (the "bicycle model").
- One trailer, hitched **directly over the truck's rear axle** (on-axle hitch).
- Inputs are speed `v` and steering angle `δ`. Reversing is just `v < 0`.

No forces, masses or tire models appear. That's what makes this a *kinematic* model, and it's accurate at the low speeds involved in backing up.

## Notation

| Symbol | Meaning |
|---|---|
| `(x, y)` | Center of the truck's rear axle (also the hitch point) |
| `θ₁` | Truck heading |
| `θ₂` | Trailer heading |
| `β = θ₁ − θ₂` | Hitch angle |
| `(x₂, y₂)` | Center of the trailer axle |
| `v` | Speed of the truck's rear axle (negative when reversing) |
| `δ` | Front steering angle |
| `L₁` | Truck wheelbase (rear axle to front axle) |
| `L₂` | Trailer length (hitch to trailer axle) |

![Truck and trailer geometry](figures/truck-trailer-geometry.svg)

*The trailer is drawn along the x axis, so θ₂ = 0 and β = θ₁ in this picture. In general β = θ₁ − θ₂.*

## Step 1: The no-slip rule

Every equation below comes from one idea: **a wheel can roll forward and backward, but not sideways.** So each axle's midpoint has a velocity that points exactly along that axle's wheels.

## Step 2: Truck position

The truck's rear wheels point along its heading θ₁, so the rear axle can only move in that direction:

$$\dot{x} = v\cos\theta_1, \qquad \dot{y} = v\sin\theta_1$$

## Step 3: Truck heading (bicycle model)

Both axles must move without sliding, so the truck at each instant circles a single **turning center**:

- The rear wheels can't slide, so the turning center lies on the line through the rear axle.
- The front wheels are turned by δ, so the turning center also lies on the line through the front axle, rotated by δ.

Those two lines cross at a distance `R` from the rear axle, with `tan δ = L₁ / R`. The rear axle moves at speed `v` around that circle, so the truck rotates at `v / R`:

![Turning center of the truck](figures/truck-turning-center.svg)

$$\dot{\theta}_1 = \frac{v\tan\delta}{L_1}$$

Sanity checks: `δ = 0` gives straight-line driving, and a longer wheelbase gives a wider turn.

## Step 4: Trailer heading

The hitch sits on the truck's rear axle, so it moves at speed `v` in direction θ₁. Measured against the trailer, which points along θ₂, that velocity splits into two parts:

- **Along the trailer:** `v cos β`. This pulls the trailer forward along its length.
- **Across the trailer:** `v sin β`. This swings the hitch end sideways.

The trailer axle can't slide sideways, so the sideways part rotates the trailer about its own axle, at a lever arm of `L₂`:

![Hitch velocity decomposition](figures/hitch-velocity-decomposition.svg)

$$\dot{\theta}_2 = \frac{v\sin\beta}{L_2}$$

## Full model (truck-centered)

$$
\begin{aligned}
\dot{x} &= v\cos\theta_1 \\
\dot{y} &= v\sin\theta_1 \\
\dot{\theta}_1 &= \frac{v\tan\delta}{L_1} \\
\dot{\theta}_2 &= \frac{v\sin(\theta_1 - \theta_2)}{L_2}
\end{aligned}
$$

The trailer axle position follows from the geometry:

$$x_2 = x - L_2\cos\theta_2, \qquad y_2 = y - L_2\sin\theta_2$$

## Trailer-centered form (better for reversing)

When backing up, the goal is defined by where the **trailer** ends up, so it's convenient to use the trailer axle and hitch angle as the state: `(x₂, y₂, θ₂, β)`.

- **Trailer axle velocity.** The trailer is a rigid bar, so both ends move at the same speed along it. The hitch's speed along the bar is `v cos β`, so the trailer axle also moves at `v cos β`, in direction θ₂.
- **Hitch angle rate.** Differentiate `β = θ₁ − θ₂` and substitute Steps 3 and 4.

$$
\begin{aligned}
\dot{x}_2 &= v\cos\beta\cos\theta_2 \\
\dot{y}_2 &= v\cos\beta\sin\theta_2 \\
\dot{\theta}_2 &= \frac{v\sin\beta}{L_2} \\
\dot{\beta} &= \frac{v\tan\delta}{L_1} - \frac{v\sin\beta}{L_2}
\end{aligned}
$$

You can check the first two by differentiating `x₂ = x − L₂ cos θ₂` and expanding `cos θ₁ = cos(θ₂ + β)`. The extra terms cancel.

## Why reversing is hard

Look at the last term of the hitch-angle equation, `−(v / L₂) sin β`:

- **Driving forward (`v > 0`):** this term pulls β back toward zero, so the trailer naturally lines up behind the truck.
- **Reversing (`v < 0`):** the sign flips and the term pushes β *away* from zero. Any hitch angle grows on its own until the trailer jackknifes.

So the reversing system is open-loop unstable, and a controller has to keep correcting the steering to hold β in check. The system is still controllable; it just needs feedback.

## Notes

- **Sign conventions vary between papers.** Some measure the hitch angle as θ₂ − θ₁, or place the hitch ahead of or behind the axle with different sign choices. Check each paper's figure before copying equations.
- **Off-axle hitch.** If the hitch sits a distance `M₁` behind the truck's rear axle (common on real vehicles), the trailer heading equation gains a term:
  $$\dot{\theta}_2 = \frac{v}{L_2}\left[\sin\beta - \frac{M_1}{L_1}\cos\beta\tan\delta\right]$$
  Setting `M₁ = 0` recovers the model above.

## References

- A. De Luca, G. Oriolo, C. Samson, "Feedback Control of a Nonholonomic Car-Like Robot," in *Robot Motion Planning and Control* (J.-P. Laumond, ed.). [PDF](https://www.di.ens.fr/jean-paul.laumond/promotion/chap4.pdf)
- C. Altafini, "Some Properties of the General n-Trailer," *Int. J. Control*, 74(4), 2001. [PDF](https://people.isy.liu.se/en/rt/claal20/Publications/genIJC.pdf)
- O. Ljungqvist et al., "A path planning and path-following control framework for a general 2-trailer with a car-like tractor," *J. Field Robotics*, 2019. [arXiv:1904.01651](https://arxiv.org/abs/1904.01651)
- J. Chiu, A. Goswami, vehicle–trailer kinematics and jackknife limits. [arXiv:2207.07198](https://arxiv.org/abs/2207.07198)

The derivation and figures in this document are our own; the references cover the same model in more detail.
