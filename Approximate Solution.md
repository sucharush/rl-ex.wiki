# Chapter 9 - On-policy Prediction with Approximation

## Value-function approximation

All prediction methods (MC, TD, DP, n-step, etc.) can be described as: $s \mapsto u$

meaning:

- You **update** the estimated value at state $s$.
- You push it a bit toward some **update target** $u$.

Examples:

- Monte Carlo: $u = G_t$ (full return).
- TD(0): $u = R_{t+1} + \gamma V(S_{t+1})$.
- n-step TD: $u = G_{t:t+n}$.
- DP policy evaluation: $u = \mathbb{E}[R_{t+1} + \gamma V(S_{t+1}) \mid S_t=s]$.

### Tabular case

- In tabular methods, updating $s \mapsto u$ means: directly adjust the table entry $V(s)$ toward $u$.
- Only that state changes; others are unaffected.
- Simple and exact if state space is small.

### Function approximation interpretation

- With approximation, we can’t just overwrite one cell.
- Instead, we treat each $(s,u)$ as a **training example**:
    
    > “When the input is $s$, the output should be close to $u$.”
    > 
- This is exactly like **supervised learning** (input–output regression).
- The function (NN, linear model, etc.) is trained on these pairs, producing $\hat V$ that generalizes to unseen states.

### Challenges

- In normal supervised learning, training data is **static**.
    
    In RL, data arrives sequentially and the agent must learn **online**.
    
- Targets $u$ are **nonstationary**:
    - They change as policy $\pi$ changes (in control).
    - They change because they are bootstrapped from current estimates (in TD/DP).
- So RL needs function approximators that can handle:
    - Online, incremental updates.
    - Moving targets.

Not all ML models can do this well (e.g., batch-trained methods without incremental learning struggle).

## The prediction objective $\overline{VE}$

We need to define the object and error of prediction for learning methods:

### Defining the error

We introduce a **weighting distribution** $\mu(s)$ (probability over states):

- $\mu(s) \ge 0$, $\sum_s \mu(s) = 1$.
- Tells us how much we care about accuracy in each state.
    - Example: time spent in $s$ under the current policy.

Error at a single state: $v_\pi(s) - \hat v(s, \mathbf{w}).$

Square it and average over all states using $\mu$:

**Mean Squared Value Error (VE):**

$\overline{VE}(\mathbf{w}) = \sum_{s \in \mathcal{S}} \mu(s)\big[v_\pi(s) - \hat v(s, \mathbf{w})\big]^2.$

![image.png](image%2019.png)

$\overline{VE}$ is good, but usually we dont know the $v_\pi (s)$, thus it’s just a theoretical proxy. We shall use some estimated $\hat{v}_{\pi}$ (built from Monte-Carlo returns, TD targets, etc. ) in practice.

## Stochastic-gradient/Semi-gradient Methods

### 1. Setting

- We want to approximate $v_\pi(s)$ using $\hat v(s,\mathbf{w})$, where $\mathbf{w}$ is a vector of parameters (weights).
- $\hat v$ is differentiable w.r.t. $\mathbf{w}$.
- At each time step $t$, we have a current parameter vector $\mathbf{w}_t$.

---

### 2. Stochastic Gradient Descent (SGD) update

> **What happens at each update**>>
> 
> 
> They imagine:
> 
> - You get an example $(S_t, v_\pi(S_t))$.
>     
>     That is, the input is a state $S_t$, and the target output is its true value $v_\pi(S_t)$.
>     
> - Of course, in practice we don’t know $v_\pi(S_t)$, but for now assume we magically do (this is just to explain the math).

Then the **error on that example** is: $\big[v_\pi(S_t) - \hat v(S_t, \mathbf{w}_t)\big]^2.$

In supervised learning, to reduce squared error, you adjust weights by moving in the direction of the negative gradient of the loss.

So they write:

$\mathbf{w}_{t+1} \doteq \mathbf{w}_t - \tfrac{1}{2}\alpha \nabla \Big( v_\pi(S_t) - \hat v(S_t,\mathbf{w}_t)\Big)^2$

Simplify (chain rule):

$\mathbf{w}_{t+1} = \mathbf{w}_t + \alpha \big[v_\pi(S_t) - \hat v(S_t,\mathbf{w}_t)\big] \nabla \hat v(S_t,\mathbf{w}_t).$

(PS: the gradient is computed by $\nabla f(\mathbf{w}) \doteq \left(\frac{\partial f}{\partial w_1}, \frac{\partial f}{\partial w_2}, \dots, \frac{\partial f}{\partial w_d}\right)^\top.$)

***“Stochastic”: It uses only one sample at a time.***

- In RL, we **don’t** know the true value $v_\pi(S_t)$. Instead, we replace it with a **target** $U_t$:
    - Could be Monte Carlo return,
    - or TD bootstrapped target.

⇒ That’s where the **semi-gradient methods** come in: we pretend $U_t$ is the true value and update toward it.

So the real update would be:

$\mathbf{w}_{t+1} = \mathbf{w}_t + \alpha \big[U_t - \hat v(S_t,\mathbf{w}_t)\big] \nabla \hat v(S_t,\mathbf{w}_t).$

**When does it converge?**

- If $U_t$ is an **unbiased estimate** of $v_\pi(S_t)$ (e.g. $U_t = G_t$, the full return), then this update converges to a local optimum of $VE(\mathbf{w})$.

(That’s why Monte Carlo works — $G_t$ is an unbiased sample of the true value.)

### Gradient Monte Carlo

Unbiased $U_t$:

![image.png](image%2020.png)

### Semi-gradient TD(0)

Use the TD update as target. The target is **biased** (not independent of $\mathbf{w}_t$).

![image.png](image%2021.png)

- You update the weights using the gradient w.r.t. the current prediction $\hat v(S_t,\mathbf{w})$.
- But you *ignore* the fact that the target also depends on $\mathbf{w}$.

## Linear Methods

We represent the value function as: $\hat v(s, \mathbf{w}) = \mathbf{w}^\top \mathbf{x}(s),$

where:

- $\mathbf{w} = (w_1, w_2, \dots, w_d)^\top$ = parameter vector.
- $\mathbf{x}(s) = (x_1(s), x_2(s), \dots, x_d(s))^\top$ = **feature vector** of state $s$.
- Each $x_i(s)$ is a feature (or basis function) describing some property of the state.

So $\hat v(s,w)$ is **linear in the weights**, even if the features themselves are nonlinear functions of the state.

**Advantages**:

If features are well-chosen, linear methods are very powerful (basis functions, Fourier features, tile coding, etc.).

Unlike nonlinear methods, linear approximators generally have **one global optimum** (convex loss).

This means:

- Gradient Monte Carlo with linear function approximation converges to the **best possible linear approximation** of $v_\pi$.
- TD methods with linear approximation are also provably convergent in many cases.

### Gradient for linear methods

Because: $\hat v(s, \mathbf{w}) = \sum_{i=1}^d w_i x_i(s),$ the gradient w.r.t. $\mathbf{w}$ is simply: $\nabla \hat v(s,\mathbf{w}) = \mathbf{x}(s).$ This makes updates especially simple.

### General SGD update

Plugging into the SGD rule: $\mathbf{w}_{t+1} = \mathbf{w}_t + \alpha \big[ U_t - \hat v(S_t,\mathbf{w}_t)\big] \mathbf{x}(S_t).$

So we just shift $\mathbf{w}$ in the direction of the feature vector, scaled by the error.

### Semi-gradient TD(0) update

Bellman equation says $v_\pi(S_t)$ is the expectation of $R_{t+1} + \gamma v_\pi(S_{t+1})$.

For linear case, plugging $\hat v(s,w) = w^\top x(s)$ and $U_t = R_{t+1} + \hat v(S_{t+1}, w)$  into the general update gives: 

$\mathbf{w}_{t+1} = \mathbf{w}_t + \alpha \Big( R_{t+1} + \gamma \mathbf{w}_t^\top \mathbf{x}_{t+1} - \mathbf{w}_t^\top \mathbf{x}_t \Big)\mathbf{x}_t,$ where $\mathbf{x}_t = \mathbf{x}(S_t)$.

This is just TD error $\delta_t$ times the feature vector:

$\delta_t = R_{t+1} + \gamma \mathbf{w}_t^\top \mathbf{x}_{t+1} - \mathbf{w}_t^\top \mathbf{x}_t.$

### Convergence analysis

The raw TD(0) update is noisy.  So to analyze convergence, we take the **expectation** of the update, conditioned on current weights $\mathbf{w}_t$:

$\mathbb{E}[\mathbf{w}_{t+1} \mid \mathbf{w}_t] 
= \mathbf{w}_t + \alpha \big(\mathbf{b} - A\mathbf{w}_t\big).$

where:

- $\mathbf{b} = \mathbb{E}[R_{t+1}\mathbf{x}_t] \in \mathbb{R}^d$
- $A = \mathbb{E}[\mathbf{x}_t(\mathbf{x}_t - \gamma \mathbf{x}_{t+1})^\top] \in \mathbb{R}^{d \times d}$

If the algorithm converges (then $\mathbb{E}[\mathbf{w}_{t+1} - \mathbf{w}_t \mid \mathbf{w}_t] = 0$, $\mathbb{E}[\mathbf{w}_{t+1} \mid \mathbf{w}_t]
= \mathbf{w}_t$), the expected change must be zero:

$\mathbf{b} - A \mathbf{w}_{TD} = 0$$\implies \mathbf{w}_{TD} = A^{-1}\mathbf{b}.$

This $\mathbf{w}_{TD}$ is called the **TD fixed point**.

> The semi-gradient TD(0) converges to the TD fixed points. Detailed proof see p. 206 in the book.
> 

### n-step semi-gradient TD

for estimating $\hat v\approx v_\pi$

![image.png](image%2022.png)

This is just the n-step extension of semi-gradient TD(0).

- In TD(0), the target is one-step bootstrapped:
    
    $U_t = R_{t+1} + \gamma \hat v(S_{t+1}, \mathbf{w}_t).$
    
- In n-step TD, the target includes the first n rewards’, then bootstraps at step n:
    
     $G_{t:t+n} = R_{t+1} + \gamma R_{t+2} + \cdots + \gamma^{n-1} R_{t+n} + \gamma^n \hat v(S_{t+n}, \mathbf{w}_t).$
    

## Feature construction for linear methods

### Why features matter:

- Linear function approximation has nice convergence guarantees. But it can only be as good as the **features** you choose.
- Features should capture the aspects of the state space that are important for predicting value.

E.g.,

- If valuing **geometric objects**, features could represent shape, size, color, etc.
- If valuing **robot states**, features could include position, velocity, battery level, sensor readings, etc.

But using purely linear feature has the same drawbacks as in traditional ML: It cannot capture **interactions** between different variables. Thus we also consider:

### Polynomials

(Might have Runge phenomenon at the edge.)

For a state $s = (s_1, s_2, ..., s_k)$, define polynomial features as:  $x_i(s) = \prod_{j=1}^k s_j^{c_{i,j}},$

- Each exponent $c_{i,j}$ is chosen from $\{0, 1, \dots, n\}$.

These features make up the order-n polynomial basis for dimension k, which contains $(n+1)^k$ different features. ← $(c_{i, j}\in \{0, 1, ...n\})^\textrm{\#features}$ 

### Fourier Basis

Any (nice) function can be expressed as a sum of sine and cosine functions of different frequencies.

**One-dimensional Fourier basis**:

Suppose the state is a single number $s \in [0,1]$.

The Fourier features are:

$x_i(s) = \cos(i \pi s), \quad i=0,1,2,\dots,n.$

So the feature vector could be:

$\mathbf{x}(s) = (1, \cos(\pi s), \cos(2\pi s), \cos(3\pi s), \dots, \cos(n\pi s)).$

**In practice, RL usually uses cosine features:**

$x_i(s) = \cos(i\pi s), \quad i=0,\dots,n$

(Any function can be symmetric if you set $\tau$ to twice the length of the interval of interest and restrict attention to the approximation over the half interval [0, $\tau$/2]. )

<aside>
➡️

**Reasons:**

Consider approximating $f(x) = x$ on $[0, 1]$:

The sine basis functions are: $\sin(\pi x), \; \sin(2\pi x), \; \sin(3\pi x), \dots$

- All sine terms are **0 at the boundaries**: $\sin(k\pi \cdot 0) = 0, \sin(k\pi \cdot 1) = 0$
- So any linear combination of sines will also be **0 at both ends**.

Cosine terms are:  $\cos(\pi x), \; \cos(2\pi x), \dots$

- At $x=0$: all cosines = 1. At $x=1$: values alternate (1, -1, 1, -1…).

So we can see that:

- **Cosine-only** stays fairly smooth and captures the upward slope.
- **Sine-only** struggles at the boundaries — it “wants” to flip sign (odd symmetry), which mismatches $f(x)=x$.

![output.png](output.png)

</aside>

**Multi-dimensional Fourier Cosine Basis**

- If state $s$ has $k$ components: $s = (s_1, s_2, \dots, s_k)^\top \in [0,1]^k,$
    
    then each Fourier feature is
    
    $x_i(s) = \cos(\pi \, c^{i\top} s),$
    
    where $c^i = (c^i_1, c^i_2, \dots, c^i_k)$ with each $c^i_j \in \{0,\dots,n\}$.
    
- This gives $(n+1)^k$ possible features (all combinations of frequencies across dimensions).

### Coarse Coding

*“overlapping binary features”*

- Represent the state space with **overlapping receptive fields** (e.g., circles).
- Each circle = one binary feature:
    - State inside circle → feature = 1.
    - State outside → feature = 0.
- A state is represented by the set of circles it belongs to.

**Learning effect:**

- Each circle has its own weight.
- When training at state $s$, all overlapping circles get updated.
- So nearby states (sharing circles with $s$) also get partially updated → **generalization**.
- Small circles = local generalization.
- Large circles = broad generalization.

![image.png](image%2023.png)

The overlap is decided by the features designed by us.

> Features with large receptive fields give broad generalization, but might also seem to limit the learned function to a coarse approximation, unable to make discriminations much finer than the width of the receptive fields. Happily, this is not the case. Initial generalization from one point to another is indeed controlled by the size and shape of the receptive fields, but acuity, the finest discrimination ultimately possible, is controlled more by the total number of features.
> 

### Tile Coding

*Instead of designing the binary feature functions in classic coarse coding, we just bin the state space into tiles.*

> In tile coding the receptive fields of the features are grouped into partitions of the state space. Each such partition is called a tiling, and each element of the partition is called a tile. By definition the tiles of a partition do not overlap.
> 

E.g.

The simplest tiling of a two-dimensional state space is a uniform grid such as that shown on the left side of Figure 9.9.

![image.png](image%2024.png)

<aside>
💡

The discretized state space we discussed in the toy example is just like one-tiling (state aggregation), so no overlap, no generalization. But in (multi-) tile coding, we can cut the space into overlapping regions, thus a single state usually falls into several features at once. That overlap allows generalization:  nearby states should be somewhat similar.

</aside>

![image.png](image%2025.png)

The shape of the tiles will determine the nature of generalization.

![image.png](image%2026.png)

**Hashing**

In high dimensions, the number of possible tiles explodes and might cause memory blow-up. Hashing reduces memory by mapping many possible tiles into a smaller set of “buckets”, with each hash bucket representing multiple, non-contiguous regions of the state space.

- Often, we only need high resolution in a small part of the space.
- Hashing spreads out the representation, giving enough resolution where needed without storing all possible tiles.

### Radial Basis Functions (RBFs)

In coarse coding, features are binary (0 or 1 depending on whether you’re inside a region). With RBFs, features are **graded**:  $x_i(s) = \exp\!\left(-\frac{\|s - c_i\|^2}{2\sigma_i^2}\right)$

- $c_i$ = center of the feature.
- $\sigma_i$ = width (spread).
- Value in $[0,1]$, decreases smoothly with distance from the center.

It’s a natural extension of coarse computing with differentiable functions. But in practice, it is computationally expensive and doesn’t show significant improvement (also it is challenged by the curse of dimensionality).

## Selecting Step-Size Parameters Manually

Most RL algorithms use stochastic gradient descent (SGD), convergence depends heavily on $\alpha$. 

Too large → unstable. Too small → learning is too slow.

- Theory says: $\alpha_t \sim 1/t$ ensures convergence. But this decays too quickly, which causes learning slows down too much.
- More advanced methods (like LSTD with optimal matrix step-sizes) exist, but they are computationally expensive (require $O(d^2)$ parameters).

### Practical intuition (from tabular case)

- If $\alpha = 1$: you fully replace the estimate with the latest sample (no averaging).
- If $\alpha = \frac{1}{10}$: about 10 samples are needed for the estimate to stabilize.
- If $\alpha = \frac{1}{100}$: about 100 samples.

General rule:  **$\alpha \approx \frac{1}{\tau}$** → the estimate averages about $\tau$ recent experiences, with more weight on the latest ones.

### Rule of thumb

For linear SGD/TD the update is $\mathbf{w}\leftarrow \mathbf{w}+\alpha\,[U-\hat v(S;\mathbf{w})]\,\mathbf{x}(S).$

The immediate change in the prediction for the same state is

$\Delta \hat v(S) \;=\;\Delta\mathbf{w}^\top\mathbf{x}\;=\;  \alpha\,[U-\hat v(S)]\underbrace{\mathbf{x}^\top\mathbf{x}}_{\text{feature energy}} .$

So the step toward the target is scaled by $\mathbf{x}^\top\mathbf{x}$. If you want the estimate to behave like an average over roughly $\tau$ visits (i.e., move about $1/\tau$ toward the target each time), choose $\alpha \;\approx\; \frac{1}{\tau\,\mathbb{E}[\mathbf{x}^\top\mathbf{x}]}$.

This works best when feature vectors have similar lengths (ideally $\mathbf{x}^\top\mathbf{x}$ is constant).

**Feature type**

- **Tile coding (binary, sparse):** if a state activates mmm tiles, then $\mathbf{x}^\top\mathbf{x}=m$. Rule: $\alpha \approx 1/(\tau m)$.
- **Other features:** standardize/scale so $\mathbf{x}$ norms don’t vary wildly, then use the same formula with $\mathbb{E}[x^\top x]$.

## Nonlinear Function Approximation: Artificial Neural Networks

ANN =  NN in ML

Skipping some basic knowledge about DL . . .

### Training the ANN in RL

The ANN’s weights $\theta$ are updated with **gradient-based learning**, using targets derived from RL algorithms.

- **Value function approximation (TD(0)):**
    
    Loss:
    
    $L(\theta) = \left( R_{t+1} + \gamma V(S_{t+1}; \theta^-) - V(S_t; \theta) \right)^2$
    
    where $\theta^-$ is a frozen/lagged copy for stability.
    
- **Q-learning with ANN (Deep Q-Network, DQN):**
    
    Loss:
    
    $L(\theta) = \left( R_{t+1} + \gamma \max_{a'} Q(S_{t+1}, a'; \theta^-) - Q(S_t, A_t; \theta) \right)^2$
    
- **Policy gradient methods:**
    
    Objective: 
    
    $J(\theta) = \mathbb{E}_{\pi_\theta} \left[ \sum_t \log \pi_\theta(A_t|S_t) G_t \right]$
    
    and we maximize $J(\theta)$ via gradient ascent.
    

i.e., 

Using the network itself to approximate the function (value function or action-value function), but update the target after each step (unlike the static supervised learning).

> Although current reinforcement learning theory is mostly limited to methods using tabular or linear function approximation methods, the impressive performances of notable reinforcement learning applications owe much of their success to nonlinear function approximation by multi-layer ANNs.
> 

## Least-Squares TD

We recall the TD fixed point:

> The raw TD(0) update is noisy.  So to analyze convergence, we take the **expectation** of the update, conditioned on current weights $\mathbf{w}_t$:
> 
> 
> $\mathbb{E}[\mathbf{w}_{t+1} \mid \mathbf{w}_t] 
> = \mathbf{w}_t + \alpha \big(\mathbf{b} - A\mathbf{w}_t\big).$
> 
> where:
> 
> - $\mathbf{b} = \mathbb{E}[R_{t+1}\mathbf{x}_t] \in \mathbb{R}^d$
> - $A = \mathbb{E}[\mathbf{x}_t(\mathbf{x}_t - \gamma \mathbf{x}_{t+1})^\top] \in \mathbb{R}^{d \times d}$
> 
> If the algorithm converges (then $\mathbb{E}[\mathbf{w}_{t+1} - \mathbf{w}_t \mid \mathbf{w}_t] = 0$, $\mathbb{E}[\mathbf{w}_{t+1} \mid \mathbf{w}_t]
> = \mathbf{w}_t$), the expected change must be zero:
> 
> $\mathbf{b} - A \mathbf{w}_{TD} = 0$ $\implies \mathbf{w}_{TD} = A^{-1}\mathbf{b}.$
> 
> This $\mathbf{w}_{TD}$ is called the **TD fixed point**.
> 

Instead of using iterative TD update, we can just use least square to solve the linear system in one shot. ⇒ Least-square TD (LSTD).

The sample estimates are:

$\hat{\mathbf{A}}_t = \sum_{k=0}^{t-1} \mathbf{x}_k(\mathbf{x}_k - \gamma \mathbf{x}_{k+1})^\top + \epsilon \mathbf{I},$

$\hat{\mathbf{b}}_t = \sum_{k=0}^{t-1} R_{k+1}\mathbf{x}_k.$

Then the solution is: $\hat{\mathbf{w}}_t = \hat{\mathbf{A}}_t^{-1} \hat{\mathbf{b}}_t.$

So instead of slowly adjusting $\mathbf{w}$, we just solve a linear system. (The $\epsilon \mathbf{I}$ ensures $\hat{\mathbf{A}}_t$ is invertible.)

But solving least-square is computationally expensive:

- **Semi-gradient TD(0):**
    - Cost per update: $O(d)$ (just a vector update).
    - Memory: $O(d)$.
- **Naive LSTD:**
    - You must update $\hat{\mathbf{A}}_t$, a $d \times d$ matrix → $O(d^2)$.
    - Then invert it at the end → $O(d^3)$.
    - Memory: $O(d^2)$.

### Sherman–Morrison trick

Instead of recomputing the inverse $\hat{\mathbf{A}}_t^{-1}$ from scratch, you can update it incrementally:

$$\hat{\mathbf{A}}_t^{-1}
= \hat{\mathbf{A}}_{t-1}^{-1} 
- \frac{\hat{\mathbf{A}}_{t-1}^{-1} \mathbf{x}_t (\mathbf{x}_t - \gamma \mathbf{x}_{t+1})^\top \hat{\mathbf{A}}_{t-1}^{-1}}
{1 + (\mathbf{x}_t - \gamma \mathbf{x}_{t+1})^\top \hat{\mathbf{A}}_{t-1}^{-1} \mathbf{x}_t}.$$

This is the **Sherman–Morrison formula**.

- Each update only costs $O(d^2)$ (matrix–vector multiplications).
- Memory: still $O(d^2)$.
- Much better than recomputing a full inverse ($O(d^3)$).

Thus the whole algorithm becomes practical for moderate $d$.

![image.png](image%2027.png)

## Nonparametric Methods

### **Memory-based methods**

Memory-based methods don’t learn parameters. They just store **past experiences** (state, return estimates) and use them directly at query time.

When you want to estimate $v(s)$:

1. Retrieve examples from memory whose states are close to $s$.
2. Use them to build a local estimate.

Common approaches:

- **Nearest neighbor:** return the value of the closest stored state.
- **Weighted average:** take a weighted average of nearby states’ values, with weights decreasing by distance.
- **Locally weighted regression:** fit a small local parametric model (like a weighted least squares) around the query state.

### Kernel-based methods

A memory-based function with a kernel function

Kernel regression is the memory-based method that computes a kernel weighted average of the targets of all examples stored in memory, assigning the result to the query state.

- Kernel-based methods formalize this with a **kernel function** $k(s, s')$, which assigns a weight to each stored example $s'$ when estimating the value at query state $s$.

So the estimate is:  $\hat{v}(s; \mathcal{D}) = \sum_{s' \in \mathcal{D}} k(s, s') g(s'),$ where $g(s')$ is the stored target (like return estimate) for state $s'$.

**Workflow:**

- The kernel $k(s, s')$ measures **similarity** between $s$ and $s'$.
- Examples:
    - **Gaussian RBF kernel:**
        
         $k(s, s') = \exp\!\left(-\frac{\|s-s'\|^2}{2\sigma^2}\right).$
        
        States closer in Euclidean distance have higher influence.
        
    - **Dot-product kernel:**
        
        $k(s, s') = x(s)^\top x(s'),$
        
        where $x(s)$ is a feature representation.
        

So kernel regression is basically a **weighted average of past examples**, where the weights come from the kernel.

### Disadvantages

- **Nonparametric** → must store many past examples, memory heavy.
- Computing $\hat{v}(s)$ requires summing over many stored points, so query time is expensive.
- In high dimensions, kernel methods suffer from the “curse of dimensionality” (similarity becomes less meaningful).

# Chapter 10 - On-policy Control with Approximation

## Episodic Semi-gradient Control

### 1. Semi-gradient **prediction** (with action-values)

We recall the general update (Equation 10.1) is

$\mathbf{w}_{t+1} = \mathbf{w}_t + \alpha \big[ U_t - \hat q(S_t, A_t, \mathbf{w}_t) \big] \nabla \hat q(S_t, A_t, \mathbf{w}_t).$

- Here $U_t$ is some target (MC return, n-step return, TD target, etc.).
- This is *just learning to approximate* the value of a fixed policy.
- Example: one-step SARSA prediction under a fixed policy:
    
    $\mathbf{w}_{t+1} = \mathbf{w}_t + \alpha \big[ R_{t+1} + \gamma \hat q(S_{t+1}, A_{t+1}, \mathbf{w}_t) - \hat q(S_t, A_t, \mathbf{w}_t) \big] \nabla \hat q(S_t, A_t, \mathbf{w}_t).$
    
    This is called *episodic semi-gradient one-step SARSA*.
    

**prediction = policy is fixed.**

---

### 2. Semi-gradient **control**

> *To form control methods, we need to couple such action-value prediction methods with techniques for policy improvement and action selection. Suitable techniques applicable to continuous actions, or to actions from large discrete sets, are a topic of ongoing research with as yet no clear resolution.*
> 
- That means: instead of just evaluating a fixed policy, we improve it iteratively.
- We use the same prediction update as above, but add **policy improvement**:
    - E.g., make the behavior policy $\epsilon$-greedy with respect to the current estimate $\hat q(S,a,\mathbf{w})$.
    - This couples evaluation (prediction) with improvement (control).

So:

- **Prediction**: update $\mathbf{w}$ while following a fixed policy.
- **Control**: update $\mathbf{w}$ while also improving the policy (via greedy/ε-greedy wrt $\hat q$).

The semi-gradient Sarsa is just like the tabular Sarsa we discussed in the previous chapters.

![image.png](image%2028.png)

For n-step it’s similar:

![image.png](image%2029.png)

## Average Reward

Instead of discounting, define the **differential return**:

$G_t = R_{t+1} - r(\pi) \;+\; R_{t+2} - r(\pi) \;+\; R_{t+3} - r(\pi) + \cdots$

Here $r(\pi)$ is the **average reward per time step** under policy $\pi$.

They look the same as before, but with adjusted rewards:

- **State value:**
    
    $v_\pi(s) = \mathbb{E}_\pi \big[ G_t \mid S_t = s \big]$
    
- **Action value:**
    
    $q_\pi(s,a) = \mathbb{E}_\pi \big[ G_t \mid S_t = s, A_t=a \big]$
    

And the Bellman equations become:

$v_\pi(s) = \sum_a \pi(a|s) \sum_{s',r} p(s',r|s,a) \Big[r - r(\pi) + v_\pi(s')\Big]$

TD errors in average-reward setting:

- **Value-based:**
    
    $\delta_t = R_{t+1} - \bar{R}_t + \hat v(S_{t+1},w_t) - \hat v(S_t,w_t)$
    
- **Action-value-based:**
    
    $\delta_t = R_{t+1} - \bar{R}_t + \hat q(S_{t+1},A_{t+1},w_t) - \hat q(S_t,A_t,w_t)$
    

Here $\bar{R}_t$ is the current estimate of the **average reward**.

Update rule:

For semi-gradient Sarsa,

$w_{t+1} = w_t + \alpha \, \delta_t \, \nabla \hat q(S_t,A_t,w_t)$

Exactly the same as before, but with the differential TD error.

![image.png](image%2030.png)

# Chapter 13 - Policy Gradient Methods

Now we move to **policy-gradient methods**, where:

- We *don’t* pick actions by consulting a value function.
- Instead, we **directly learn a parameterized policy** — basically a neural network (or any differentiable function) that *outputs a probability distribution over actions*.

Formally:

$\pi(a|s, \theta) = \Pr[A_t = a \mid S_t = s, \theta_t = \theta]$

means:

> “Given state $s$ and current parameters $\theta$, what’s the probability that the policy picks action $a$?”
> 

So instead of learning a table of Q-values, we learn the parameters $\theta$ of this probability model.

### How learning works here

We want to **find parameters θ that make performance J(θ) as large as possible**, where $J(θ)$ is some measure of expected return (like average reward or total episode return).

So we use **gradient ascent** on $J(θ)$:

$\theta_{t+1} = \theta_t + \alpha \, \widehat{\nabla {J(\theta_t)}}$

Here:

- $\alpha$: learning rate
- $\widehat{\nabla {J(\theta_t)}}$: an *estimate* of the gradient (because we don’t know the true gradient — we sample it from experience)

This is why it’s called a **policy-gradient method** — we literally *ascend the gradient* of expected performance with respect to the policy parameters.

### Actor–Critic: when we also use value functions

Sometimes we still want a value function to help reduce variance or provide better updates.

If we have both:

- **Actor:** the parameterized policy $\pi(a|s, \theta)$
- **Critic:** an estimated value function $v(s, w)$ or $Q(s,a,w)$

then the method is called an **actor-critic** algorithm.

The critic helps the actor learn faster and more stably by estimating how good each state or action is.

## Policy Approximation

### Policy Parameterization (Discrete Actions)

**(a) General differentiable form**

$\pi(a|s,\theta) > 0,\quad
\sum_a \pi(a|s,\theta) = 1,\quad
\nabla_\theta \pi(a|s,\theta) \text{ exists.}$

**(b) Soft-max in action preferences**

Define **preferences** $h(s,a,\theta)$ (unnormalized scores).

$\pi(a|s,\theta) = \frac{e^{h(s,a,\theta)}}{\sum_b e^{h(s,b,\theta)}}.$

Optional temperature version:

$\pi(a|s,\theta,T) = \frac{e^{h(s,a,\theta)/T}}{\sum_b e^{h(s,b,\theta)/T}},$

with $T \downarrow 0$ making the policy more deterministic.

Common forms of $h(s,a,\theta)$:

1. **Linear features:** $h(s,a,\theta) = \theta^\top x(s,a),$
2. **Neural network output:** $h = f_\theta(s,a)$

Remarks:

- Policy-gradient methods **optimize parameters of the policy directly**, not via Q-values.
- Soft-max parameterization ensures **smooth, differentiable, and flexible** behavior.

## 2. The policy gradient theorem

We want to **maximize expected performance** $J(\theta) = \mathbb{E}_{\pi_\theta}[G_t],$ where $G_t$ is the return (sum of future rewards) when following policy $\pi_\theta(a|s)$.

We need the gradient: $\nabla_\theta J(\theta)$ so that we can do gradient ascent.

The expectation $\mathbb{E}_{\pi_\theta}$ depends on the **probabilities of all trajectories** under the policy — so $J(\theta)$ depends on $\pi_\theta$ in a complex way.

The **policy gradient theorem** gives the exact formula for how to change a policy’s parameters $\theta$ to increase expected reward. It tells us **which direction to move θ** so that actions leading to higher long-term returns become more likely. 

**It can be shown that (p. 325)**: Up to a positive scaling constant,

$\nabla J(\theta)
\propto
\sum_s \mu(s) \sum_a \nabla \pi(a|s) q_\pi(s,a).$

Because $\nabla \pi(a|s) = \pi(a|s) \nabla \log \pi(a|s)$, we can rewrite it as an expectation:

$\nabla J(\theta)
= \mathbb{E}_{s \sim \mu, a \sim \pi}
\big[ \nabla_\theta \log \pi(a|s,\theta)\, q_\pi(s,a) \big].$

*This works for **any stochastic differentiable policy**, including **continuous actions**.*

## 3. REINFORCE - Monte-Carlo Policy Gradient

REINFORCE is the **first practical policy-gradient algorithm**, built directly from the **policy gradient theorem**.

It uses **sampled returns** $G_t$ from full episodes to estimate the gradient.

Start with

$\nabla_\theta J(\theta)
\propto
\sum_s \mu(s) \sum_a q_\pi(s,a) \nabla_\theta \pi(a|s,\theta)
= \mathbb{E}_\pi \!\Big[ \sum_a q_\pi(S_t,a)\nabla_\theta \pi(a|S_t,\theta) \Big].$

To avoid summing over all actions, we sample one $A_t \sim \pi(\cdot|S_t)$ and rewrite:

$\nabla_\theta J(\theta)
= \mathbb{E}_\pi
\!\Big[
q_\pi(S_t,A_t)\,
\frac{\nabla_\theta \pi(A_t|S_t,\theta)}{\pi(A_t|S_t,\theta)}
\Big].$

Since $q_\pi(S_t,A_t) = \mathbb{E}_\pi[G_t|S_t,A_t]$, we get

$\nabla_\theta J(\theta)
= \mathbb{E}_\pi
\!\Big[
G_t\, \nabla_\theta \ln \pi_\theta(A_t|S_t)
\Big].$

![image.png](image%2031.png)

If $f(\theta) = \pi_\theta(a|s)$, then: $\nabla_\theta \log \pi_\theta(a|s)
= \frac{1}{\pi_\theta(a|s)} \nabla_\theta \pi_\theta(a|s).$ Using stochastic gradient ascent, the update rule is:

$\theta_{t+1}
= \theta_t
+ \alpha\, G_t\, \nabla_\theta \ln \pi_\theta(A_t|S_t)$.

### REINFORCE with Baseline

**Policy Gradient with Baseline**

$\nabla_\theta J(\theta)
\propto
\sum_s \mu(s) \sum_a [q_\pi(s,a) - b(s)] \, \nabla_\theta \pi(a|s,\theta).$

- The baseline can be **any function of the state**, as long as it **does not depend on the action $a$**.
- This works because:
    
    $\sum_a b(s)\nabla_\theta \pi(a|s,\theta)
    = b(s)\nabla_\theta \sum_a \pi(a|s,\theta)
    = b(s)\nabla_\theta 1 = 0.$
    
    So the expected gradient is unchanged — only its variance is reduced.
    

**REINFORCE update with baseline**

$\theta_{t+1}
= \theta_t
+ \alpha\, (G_t - b(S_t))\,
\nabla_\theta \log \pi_\theta(A_t|S_t)$

- $(G_t - b(S_t))$: **advantage-like term**, how much better or worse the return was than expected.
- If $G_t > b(S_t)$ → increase action probability;
    
    if $G_t < b(S_t)$ → decrease it.
    

**Choosing a baseline**

A common and effective choice: $b(S_t) = \hat{v}(S_t, \mathbf{w}),$

where $\hat{v}$ is a **learned state-value function** with parameters $\mathbf{w}$.

That turns REINFORCE into an **actor–critic** structure:

- **Actor**: updates $\theta$ via the policy gradient.
- **Critic**: learns $\hat{v}(S_t,\mathbf{w})$ to serve as the baseline.

![image.png](image%2032.png)

## Actor-Critic Methods

### Motivation

- **REINFORCE with baseline** uses a value estimate $\hat{v}(s,\mathbf{w})$ only as a baseline — not for bootstrapping.
- This keeps it **unbiased** but **high-variance** and **slow**, since updates happen only after full episodes (Monte Carlo).
- **Actor–critic** fixes this by using **bootstrapping** — updating the value estimate from the *next state’s estimated value* rather than waiting for the full return.

### Main idea

Actor–critic combines:

- **Actor:** the policy $\pi_\theta(a|s)$ — decides which actions to take.
- **Critic:** the state-value function $\hat{v}(s,\mathbf{w})$ — evaluates how good the current state is.

The critic provides a **bootstrapped target** for the actor, enabling *online* and *incremental* updates.

### Update rule

Start from REINFORCE with baseline:

$\theta_{t+1} = \theta_t + \alpha (G_t - \hat{v}(S_t,\mathbf{w})) \nabla_\theta \log \pi_\theta(A_t|S_t)$

Replace the full return $G_t$ by the **one-step bootstrapped return**:

$G_{t:t+1} = R_{t+1} + \gamma \hat{v}(S_{t+1}, \mathbf{w})$

to get: 

$\theta_{t+1} = \theta_t + \alpha \, \delta_t \, \nabla_\theta \log \pi_\theta(A_t|S_t)$

where

$\delta_t = R_{t+1} + \gamma \hat{v}(S_{t+1},\mathbf{w}) - \hat{v}(S_t,\mathbf{w})$

is the **TD error**.

![image.png](image%2033.png)

![image.png](image%2034.png)

pourtant, cependant = however

piège = trap

ainsi = Like this, in this way

rendre = faire, make

équilibre = balance

au début = at the beginning

## Continuous Actions

Represent the **policy as a probability *density function*** over actions.

### Common choice: Gaussian (Normal) policy

You model the policy as a **normal distribution** whose parameters depend on the state:

$\pi(a|s,\theta)
= \frac{1}{\sigma(s,\theta)\sqrt{2\pi}}
\exp\!\Bigg[-\frac{(a - \mu(s,\theta))^2}{2\sigma(s,\theta)^2}\Bigg].$

Here:

- $a \in \mathbb{R}$: continuous action
- $\mu(s,\theta)$: mean of the distribution (expected action)
- $\sigma(s,\theta) > 0$: standard deviation (controls exploration)
    
    Both are **functions of the state**, parameterized by neural networks or linear functions.
    

Update rule remains the same,  just replace the discrete probability table with a continuous **parametric distribution.** 

# Actor-Critic: Variants

## 1. SAC — Soft Actor-Critic

**Goal:** maximize both expected reward *and* entropy:

$J(\pi) = \mathbb{E}\Big[ \sum_t r_t + \alpha \mathcal{H}(\pi(\cdot|s_t)) \Big],$

so it learns *smooth, exploratory* policies.

- Entropy: $H(P) = \mathbb{E}_{x \sim P} [- \log P(x)].$  More diverse —> higher entropy.

<aside>
➡️

### ➜ Interpretation

Most of the RL algorithms only use $r_t$ to optimize, but SAC addsthe entropy term in the target.

SAC tries to find a policy that is both

- **reward-seeking** (high return)
- **stochastic and exploratory** (high entropy).

This means the agent not only learns *what to do*, but also *how uncertain it can be* — it keeps policies diverse until it’s really confident.

</aside>

### SAC Training Flow

### (1) **Interact with the environment continuously**

At every step:

- Observe state $s_t$
- Sample action $a_t \sim \pi_\phi(a|s_t)$
- Execute $a_t$, get reward $r_t$ and next state $s_{t+1}$
- Store transition in **replay buffer** $D = \{(s_t,a_t,r_t,s_{t+1},done_t)\}$

So SAC never stops after an episode — it keeps collecting and updating *asynchronously*.

---

### (2) **Sample random minibatches** from the replay buffer

At each training step (often **every environment step**):

$(s_t, a_t, r_t, s_{t+1}, done_t) \sim D$

Then you compute targets and update the networks.

---

### (3) **Critic (Q-function) update**

SAC uses **two critics** $Q_{\theta_1}, Q_{\theta_2}$ to avoid overestimation.

Target:

$y_t = r_t + \gamma(1 - done_t)\,
\Big( \min_i Q_{\bar\theta_i}(s_{t+1}, a'_{t+1})
      - \alpha \log \pi_\phi(a'_{t+1}|s_{t+1})
\Big),$

where $a'_{t+1} \sim \pi_\phi(\cdot|s_{t+1})$

Critic loss:

$L_Q = \mathbb{E}\big[(Q_{\theta_i}(s_t,a_t) - y_t)^2\big].$

---

### (4) **Actor (policy) update**

Minimize:

$L_\pi = 
\mathbb{E}_s \big[ \alpha \log \pi_\phi(a|s)
                   - Q_{actor}(s,a)
            \big],$

where $a \sim \pi_\phi(a|s)$, $Q_{actor}(s,a) = \min\{Q_{\theta_1}(s,a), Q_{\theta_2}(s,a)\}$.

👉 This means the actor is encouraged to choose actions that:

- have **high Q-value** (good performance),
- and **high entropy** (diverse, exploratory).

So it’s both exploitation and exploration *in one term*.

---

### (5) **Temperature (α) update** (important)

SAC automatically tunes the entropy weight α by minimizing:

$L_\alpha = \mathbb{E}_{a\sim\pi_\phi} \big[
  -\alpha (\log \pi_\phi(a|s) + \bar{\mathcal{H}})
\big],$

so the agent maintains a target entropy level $\bar{\mathcal{H}}$ (how “stochastic” we want the policy to be).

---

### (6) **Target network update**

Just like DDPG/TD3:

$\bar\theta_i \leftarrow \tau \theta_i + (1 - \tau)\bar\theta_i,$

where τ≈0.005 is the Polyak averaging rate.

**Main Updates:** 

Two critics (like TD3):

$y = r + \gamma \min_i Q_{\bar\theta_i}(s', a'), \quad a' \sim \pi_\phi(a'|s')$

Actor loss:

$L_\pi = \mathbb{E}_s [\alpha \log \pi_\phi(a|s) - Q_\theta(s,a)].$

It encourages actions that both have **high Q** and **high entropy**.

Entropy temperature $\alpha$ can be **learned automatically** — balancing exploration and exploitation adaptively.

## 2. PPO - Proximal Policy Optimization

**Goal**

Learn a **stochastic policy** $\pi_\theta(a|s)$ that maximizes expected return while avoiding overly large policy updates.

### 1. Core idea

---

Instead of doing one big policy-gradient step (which can destabilize training), PPO keeps the new policy close to the old one by **clipping the probability ratio**:

$r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\text{old}}(a_t|s_t)}.$

---

### 2. PPO Loss

**(a)** **Actor (Policy) Loss – Clipped Surrogate**

$L_{\text{actor}} =
\mathbb{E}_t \Big[
\min \big(
r_t(\theta)\, \hat{A}_t,\;
\text{clip}(r_t(\theta), 1 - \epsilon, 1 + \epsilon)\, \hat{A}_t
\big)
\Big],$

- $\hat{A}_t$: advantage estimate (from critic, often via GAE)
- $\epsilon$: clip range (typically 0.1–0.2)
- The `min` ensures you take the smaller gain between the unclipped and clipped ratio, preventing the policy from changing too much.

---

**(b) Critic (Value Function) Loss**

$L_{\text{critic}} =
\mathbb{E}_t \big[
(V_\phi(s_t) - R_t^{\text{target}})^2
\big],$

- $V_\phi(s_t)$: critic’s prediction of return
- $R_t^{\text{target}} = \hat{A}_t + V_\phi(s_t)$ (or Monte-Carlo return)
- It’s just a **mean-squared error** loss — no clipping here.
- Updates the critic to better approximate the expected return.

---

**(c)** **Entropy Bonus (for exploration)**

$L_{\text{entropy}} = 
\mathbb{E}_t [ \mathcal{H}(\pi_\theta(\cdot|s_t)) ],$

- $\mathcal{H}(\pi) = -\int \pi(a|s)\log \pi(a|s)$
- Encourages the policy to remain stochastic early on (avoid premature convergence).

---

### 3. Combined PPO Objective

PPO minimizes the **negative** of total objective:

$L_{\text{total}}(\theta, \phi) =
- L_{\text{actor}}
+ c_v\, L_{\text{critic}}
- c_e\, L_{\text{entropy}},$

with weighting constants, e.g.

$c_v = 0.5$, $c_e = 0.01$.

---

### 4. Training Loop (conceptual)

1. **Collect rollout** using old policy $\pi_{\text{old}}$.
2. Compute **advantages** $\hat{A}_t$ and **targets** $R_t^{\text{target}}$.
3. For a few epochs:
    - Recompute $r_t(\theta)$
    - Compute actor, critic, entropy losses
    - Backpropagate total loss
4. Update parameters $\theta, \phi$.
5. Replace old policy with new one.

please generate some train and test data for knn (plain python)

| Feature | PPO | SAC |
| --- | --- | --- |
| **Policy type** | On-policy (π_old vs π_new) | Off-policy (replay buffer) |
| **Data usage** | Each batch used once (must recollect) | Reuse past transitions many times |
| **Update frequency** | After rollout batch (e.g. every 2k steps) | Continuously (every step or multiple times per step) |
| **Efficiency** | Lower (throw away data) | Much higher (sample reuse) |
| **Exploration** | Entropy *bonus* in objective | Entropy *maximization* as core principle |