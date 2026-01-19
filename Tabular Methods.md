# Chapter 2 - Multi-armed Bandits

## Activation-value Selection Methods

### 1. Greedy
$$Q_t(a) \doteq \frac{\text{sum of rewards when $a$ taken prior to $t$}}{\text{number of times $a$ taken prior to $t$}} = \frac{\sum_{i=1}^{t-1} R_i \cdot \mathbb{1}_{A_i=a}}{\sum_{i=1}^{t-1} \mathbb{1}_{A_i=a}},$$

the greedy action selection is (to maximize the expectation) $A_t \doteq \arg\max_a Q_t(a)$.

near-greedy: In an **ε-greedy** method, the agent behaves greedily with probability 1-**ε** (i.e., it picks the action with the highest value), but **occasionally** (with probability ε), it selects an action randomly, regardless of the current value estimates.

to reduce memory while using sample-average action value estimation

(n denotes that it has been selected for  times)

-> $Q_{n+1} = \sum_{i=1}^n R_i= Q_n + \frac{1}{n}[R_n -Q_n]$

### 2.  **ε-Greedy**

![image.png](image.png)

so for non-stationary case (where the step-size parameter $\alpha \in [0, 1)$ is a constant):

$Q_{t+1} = Q_t + \alpha \left( R_t - Q_t \right)= (1 - \alpha)^t Q_1 + \sum_{i=1}^{t} \alpha (1 - \alpha)^{t - i} R_i$

only apply to the chosen a, for the others $Q_{t+1} = Q_t$

- In the **non-stationary case**, the update uses a **fixed step size α** that doesn't depend on the number of times the action was chosen. What matters is **time**, not count — because the environment **may change over time**, and the agent needs to **respond to recent changes**.

compared with sample-average:

- Recent rewards have **more influence**.
- Old information is **exponentially faded out**.
- The agent can **adapt faster** to changes in the environment.

for non-constant step-size,

$Q_{t+1} = \left( \prod_{k=1}^{t} (1 - \alpha_k) \right) Q_1 + \sum_{i=1}^{t} \left[ \alpha_i \prod_{j=i+1}^{t} (1 - \alpha_j) \right] R_i$

### 3. Upper-Confidence-Bound Action Selection (UCB)

$A_t \doteq \arg\max_a \left[ Q_t(a) + c \sqrt{\frac{\ln t}{N_t(a)}} \right]$
**Intuition:**

- The term after c is called the **exploration bonus**.
- If an action a hasn't been tried much (small Nt(a)), the bonus is large → **encourages trying it**.
- As Nt(a) increases, the bonus shrinks → agent trusts the estimate Qt(a) more.
- The formula balances:
    - **Exploitation**: pick actions with high Qt(a)
    - **Exploration**: try actions with high uncertainty

---

### Gradient Bandit Algorithms

Considering a numerical preference for each action, 

- **Soft-max selection**

$\pi_t(a) = \frac{e^{H_t(a)}}{\sum_{b=1}^{k} e^{H_t(b)}}$

- **Preference Update Rule**

 *(with baseline  $\bar{R}_t$, the average of all rewards up through and including time t)*

For the selected action $A_t = a$:

$H_{t+1}(a) = H_t(a) + \alpha (R_t - \bar{R}_t) (1 - \pi_t(a))$

For all other actions b≠a:

$H_{t+1}(b) = H_t(b) - \alpha (R_t - \bar{R}_t) \pi_t(b)$

# Chapter 3 - Finite Markov Decision Process (MDP)

### 0. Markov Decision Process (MDP)

A **Markov Decision Process (MDP)** models the interaction between an agent and an environment over discrete time steps   $t = 0, 1, 2, \dots$   . At each time step:

- The agent observes a **state**   $S_t \in \mathcal{S}$  ,
- Chooses an **action**   $A_t \in \mathcal{A}(S_t)$   ,
- Receives a **reward**   $R_{t+1} \in \mathcal{R}$ ,
- And transitions to the next state   $S_{t+1} \in \mathcal{S}$  .

A sequence of states, actions, and rewards forms a **trajectory**:
$S_0, A_0, R_1, S_1, A_1, R_2, S_2, A_2, \dots$
  

The **dynamics** of the environment are defined by the transition function:
$p(s', r \mid s, a) \doteq \Pr \{ S_t = s', R_t = r \mid S_{t-1} = s, A_{t-1} = a \},$
  
which gives the probability of moving to state   $s'$  and receiving reward  $r$  when action  $a$   is taken in state  $s$  .

The agent's goal is to maximize the **expected return.**

### 1. Returns>>

*Sum of the future rewards*

- **without** discount

$G_t = \sum_{k=0}^{\infty} R_{t+k+1}$

- **with** discount $\gamma \in [0, 1)$

$G_t = \sum_{k=0}^{\infty} \gamma^k R_{t+k+1} = R_{t+1} + \gamma G_{t+1}$

### **Exercise**

**3.7 – Maze robot not learning**

You give +1 for escaping, 0 elsewhere, and treat it as episodic. But the agent doesn’t learn to escape.

What’s going wrong>>

- You only reward **success**, not progress.
- If the agent **never escapes**, it gets **all zero rewards**, and it **doesn’t know** which actions are better or worse.
- So the agent gets **no learning signal** from failure.

Fix>>

- Add small negative rewards per time step (e.g., −0.01) to encourage **faster** escape.
- This gives a **shaping signal** — incentive to try.

### 2. **State-Value Function** $v_\pi(s)$

> The expected return (total discounted future reward) when starting from state s, and following policy $\pi$.
> 

$v_\pi(s) \doteq \mathbb{E}\pi \left[ G_t \mid S_t = s \right] = \mathbb{E}\pi \left[ \sum_{k=0}^{\infty} \gamma^k R_{t+k+1} \,\middle|\, S_t = s \right]$

### 3. **Action-Value Function** $q_\pi(s, a)$

> The expected return **starting** from state s, taking action a, and then following policy π.
> 

$q_\pi(s, a) \doteq \mathbb{E}_\pi \left[ G_t \mid S_t = s, A_t = a \right] = \mathbb{E}_\pi \left[ \sum_{k=0}^{\infty} \gamma^k R_{t+k+1} \,\middle|\, S_t = s, A_t = a \right]$

> **Policy function $\pi(s)$**: the action to choose at state $s$
> 

### Exercises

**3.11: Expected value of  $R_{t+1}$**

> If the current state is $S_t$, and actions are selected according to stochastic policy $\pi$, what is $\mathbb{E}[R_{t+1}]$ in terms of $\pi$ and the 4-argument transition function $p(s', r \mid s, a)$?
> 

$\mathbb{E}[R_{t+1} \mid S_t = s] = \sum_{a} \pi(a \mid s) \sum_{s', r} p(s', r \mid s, a) \cdot r$

**3.12: $v_{\pi}$ in terms of $q_{\pi}$ and $\pi$** 

> Express the value function using the action-value function and the policy.
> 

$v_\pi(s) = \sum_{a} \pi(a \mid s) \cdot q_\pi(s, a)$

**3.13: $q_{\pi}$ in terms of  $v_{\pi}$ and the four-argument** $p$

> Express the action-value function using the transition function, policy, and value function.
> 


$$
\begin{align}
q_\pi(s, a) 
&= \mathbb{E}_\pi \left[ R_{t+1} \mid S_t = s, A_t = a \right]+ \gamma \mathbb{E}_\pi \left[ G_{t+1} \mid S_t = s, A_t = a \right]\nonumber\\
&= \sum_{s', r} p(s', r \mid s, a) \left[ r + \gamma v_\pi(s') \right]\nonumber
\end{align}
$$


**Bellman Equation**

$$
\begin{aligned}
v_\pi(s)
&\doteq \mathbb{E}_\pi \left[ G_t \mid S_t = s \right] \\
&= \mathbb{E}_\pi \left[ R_{t+1} + \gamma G_{t+1} \mid S_t = s \right] \\
&= \sum_a \pi(a \mid s) \sum_{s'} \sum_r p(s', r \mid s, a)
   \left[ r + \gamma \mathbb{E}_\pi \left[ G_{t+1} \mid S_{t+1} = s' \right] \right] \\
&= \sum_a \pi(a \mid s) \sum_{s', r} p(s', r \mid s, a)
   \left[ r + \gamma v_\pi(s') \right],
\quad \forall s \in \mathcal{S}
\end{aligned}
$$


### **4. Optimal Policies and Optimal Value Functions**

- **Optimal state-value function** $v_\ast$: $v_\ast(s) \doteq \max_\pi v_\pi(s)$

- **Optimal action-value function** $q_\ast$:: $q_\ast(s, a) \doteq \max_\pi q_\pi(s, a)$

- **Bellman Optimality Equation for** $q_\ast$: $q_\ast(s, a) = \mathbb{E} \left[ R_{t+1} + \gamma v_\ast(S_{t+1}) \mid S_t = s, A_t = a \right]$

**Optimal value functions**
$$
\begin{align}v_\ast(s) &= \max_{a \in \mathcal{A}(s)} q_{\pi_\ast}(s, a) \nonumber\\&= \max_a \mathbb{E}_{\pi_\ast} \left[ G_t \mid S_t = s, A_t = a \right] \nonumber\\&= \max_a \mathbb{E}_{\pi_\ast} \left[ R_{t+1} + \gamma G_{t+1} \mid S_t = s, A_t = a \right] \nonumber\\&= \max_a \mathbb{E} \left[ R_{t+1} + \gamma v_\ast(S_{t+1}) \mid S_t = s, A_t = a \right] \nonumber\\&= \max_a \sum_{s', r} p(s', r \mid s, a) \left[ r + \gamma v_\ast(s') \right]\nonumber\end{align}
$$

### **Exercises**

**3.25** 
$v_\ast(s) = \max_{a} q_\ast(s, a)$

**3.26**
$q_\ast(s, a) = \sum_{s', r} p(s', r \mid s, a) \left[ r + \gamma v_\ast(s') \right]$

**3.27**
$\pi_\ast(s) = \arg\max_{a} q_\ast(s, a)$

**3.28**
$\pi_\ast(s) = \arg\max_{a} \sum_{s', r} p(s', r \mid s, a) \left[ r + \gamma v_\ast(s') \right]$

**3.29 - Rewrite the Bellman equations for**:
1.  $v_\pi(s)$ in terms of 3-arg $p(s' \mid s, a)$ and 2-arg reward $r(s,a)$:
$v_\pi(s) = \sum_a \pi(a \mid s) \left[ r(s, a) + \gamma \sum_{s'} p(s' \mid s, a) v_\pi(s') \right]$

2.  $q_\pi(s, a)$:
$q_\pi(s, a) = r(s, a) + \gamma \sum_{s'} p(s' \mid s, a) \sum_{a'} \pi(a' \mid s') q_\pi(s', a')$

3. $v_\ast(s)$
$v_\ast(s) = \max_a \left[ r(s, a) + \gamma \sum_{s'} p(s' \mid s, a) v_\ast(s') \right]$

4. $q_\ast(s, a)$
$q_\ast(s, a) = r(s, a) + \gamma \sum_{s'} p(s' \mid s, a) \max_{a'} q_\ast(s', a')$

> *As we discussed above, even if we have a complete and accurate model of the environment’s dynamics, it is usually not possible to simply compute an optimal policy by solving the Bellman optimality equation.*
> 

# Chapter 4 - Dynamic Programming

## Policy Evaluation

To compute the state-value function $v_\pi$ for an arbitrary policy $\pi$.

The relation ship is given in the Bellman equation.

But for large state spaces, solving this directly is tedious, so we use **iteration**:
1. Start with an arbitrary guess $v_0$ (terminal states fixed at 0).
2. Update repeatedly using the Bellman equation until convergence.

Update rule:
$$
\begin{align}
v_{k+1}
&=\mathbb{E}_\pi [R_{t+1} + \gamma v_k(S_{t+1})|S_t = s] \nonumber\\
&= \sum_{a} \pi(a \mid s) \sum_{s', r} p(s', r \mid s, a) \left[ r + \gamma \, v_k(s') \right]\nonumber
\end{align}
$$

The pseudocode that sweep over different s:

![image.png](image%201.png)

## Policy Improvement

**Action-value under π**
$q_\pi(s,a) = \mathbb{E}\left[ R_{t+1} + \gamma V_\pi(S_{t+1}) \mid S_t = s, A_t = a \right]$

Now make a **greedy** policy
$\pi'(s) \in \arg\max_a \; q_\pi(s,a)$,

**Policy Improvement Theorem:** this choice never makes things worse:
$v_{\pi'}(s) \ge v_\pi(s) \quad \forall s$,

with strict > somewhere if the argmax is unique and π wasn’t already greedy.

> *Intuition: if you know the long‑term value of each action under π, picking the best one in each state cannot reduce the return.*
> 

## Policy Iteration:

Alternate **evaluate** and **improve** until the policy stops changing.

**Policy Evaluation (Bellman expectation for $V_\pi$**: $V_\pi(s) = \sum_a \pi(a \mid s) \sum_{s',r} p(s',r \mid s,a) \left[ r + \gamma V_\pi(s') \right]$

**Policy Iteration (improvement step in model form)**: $\pi_{k+1}(s) \in \arg\max_a \sum_{s',r} p(s',r \mid s,a) \left[ r + \gamma V_{\pi_k}(s') \right]$

![image.png](image%202.png)

*In finite MDPs, this **converges in finitely many steps** to an **optimal policy***

---

## Value Iteration

- We don’t need **exact** $V_\pi$ to pick the same greedy action we’d pick with the exact one.
- As long as our current $V$  is “close enough” to the real $V_\pi$, the greedy step will still choose the optimal action for that policy.
- The extreme case — **one sweep per outer loop** — merges evaluation and improvement into a single step.

![image.png](image%203.png)

## Asynchronous Dynamic Programming

In asynchronous DP:

- Update states one-by-one,
- An updated state can immediately influence the next state’s computation in the **same iteration**,
- We don’t need to visit states in a fixed sequence

We have a 3-state MDP $S = \{A,B,C\}$ and deterministic transitions:

$$
A \xrightarrow[]{a} B \quad \text{(reward } 5\text{)}
B \xrightarrow[]{a} C \quad \text{(reward } 2\text{)}
C \xrightarrow[]{a} A \quad \text{(reward } 0\text{)}
$$

The Bellman optimality equation is:

$v(s) \gets \max_a \left[ r(s,a) + \gamma v(s') \right]$

---

**Synchronous update example**

Iteration 1:

$$
v(A) \gets 5 + v_{\text{old}}(B)\\
v(B) \gets 2 + v_{\text{old}}(C)\\
v(C) \gets 0 + v_{\text{old}}(A)
$$

Iteration 2:

Repeat the above for all states again using the updated values from iteration 1.

---

**Asynchronous update example**

Start with:

$v(A) = v(B) = v(C) = 0$

Step 1:

$v(A) \gets 5 + v(B) = 5$

Step 2:

$v(B) \gets 2 + v(C) = 2$

Step 3:

$v(A) \gets 5 + v(B) = 5 + 2 = 7$

And so on.

---

## Generalized Policy Iteration

*We use the term generalized policy iteration (GPI) to refer to the general idea of letting policy-evaluation and policy improvement processes interact, independent of the granularity and other details of the two processes.*

## Efficiency

If we ignore a few technical details, then the (worst case) time DP methods take to find an optimal policy is polynomial in the number of states and actions. If $n$ and $k$  denote the number of states and actions, this means that a DP method takes a number of computational operations that is less than some polynomial function of n and $k$. A DP method is guaranteed to find an optimal policy in polynomial time even though the total number of (deterministic) policies is $k^n$.

---

***Summary***

- Policy evaluation refers to the (typically) iterative computation of the value functions for a given policy.
- Policy improvement refers to the computation of an improved policy given the value function for that policy.

Putting these two computations together, we obtain policy iteration and value iteration, the two most popular DP methods. Either of these can be used to reliably compute optimal policies and value functions for finite MDPs given complete knowledge of the MDP.

# Chapter 5 - Monte Carlo Methods

- Do not assume complete knowledge of the environment,
- Requires only ***experience*** —sample sequences of states, actions, and rewards from actual or simulated interaction with an environment.
- Although a model is required, the model need only generate **sample transitions**, not the complete probability distributions of all possible transitions that is required for dynamic programming (DP).

Suppose we want to estimate $v_\pi(s)$ (the value of a state $s$ under policy $\pi$). Giving a set of episodes obtained by following $\pi$ and passing through $s$. Each occurrence of state $s$ in an episode is called a visit to $s$. Then we can define>

- The ***first visit*** to $s$: the first time $s$ is visited in an episode.
- Then ***first visit MC method**  (**unbiased**)* **:**  is a way to estimate the value function for a given policy $\pi$ by averaging actual returns from sampled episodes, but **only using the first time a state appears in each episode**.

We want: $v_\pi(s) = \mathbb{E}_\pi \left[ G_t \mid S_t = s \right]$, where $G_t$ is the return from time $t$ onward in the episode.

In each episode:

1. Follow the policy  $\pi$ from some starting state until the episode ends.
2. For each state $s$ that appears in the episode, **find the first time step** $t$ at which $s$ is visited.
3. Compute the return $G_t$ from that first occurrence to the end of the episode.
4. Record $G_t$ in a list for state $s$.
5. At the end (or as you go), estimate $v_\pi(s)$ as the **average** of all these first-visit returns.

![image.png](image%204.png)

---

### Example

Suppose we run a policy in an episodic gridworld, and an episode looks like:

$S_0 = A, \quad S_1 = B, \quad S_2 = C, \quad S_3 = B, \quad S_4 = \text{Terminal}$

Rewards: $R_1 = 0, \; R_2 = 1, \; R_3 = -1, \; R_4 = 0$

Discount: $\gamma = 1$

First-visit times:

- $A$: $t=0$, $G_0 = 0 + 1 + (-1) + 0 = 0$
- $B$: first at $t=1$, $G_1 = 1 + (-1) + 0 = 0$ (ignore $B$ at $t=3$)
- $C$: first at $t=2$, $G_2 = -1 + 0 = -1$

We’d add these returns to our record for $A, B, C$ and **average over many episodes**.

---

- **Estimation of Action Values**

Under the given $\pi$ approximate the action-value function.

---

## Monte Carlo Control

### **Key: Generalized Policy Iteration (GPI)**

- Maintain both:
    - An approximate **policy** $\pi$
    - An approximate **action-value function** $Q$
- Alternate between:
    1. **Policy evaluation**: use MC to estimate $q_\pi(s,a)$ for the current π\piπ
    2. **Policy improvement**: update $\pi$ to be **greedy** w.r.t. the current $Q$
- These steps run repeatedly; each step changes the target for the other, but together they converge toward optimal policy and value function.

---

### **Monte Carlo version of Policy Iteration**

Start from some policy $\pi_0$:

$\pi_0 \xRightarrow{\text{E}} q_{\pi_0} \xRightarrow{\text{I}} \pi_1 \xRightarrow{\text{E}} q_{\pi_1} \xRightarrow{\text{I}} \pi_2 \ \dots \ \xRightarrow{\text{I}} \pi_\ast \xRightarrow{\text{E}} q_\ast .$

- **E** = complete policy evaluation via MC estimation of $q_\pi$
- **I** = complete policy improvement by making $\pi$ greedy w.r.t. $Q$

---

### **Greedy policy**

Given $q(s,a)$, the greedy policy is:

$\pi(s) \doteq \arg\max_a q(s,a)$

This picks the action with the highest estimated return from each state.

No model is required because $q(s,a)$ is learned directly from **experience**.

---

### **Assumptions here (Not feasible)**

- Infinite episodes (enough data for convergence)
- **Exploring starts** — every $(s,a)$ pair has a nonzero chance to start an episode, ensuring all state–action pairs are visited.

![image.png](image%205.png)

***Remark***: 

This is inefficient because for each state–action pair, it maintains a list of all returns and repeatedly calculates their mean. It would be more efficient to only maintain the mean and a count like we introduced in Chapter 2. 

Also it’s not feasible since each episode begins from a **randomly chosen** state–action pair with **nonzero probability for all** pairs (thus the probability of being visit infinitely is guaranteed for every pair ). But this is unrealistic in many real problems — you often can’t start in arbitrary  $(s,a).$

### >>On policy MC

- **Episode start**: start from whatever the environment naturally gives you (initial state distribution).
- **Exploration**: ensure every action has nonzero probability under the current policy — typically use an **$\varepsilon$-soft policy**: $\pi(a|s) \ge \frac{\varepsilon}{|A(s)|}$ for all actions $a$.
- **Policy improvement**: move toward greedy **but keep** $\varepsilon$-softness (so exploration continues).

![image.png](image%206.png)

- **Advantage**:
    - Works in realistic environments where you can’t choose starting state/action.
- **Drawback**:
    - Policy never becomes fully greedy — it keeps a small amount of randomization.
    

Now we only achieve the best policy among the "-soft policies, but on the other hand, we have eliminated the assumption of exploring starts.

## Off-policy Prediction via Importance Sampling

We have **two policies**:

- **Target policy** $\pi$ → the one we *want to evaluate* (find $v_\pi(s)$)
- **Behavior policy** $b$ → the one we *actually follow* to collect episodes

In this case we say that learning is from data “off” the target policy, and the overall process is termed off-policy learning.

### Importance sampling ratio

For one full episode starting at time $t$:

$\rho_{t:T-1} = \prod_{k=t}^{T-1} \frac{\pi(A_k \mid S_k)}{b(A_k \mid S_k)}$

- If $b$ and $\pi$ are the same → ratio = 1
- If they differ → ratio > 1 or < 1 depending on the likelihoods
- If $b$ takes an action that $\pi$ would ***never***  take → ratio = 0 (episode useless for $\pi$)

### Estimating $v_\pi(s)$

For each time you see state $s$ in episodes generated by $b$:

1. Compute $G_t$ = actual return from that state onward
2. Multiply it by the ratio $\rho_{t:T-1}$
3. Average over all such weighted returns (unstable)

$v_\pi(s) \approx \frac{\sum \rho_{t:T-1} G_t}{\text{\# of samples}}$

(or weighted version to reduce variance —> faster convergence)

$v_\pi(s) \approx \frac{\sum \rho_{t:T-1} G_t}{\sum \rho_{t:T-1}}$

We need only consider episodes that involve some number (possibly zero) of left actions that transition back to the nonterminal state, followed by a left action transitioning to termination. All of these episodes have a return of 1, so the G0 factor can be ignored. To get the expected square we need only consider each length of episode, multiplying the probability of the episode’s occurrence by the square of its importance-sampling ratio, and add these up:

## Incremental Implementation

Without storing the full returns.

- **Ordinary importance sampling**
    - Just scale the returns $G$ by the importance ratio ρ\rhoρ and average them.
    - You can directly use the **incremental average** update from Ch. 2 :
        
        $V \leftarrow V + \frac{1}{n}( \rho G - V )$
        
        (a average over all samples → incrementally add each term one by one)
        
        (or constant step size for non-stationary problems).
        
- **Weighted importance sampling** (focus here)
    - Estimator formula:
        
        $V_n = \frac{\sum_{k=1}^{n-1} W_k G_k}{\sum_{k=1}^{n-1} W_k}$
        
        where $W_k$ is the weight (importance ratio) for return $G_k$.
        
    - Incremental update:
        
        $V_{n+1} = V_n + \frac{W_n}{C_n} \big[ G_n - V_n \big]$
        
        where:
        
        - $C_n$ = cumulative sum of weights $W$ up to step $n$,
        - $C_{n} \leftarrow C_n + W_{n+1}$,  $C_0 = 0$.
    

## Off-policy Monte-Carlo Control

![image.png](image%207.png)

A potential problem is that this method learns only from the tails of episodes, when all of the remaining actions in the episode are greedy. If nongreedy actions are common, then learning will be slow, particularly for states appearing in the early portions of long episodes. Potentially, this could greatly slow learning.

# Chapter 6 - Temporal-Difference Methods

## TD(0)

**TD(0)** (one-step temporal-difference learning), the simplest TD method.

- Monte Carlo (MC) must wait until the end of an episode to compute the full return $G_t$ and update $V(S_t)$.
- TD(0) updates $V(S_t)$ **immediately** after seeing the reward $R_{t+1}$ and the next state $S_{t+1}$.
- The target for TD(0) is:  $R_{t+1} + \gamma V(S_{t+1})$
- This allows **online** learning without waiting for episode termination.

**Update rule>>**

$V(S_t) \leftarrow V(S_t) + \alpha \left[ R_{t+1} + \gamma V(S_{t+1}) - V(S_t) \right]$

![image.png](image%208.png)

**Batch Updating >>**

Instead of updating $V(S_t)$ immediately after each step (online update), you **collect all transitions** from a batch of episodes first, and then update the value function repeatedly until it is consistent with that batch.

## Sarsa

— on policy TD control method.

**S**tate, **A**ction, **R**eward, **S**tate, **A**ction.

- In control, instead of estimating only state values $v_\pi(s)$, we estimate **action values** $q_\pi(s,a)$ for the current policy $\pi$
- For **on-policy methods**, we update $q_\pi(s,a)$ based on the actions actually taken by the behavior policy $\pi$.
- The update is based on **TD(0)** logic, but applied to **state–action pairs** instead of just states.

**Key idea:**

- An episode is a sequence: $S_t, A_t, R_{t+1}, S_{t+1}, A_{t+1}, R_{t+2}, \dots$
- The TD update for action values is:

$Q(S_t, A_t) \;\leftarrow\; Q(S_t, A_t) + \alpha \left[ R_{t+1} + \gamma Q(S_{t+1}, A_{t+1}) - Q(S_t, A_t) \right]$

- This rule uses **every quintuple** $(S_t, A_t, R_{t+1}, S_{t+1}, A_{t+1}$) observed in the episode.

![image.png](image%209.png)

**Expected Sarsa**

$$
\begin{align}Q(S_t, A_t) &\leftarrow Q(S_t, A_t) + \alpha \Big[ R_{t+1}    + \gamma\, \mathbb{E}_{\pi}\!\big[\,Q(S_{t+1}, A_{t+1}) \mid S_{t+1}\,\big]    - Q(S_t, A_t) \Big] \nonumber\\&\leftarrow Q(S_t, A_t) + \alpha \Big[ R_{t+1}    + \gamma \sum_{a} \pi(a \mid S_{t+1})\, Q(S_{t+1}, a)    - Q(S_t, A_t) \Big]. \nonumber\end{align}
$$

## Q-learning

Off-policy TD control: the learned action-value function directly approximates $q^{*}$ , independent of the policy being followed. 

The update>>

$Q(S_t, A_t) \;\leftarrow\; Q(S_t, A_t) + \alpha \left[ R_{t+1} + \gamma Q(S_{t+1}, a) - Q(S_t, A_t) \right]$

compare with Sarsa: $\max_{a} Q(S_{t+1}, a)$ instead of  $Q(S_{t+1}, A_{t+1})$

![image.png](image%2010.png)

## Maximization Bias and Double Learning

$\max$ in Sarsa and Q-learning: might lead to a significant positive bias. 

**Example>> Maximum bias**

![image.png](image%2011.png)

The small MDP shown inset in Figure provides a simple example of how maximization bias can harm the performance of TD control algorithms. The MDP has two non-terminal states A and B. Episodes always start in A with a choice between two actions, left and right. The right action transitions immediately to the terminal state with a reward and return of zero. The left action transitions to B, also with a reward of zero, from which there are many possible actions all of which cause immediate termination with a reward drawn from a normal distribution with mean −0.1 and variance 1.0. Thus, the expected return for any trajectory starting with left is −0.1, and thus taking left in state A is always a mistake.

Nevertheless, our control methods may favor left because of maximization bias making B appear to have a positive value. Figure 6.5 shows that Q-learning with ε-greedy action selection initially learns to strongly favor the left action on this example. Even at asymptote, Q-learning takes the left action about 5% more often than is optimal at our parameter settings (ε = 0.1, α = 0.1, and γ = 1).

**Double learning**>>(double Q-learning)

Learn 2 independent estimates $Q_A$, $Q_B$.

Update one of the tables with prob 1/2:

- If we update $Q^A$:

$Q^A(S_t,A_t)\!\leftarrow\! Q^A(S_t,A_t) + \alpha\Big[
R_{t+1} + \gamma\, Q^B\!\big(S_{t+1},\, \arg\max_a Q^A(S_{t+1},a)\big) - Q^A(S_t,A_t)\Big].$

- If we update $Q^B$: swap $A$ and $B$.

(For **Double SARSA**—on-policy—you’d pick $A'\sim\pi$ at $S_{t+1}$ and evaluate with the *other*  table:

$R_{t+1}+\gamma\,Q^B(S_{t+1},A')$ when updating $Q^A$, and vice versa.)

![image.png](image%2012.png)

# Chapter 7 - n-step Bootstrapping

Monte Carlo methods perform an update for each state based on the entire sequence of observed rewards from that state until the end of the episode. The update of one-step TD methods, on the other
hand, is based on just the one next reward, **bootstrapping from the value of the state one step later as a proxy for the remaining rewards.**

 One kind of intermediate method>>  perform an update based on an intermediate number of rewards: more than one, but less than all of them until termination.

**E.g. n-steps TD methods** - For example, a two-step update would be based on the first two rewards and the estimated value of the state two steps later.
Similarly, we could have three-step updates, four-step updates, and so on. for the multi-step TD, 

![image.png](image%2013.png)

## **n-steps TD Prediction**

### Complete return (Monte Carlo target)

The **full return** from time $t$ until the end of the episode is 

$G_t \doteq R_{t+1} + \gamma R_{t+2} + \gamma^2 R_{t+3} + \cdots + \gamma^{T-t-1} R_T,$ where $T$ is the final time step of the episode.

This is what Monte Carlo methods use as the target.

---

### 1. One-step return (TD target)

***Plain Sarsa and Q-leaning are both 1-step return***

Instead of waiting until the end, we can bootstrap after 1 reward:

 $G_{t:t+1} \doteq R_{t+1} + \gamma V_t(S_{t+1}),$ 

where $V_t$ is our current estimate of the value function.

---

### 2. Two-step return

We can generalize this to 2 steps of real rewards, then bootstrap:

$G_{t:t+2} \doteq R_{t+1} + \gamma R_{t+2} + \gamma^2 V_{t+1}(S_{t+2}).$

Here the bootstrapped value $V_{t+1}(S_{t+2})$ replaces the rest of the return.

### 3. General n-step return

The **n-step return** is:

$G_{t:t+n} \doteq R_{t+1} + \gamma R_{t+2} + \cdots + \gamma^{n-1} R_{t+n} + \gamma^n V_{t+n-1}(S_{t+n}).$

- If $n = 1$, this reduces to the TD(0) target.
- If $n \to \infty$, this becomes the full Monte Carlo return.

### 4. n-step TD update rule

The value function is updated as

$V_{t+n}(S_t) \doteq V_{t+n-1}(S_t) + \alpha \Big[ G_{t:t+n} - V_{t+n-1}(S_t) \Big],$ $0 \leq t < T$.

This is called the **n-step TD algorithm**.

>>no changes at all are made during the first (n-1) steps of each episode.  To make up for that, an equal number of additional updates are made at the end of the episode, after termination and before starting the next episode.

![image.png](image%2014.png)

## n-step Sarsa

![image.png](image%2015.png)

# Chapter 8 - Planning and Learning with Tabular Methods

## Dyna-Q

• Dyna-Q: real samples **+ simulated samples from a learned model**, both updated with the **same Q-learning rule**.

### **Dyna-Q (hybrid)**

Combine Q-learning and ground truth planning by taking the simulated examples as known dynamic.

1. **Real step:**
    
    Update $Q$ using real experience (same as Q-learning).
    
2. **Model step:**
    
    Store transition $(s,a)\mapsto(r,s')$.
    
3. **Planning step (simulated experience):** 
    
    Sample $(\hat{s}, \hat{a})$ from the model, get $(\hat{r},\hat{s}')$, and apply the same Q-learning update:
    
    $Q(\hat{s},\hat{a}) \;\leftarrow\; Q(\hat{s},\hat{a}) + \alpha \Big[ \hat{r} + \gamma \max_{a'} Q(\hat{s}',a') - Q(\hat{s},\hat{a}) \Big].$
    

![image.png](image%2016.png)

**In practice:** 

Episode 1>>> no planning step, plain Q-learning

Episode 2+>>use the result from Episode 1 to perform several planning steps (e.g. 5, 10, 50, ..)

**How to implement**

1. **Real interaction (per time step):**
    - The agent takes an action in the real environment, observes $(s,a,r,s')$.
    - Perform a normal Q-learning update.
    - Store this transition in the model (memory).
2. **Planning (right after the real step):**
    - For $n$ times, sample some past $(\hat{s}, \hat{a})$ from the model.
    - Use the stored $(\hat{r}, \hat{s}')$ to do a Q-learning update as if it were real.
3. **Repeat** until the episode ends.

BUT>>

In **basic Dyna-Q**, when doing planning updates, you pick state–action pairs randomly from the model memory.

- This means you might waste time replaying transitions that don’t matter much right now.
- Example: If a reward has just been discovered, you’d like to propagate that reward quickly back through all the states that lead to it — not spend time updating some unrelated corner of the maze.

Solution>>**Prioritized Sweeping**

![image.png](image%2017.png)

Transferable?

![image.png](image%2018.png)

## Trajectory Sampling

In this section we compare two ways of distributing updates. The classical approach, from dynamic programming, is to perform sweeps through the entire state (or state–action) space, updating each state (or state–action pair) once per sweep. This is problematic on large tasks because there may not be time to complete even one sweep. In many tasks the vast majority of the states are irrelevant because they are visited only under very poor policies or with very low probability.

- **Dyna-Q:** planning is *local* : after a real step, you pick some stored state–action pairs and do one-step Q-learning updates.
- **Trajectory sampling:** planning is *global*: you simulate full rollouts from the model, often guided by the current policy, and update as if they were real.

- **Dyna:** replays individual learned transitions (local updates).
- **Trajectory sampling:** chains those learned transitions together to form full rollouts. In both cases, if you haven’t learned anything yet, the model is empty no planning is possible. But as soon as the model has some entries, you can begin trajectory sampling from states where you know at least one transition.

# Tabular Methods - Conclusion

**Prediction** — To get the value function.

**Control**      — To get the policy. 

- **Base methods:** TD(0), SARSA, Q-learning.
- **Variance/accuracy fixes:** Expected SARSA, Double Q-learning.
- **Longer horizons:** n-step, TD(λ).
- **Model-based:** Dyna-Q, Prioritized sweeping.

Once the state space grows (to infinity), we move to **function approximation** (deep RL).

### **1. Policy Evaluation (Prediction only)**

- Goal: estimate value of a fixed policy $\pi$.
- Methods:
    - **Monte Carlo (MC):** average returns after full episodes.
        - Pros: unbiased, simple.
        - Cons: need full episodes, high variance.
    - **TD(0):** bootstraps from next state’s value $V(S_{t+1})$.
        - Pros: online, lower variance.
        - Cons: biased.
    - **n-step TD:** interpolate between MC (n=episode) and TD(0) (n=1).
    - **TD(λ):** exponential averaging over all $n$-step returns.

---

### **2. Control (Learning a good policy)**

### **On-policy control**

- Learn while following the same policy you’re evaluating/improving.
- **SARSA (1-step TD control):**
    
    $Q(s,a) \gets Q(s,a) + \alpha \big( r + \gamma Q(s',a') - Q(s,a)\big)$
    
    → Learns value of the $\epsilon$-greedy policy actually followed.
    
- **Expected SARSA:** use expected value over actions instead of sampled $a'$.
    
    → Less variance, more stable.
    
- **n-step SARSA:** update using longer returns.
- **SARSA(λ):** λ-return version.

### **Off-policy control**

- Learn about a greedy/target policy while following a different (exploratory) behavior policy.
- **Q-learning:**
    
    $Q(s,a) \gets Q(s,a) + \alpha \big( r + \gamma \max_{a'} Q(s',a') - Q(s,a)\big)$
    
    → Off-policy, learns optimal policy directly.
    
- **Double Q-learning:** two Q-tables to reduce overestimation bias.

---

### **3. Adding a Model (Planning)**

- Learn a model of transitions & rewards, then update “as if” from imagination.
- **Dyna-Q:**
    - Mix real experience updates with simulated updates from the model.
- **Prioritized sweeping:**
    - Instead of random simulated updates, maintain a priority queue of states with large TD error → update them first.
    - Much more sample-efficient.

**UCB in Tabuler Methods**

So in your UCB rule you should really use

$\arg\max_a \Big[ Q(s,a) \;+\; c \sqrt{\tfrac{\ln N(s)}{N(s,a)}} \Big],$

where

- $N(s) = \sum_a N(s,a)$ = total visits to state s,
- $N(s,a)$ = visits to that action from that state,
- c = exploration coefficient.