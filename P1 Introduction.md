## **Terminology in Context**

1. **Bootstrapping**
    - **Stats:** resampling method.
    - **RL:** using existing estimates to form new targets.
2. **Return** =  cumulative (possibly discounted) sum of rewards from a time step.
3. **Backup** = operation of updating an estimate by looking “back” at successor states (e.g. Bellman backup).
4. **Trajectory** = sequence of $(S_t, A_t, R_{t+1})$ tuples from start until termination.
5. **Prediction** = approximating the return under a fixed policy.
6. **Control =** improving the policy toward optimality. (i.e. prediction + policy improvement).
----

# Chapter 1 - Introduction
### Concepts:
- **policy**: the learning agent’s way of behaving at a given time.
- **reward signal**: the goal of a reinforcement learning problem. On each time step, the environment sends to the reinforcement learning agent a single number called the **reward**. The agent’s sole objective is to maximize the total reward it receives over the long run.
- **value function**: the **value** of a state is the total amount of reward an agent can expect to accumulate over the future, starting from that state. Whereas rewards determine the immediate, intrinsic desirability of environmental states, values indicate the long-term desirability of states after taking into account the states that are likely to follow and the rewards available in those states.
    
    > *For example, a state might always yield a low immediate reward but still have a high value because it is regularly followed by other states that yield high rewards.*
    > 
- **model**: For example, given a state and action, the model might predict the resultant next state and next reward.