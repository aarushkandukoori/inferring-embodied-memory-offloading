# When Should a Mind Lean on Its Body? A Resource-Rational Framework for Inferring Embodied Memory Offloading from Behavior

**Aarush Kandukoori** (Carnegie Mellon University) — Lead Student Author  
**Aditya Kandukoori** (Poolesville High School) — Co-Author

> **Status: early-stage research proposal.** No experimental results
> are claimed. We are actively seeking expert feedback.

## Abstract

Animals and artificial agents can hold task-relevant information in internal memory, or they can store it in the body and the environment, for example by keeping gaze or posture pointed at a remembered target. Recent work in computational neuroscience suggests that intelligent systems spread memory across both kinds of resources. It is still unclear how to tell from behavior alone which strategy an agent is using and what costs drive that choice. This early-stage proposal sets out a resource-rational framework in which an agent trades the metabolic or representational cost of precise internal memory against the motor and opportunity costs of embodied storage. We start with a solvable linear-Gaussian delayed-report task. In that task the best policy switches from internal to embodied storage at a closed-form critical delay, and we show which cost parameters can and cannot be identified from choices and report errors. We then outline how to extend the analysis to partially observable navigation tasks solved by recurrent reinforcement-learning agents, using inverse rational control to recover the costs. All planned experiments use clearly labeled synthetic data, and no results are reported. We are seeking expert feedback on the framing, the assumptions, and the identifiability analysis. AI tools (Claude) were used for literature synthesis, ideation, and draft preparation, and an AI review checked the draft before release; the authors take responsibility for all content.

## Introduction & Motivation

An agent that must act on information it saw earlier has at least two places to keep it. It can keep it **internally**, as a neural or recurrent-network state, which costs representational resources and decays over time. Or it can keep it **in the body or the world**, for example by keeping the eyes or body oriented toward a remembered location. This is often called cognitive offloading [risko2016] or deictic coding [ballard1997]. Embodied storage can be cheap and stable, but it occupies effectors that could be used for other things.

Recent work from Professor Pitkow and colleagues argues that intelligent systems distribute memory across internal and embodied resources, and that sensing strategies in mice depend on visual uncertainty and task demands. That raises a methodological question we think is still underexplored:

> **Given only behavior (actions, gaze or posture, and report errors), can we infer *which* memory strategy an agent uses and *what costs* make that strategy rational?**

This proposal is an **early-stage framework, not a finished study.** It has three parts:

1. A minimal resource-rational model [lieder2020, gershman2015] of the internal-versus-embodied memory tradeoff, with a closed-form solution.
2. An identifiability analysis that says which cost parameters can be recovered from which measurements.
3. A plan to scale the analysis to partially observable control tasks [kaelbling1998] solved by recurrent reinforcement-learning agents, where ground truth is known because we set the costs ourselves.

We are seeking feedback on whether this framing is useful and correct before building anything beyond the toy model.

## Related Work

**Probabilistic inference and uncertainty in the brain.** The Bayesian-brain view holds that neural systems represent and compute with uncertainty [knill2004]. Pitkow and Angelaki [pitkow2017] argue that inference in the brain is implemented by statistics flowing through redundant population codes. Our model treats internal memory precision as a quantity the agent can choose to pay for.

**Active sensing.** Yang, Lengyel and Wolpert [yang2016] showed that human eye movements during visual categorization approach the information-maximizing choice, which supports modeling gaze as part of a rational inference process. We extend that view from *gathering* information to *storing* it.

**Embodied and offloaded memory.** Ballard et al. [ballard1997] proposed that gaze acts as a pointer that binds task variables to locations in the world, which reduces internal memory load. Risko and Gilbert [risko2016] review cognitive offloading and find that people offload more when internal memory is costly or unreliable. To our knowledge these accounts are mostly qualitative. We aim for a model whose parameters can be fit and checked.

**Resource rationality and computational rationality.** Lieder and Griffiths [lieder2020] and Gershman, Horvitz and Tenenbaum [gershman2015] frame behavior as optimal under computational constraints. We adopt that frame and make the constraint an explicit, fitted cost.

**Partially observable control and learned agents.** POMDPs [kaelbling1998] are the standard formalism for acting under hidden state. Recurrent policies (LSTM [hochreiter1997]) trained with policy-gradient methods such as PPO [schulman2017] are a practical way to get agents whose internal memory we can constrain and probe directly.

## Proposed Framework

### 1. Minimal model: delayed report of a scalar location

A target location $x \in \mathbb{R}$ is observed once at $t=0$, which gives an initial estimate with error variance $\sigma_0^2$. After a delay of $T$ steps, the agent reports $\hat{x}$ and pays squared error $(\hat{x}-x)^2$. The agent commits to one of two strategies for the whole delay. This is a simplifying assumption that we discuss under Limitations.

**Internal storage.** The memory trace diffuses with per-step variance $\sigma_d^2$, which the agent chooses. Higher precision (smaller $\sigma_d^2$) costs $\kappa / \sigma_d^2$ per step, where $\kappa > 0$ is an internal-memory cost parameter. Expected total loss:

$$L_{\text{int}}(\sigma_d^2) = \sigma_0^2 + T\sigma_d^2 + T\,\frac{\kappa}{\sigma_d^2}.$$

Setting $\partial L_{\text{int}}/\partial \sigma_d^2 = T - T\kappa/\sigma_d^4 = 0$ gives $\sigma_d^{2*} = \sqrt{\kappa}$. The second derivative $2T\kappa/\sigma_d^6 > 0$ confirms this is a minimum. Substituting:

$$L_{\text{int}}^* = \sigma_0^2 + T\sqrt{\kappa} + T\sqrt{\kappa} = \sigma_0^2 + 2T\sqrt{\kappa}.$$

**Embodied storage.** The agent keeps an effector (gaze or body) pointed at its estimate. Readout adds a fixed pointing-noise variance $\sigma_p^2$ that does not grow with $T$. Holding the posture costs $c_e$ per step, which stands for both motor effort and the opportunity cost of an occupied effector:

$$L_{\text{emb}} = \sigma_0^2 + \sigma_p^2 + T c_e.$$

### 2. Critical delay

Embodied storage is preferred when $L_{\text{emb}} < L_{\text{int}}^*$:

$$\sigma_p^2 + T c_e < 2T\sqrt{\kappa} \iff T\,(2\sqrt{\kappa} - c_e) > \sigma_p^2.$$

- If $c_e \ge 2\sqrt{\kappa}$, internal storage is always preferred, because $\sigma_p^2 > 0$.
- If $c_e < 2\sqrt{\kappa}$, offloading is preferred for delays longer than

$$T^* = \frac{\sigma_p^2}{2\sqrt{\kappa} - c_e}.$$

This gives a testable qualitative prediction: **offloading should increase with delay**, and the switch point should move earlier when internal memory becomes more expensive (larger $\kappa$) or embodiment becomes cheaper (smaller $c_e$).

### 3. Identifiability from behavior

Suppose the available data are strategy choices and report errors across several delays.

- On internal-strategy trials, the error variance is $\sigma_0^2 + T\sigma_d^{2*} = \sigma_0^2 + T\sqrt{\kappa}$. This is linear in $T$: **the slope identifies $\sqrt{\kappa}$ and the intercept identifies $\sigma_0^2$.** The cost term $T\kappa/\sigma_d^2$ is paid by the agent but does not appear in the error.
- On embodied-strategy trials, the error variance is $\sigma_0^2 + \sigma_p^2$, which is flat in $T$. **With $\sigma_0^2$ known, this identifies $\sigma_p^2$.**
- The switch delay $T^*$, which can be estimated from choice frequencies, then identifies the embodiment cost: $c_e = 2\sqrt{\kappa} - \sigma_p^2 / T^*$.

By contrast, **choices alone identify only the ratio** $\sigma_p^2/(2\sqrt{\kappa}-c_e)$. Any parameter setting with the same $T^*$ predicts the same deterministic choices. This shows concretely why error data, or gaze-precision data, are needed alongside choice data.

### 4. Noisy choices and likelihood

To allow for variable behavior, we model the strategy choice with a softmax over expected losses at inverse temperature $\beta$:

$$P(\text{emb} \mid T) = \frac{1}{1 + \exp\big(-\beta\,[L_{\text{int}}^*(T) - L_{\text{emb}}(T)]\big)}.$$

Together with Gaussian report errors, this gives a full likelihood over $\theta = (\sigma_0^2, \kappa, \sigma_p^2, c_e, \beta)$, which can be fit by maximum likelihood or with a Bayesian posterior.

### 5. Extension to partially observable control

The toy model leaves out sequential decisions, partial commitment, and interactions between sensing and storage. We plan to embed the same tradeoff in a POMDP [kaelbling1998]. A simulated agent with a movable gaze (or heading) must remember a briefly shown goal while also collecting other cues that compete for the same effector. The agent's recurrent state has an explicit per-step penalty on its activity norm, or noise injected into it, as a stand-in for $\kappa$. Gaze-holding has a per-step cost $c_e$. Because we set $(\kappa, c_e)$ ourselves, we can test whether an inverse model, fit to the agent's behavior alone, recovers them. This is the same logic as inverse rational control, which infers an agent's internal model and costs from its actions.

## Methodology

### Phase 1: Toy model (analytic and simulated)

- Implement the closed-form model from the Proposed Framework and check the derivations numerically. For example, minimize $L_{\text{int}}$ by grid search and confirm $\sigma_d^{2*}=\sqrt{\kappa}$ and the predicted $T^*$.
- Generate synthetic trial data from known $\theta$ and fit $\theta$ by maximum likelihood.
- Run parameter-recovery sweeps that vary trial count, the range of delays, and $\beta$, with and without error data, to confirm the identifiability claims empirically.

### Phase 2: Learned agents in a POMDP

- Build a small grid-world or continuous 2D environment with a memory-guided goal and competing cues.
- Train recurrent agents (LSTM [hochreiter1997], PPO [schulman2017]) across a grid of internal-memory penalties and embodiment costs.
- Record which storage strategy each agent uses, measured by how long gaze stays near the goal and by how much goal information can be decoded from the recurrent state during the delay.
- Fit the inverse model to behavior only and compare the recovered costs with the true ones.

### Compute

The plan is sized for a laptop CPU or a single small cloud GPU. The environments are small and the agents have fewer than about $10^5$ parameters.

### Data statement

**All data in this project are synthetic and clearly labeled as such.** The repository will contain no animal, human, or neural recordings. Applying the method to real behavioral data, such as mouse active-sensing datasets, is a possible future step that would require collaborators who own that data. It is outside the scope of this proposal.

### AI Assistance Disclosure

AI tools (Claude) were used for literature synthesis, ideation, and draft preparation, and an AI review checked the draft before release. The authors take responsibility for all content, including the derivations and citations. These were checked by hand and will be checked again by code once implemented.

## Planned Evaluation & Baselines

**This section describes protocols only. No results exist yet.**

### Evaluation questions

1. **Parameter recovery (toy model).** How accurately is $\theta$ recovered as a function of trial count and delay range? Metric: relative error and posterior coverage of the true parameters across many synthetic datasets.
2. **Identifiability check.** Fit with choices only versus choices plus errors. We expect the choice-only fit to show a ridge along constant $T^*$. We will visualize the likelihood surface to confirm or refute this.
3. **Strategy prediction (learned agents).** Does the fitted model predict which strategy a held-out agent uses at each delay? Metric: held-out log-likelihood of strategy choices.
4. **Cost recovery (learned agents).** Do the recovered $(\kappa, c_e)$ preserve the rank order of the true training costs? Metric: Spearman correlation between recovered and true costs.

### Baselines (planned, to be implemented)

- **Internal-only model:** assumes all storage is internal ($c_e = \infty$). This tests whether the embodied option is needed to explain the behavior.
- **Embodied-only model:** the mirror case ($\kappa = \infty$).
- **Descriptive logistic regression:** predicts strategy from delay without any cost model. This tests whether the resource-rational structure adds predictive value beyond a curve fit.
- **Random policy:** a lower bound for strategy prediction.

### Controls

- Fit to data generated by a *misspecified* agent (for example, one that mixes strategies within a trial) to see how the inverse model fails.
- Run several random seeds for every trained agent and report the spread across seeds.

## Limitations & Open Questions

- **Commitment assumption.** The toy model makes the agent choose one strategy for the whole delay. Real agents likely mix strategies (a rough gaze plus a rough internal trace). A mixed strategy can only do as well as or better than pure ones, so the $T^*$ derived here may not describe real switching behavior exactly.
- **Cost functional forms.** The $\kappa/\sigma_d^2$ precision cost and the linear embodiment cost were chosen for tractability. Other forms, such as an information-theoretic cost, would change $T^*$. Which forms are biologically plausible is a question we would value expert input on.
- **Pointing noise may grow with time.** If postural drift makes $\sigma_p^2$ depend on $T$, the embodied strategy loses its flat error profile, and the identifiability argument must be redone.
- **Learned agents are not animals.** Recovering costs from RL agents only shows that the inverse method works when the model class is right. It says nothing about whether mice or humans use these costs.
- **Decoding as a memory measure.** Decoding goal information from recurrent states shows that the information is present, not that the agent uses it. Causal tests, such as perturbing the hidden state, may be needed.
- **Open question for the professor:** Is the internal-versus-embodied tradeoff better modeled as a choice between strategies, or as a single joint belief state whose sufficient statistics are partly carried by the body? The second option seems closer to the distributed-memory view but is harder to identify.

## References

- [kaelbling1998] Kaelbling et al., *Planning and acting in partially observable stochastic domains*, Artificial Intelligence 1998. https://doi.org/10.1016/S0004-3702(98)00023-X
- [knill2004] Knill et al., *The Bayesian brain: the role of uncertainty in neural coding and computation*, Trends in Neurosciences 2004. https://doi.org/10.1016/j.tins.2004.10.007
- [pitkow2017] Pitkow et al., *Inference in the Brain: Statistics Flowing in Redundant Population Codes*, Neuron 2017. https://doi.org/10.1016/j.neuron.2017.05.028
- [yang2016] Yang et al., *Active sensing in the categorization of visual patterns*, eLife 2016. https://doi.org/10.7554/eLife.12215
- [ballard1997] Ballard et al., *Deictic codes for the embodiment of cognition*, Behavioral and Brain Sciences 1997. https://doi.org/10.1017/S0140525X97001611
- [risko2016] Risko et al., *Cognitive Offloading*, Trends in Cognitive Sciences 2016. https://doi.org/10.1016/j.tics.2016.07.002
- [lieder2020] Lieder et al., *Resource-rational analysis: Understanding human cognition as the optimal use of limited computational resources*, Behavioral and Brain Sciences 2020. https://doi.org/10.1017/S0140525X1900061X
- [gershman2015] Gershman et al., *Computational rationality: A converging paradigm for intelligence in brains, minds, and machines*, Science 2015. https://doi.org/10.1126/science.aac6076
- [hochreiter1997] Hochreiter et al., *Long Short-Term Memory*, Neural Computation 1997. https://doi.org/10.1162/neco.1997.9.8.1735
- [schulman2017] Schulman et al., *Proximal Policy Optimization Algorithms*, arXiv 2017. https://arxiv.org/abs/1707.06347
