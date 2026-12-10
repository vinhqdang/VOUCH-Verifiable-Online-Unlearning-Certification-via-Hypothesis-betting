# Revision 2 plan (after the T-IFS desk rejection, T-IFS-30312-2026)

Not for resubmission yet. Address the three editorial comments.

## C1. Theoretical depth
- **T1, memorisation-weighted sharp evasion.** Leakage is g(r) = mu(r) s(r), with memorisation mu and the provider's skip fraction s. The hideable organic leakage equals the Neyman-Pearson power between the mu-weighted measures. This replaces the idealised h = 1 profile.
- **T2, multiplicative soundness.** Let c = exp(D_inf(Q||P)), where D_inf is the max-divergence of the organic distribution Q from the canary distribution P. Then the organic advantage is at most c times the canary advantage, for every provider with one-sided leakage. The TV bound is vacuous for mixtures; this one is not.
- **T3, minimax cohort size.** Certifying organic leakage below eps_o against canary-aware providers needs Theta(c^2 log(1/alpha) / eps_o^2) canary pairs:
  - the upper bound comes from VOUCH run at eps_o / c together with T2;
  - the lower bound comes from Wald plus the selective strategy attaining ratio c;
  - consequence: c = infinity makes certification impossible, while c = 1 makes it feasible with more canaries.
- **T4, power frontier.** For a given c, the maximal power is pi_Q / c + (1 - 1/c) mu*. It is attained only by spike-and-slab designs, P = Q / c + (1 - 1/c) D with D supported on argmax mu.
- The bounded-influence ladder is dropped (vacuous under selective unlearning). The certificate is stated at cohort level.

## C2. Practical mitigation
- Real-record paired canaries: pairs drawn from a pool of real records of the same population, with a fair coin per pair. This gives an exact null and needs no generator.
- The spike-and-slab design.
- The cohort-size answer to "powerless".

## C3. Breadth
- Canary schemes: secret-sharer random strings, copyright traps (Meeus et al.), VOUCH, semantic twins, real-record pairs, spike-and-slab.
- Real organic data: Enron e-mails (HuggingFace).
- Models: Pythia-410M and Pythia-1.4B. Unlearning: GA and NPO.
- An end-to-end selective provider for every scheme, plus the cohort-size scaling experiment.
