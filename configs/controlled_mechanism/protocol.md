# Controlled synthetic mechanism protocol

The controlled mechanism study is a synthetic simulation designed to isolate candidate screening and adaptive filtering-count behavior under known corruption schedules. It is not a full language-model training simulation.

For each synthetic preference pair, the simulator samples latent utilities, flips the observed preference label according to the schedule, and samples a reference-screening score `s_ref`. A candidate is considered low trust when `s_ref <= tau`.

For AdaPF-DPO in this controlled setting, the EMA state starts empty. On the first adaptive batch, the EMA is initialized to that batch's observed low-trust candidate fraction. On later batches, the EMA update is

```text
epsilon_hat_t = beta * epsilon_hat_{t-1} + (1 - beta) * low_trust_fraction_t
```

The requested adaptive filtering count is

```text
floor(alpha * epsilon_hat_t * nominal_batch_size)
```

Within the controlled candidate set, examples are ordered by the synthetic reference score `s_ref`; the lowest scores are filtered first. Fixed-q filters up to q low-trust candidates under the same candidate ordering. Model training (`src/training`) ranks candidates by policy-reference margin instead.
