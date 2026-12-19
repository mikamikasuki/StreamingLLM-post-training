# Original panel and Table 1

Use the environment in README.md. Replay the policy-visited training states and check revision provenance before optimization.

~~~bash
python workshop/replay_rows.py
for seed in 172 172002 172003 172004; do
    python first_train.py B "$seed"
done
~~~

The supervised controller B uses four rounds of 1,024 examples, 256 updates total. All four optimization seeds reuse the same original visitation pool and sample order. The paired counterpart D contributes only the post-edit coverage count. The CPU replay checks applied operations, delivered packets, draft version and target before counting a supervised commit. Input fragments retain only the fields needed to reconstruct the sampler. No new policy sampling is used for replications.

# Evaluation

The original sealed panel contains 64 worlds, including 56 dynamic worlds and 128 scheduled corrections. The cost panel contains 64 worlds on 32 paired layouts. Inputs are included in workshop/sealed and workshop/cost.

~~~bash
export PYTHONPATH=.:sim:workshop:workshop/cost

python first_cost.py original-X --output out/original/interrupt
python first_cost.py original-R --output out/original/structured
for arm in O X Y; do
  python first_cost.py "$arm" --output "out/cost/$arm"
done
for seed in 172 172002 172003 172004; do
  python first_cost.py B --seed "$seed" --checkpoint "out/first/B_${seed}/step256" --output "out/cost/B_${seed}"
done
~~~

The original panel uses scores.score_event and the cost panel uses episode10.measures. Runs use a single process. Hardware, timing and contention can affect outcomes. Historical counts may vary. The structured rule uses a fixed 25 ms minimum decision period.
