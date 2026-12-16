# When does the house coffee change?

The café serves regular by default. Six people in a row order decaf. Predicting decaf for the seventh customer sounds sensible. Should we also rewrite the menu?

This is a controlled binary simulation of a write rule. The reader observes orders and day boundaries. Only the scorer sees the actual menu. No transformer, dictionary or real customer data enters this experiment.

## Two places to put the evidence

Keep one bit for the house default. To predict the next order, consult the running majority of **earlier** orders today. On a tie, including the first order, use the stored bit. Reset the temporary counts overnight. To change the stored bit, require three consecutive days whose majorities disagree with it. An agreeing day resets the counter.

This rule treats nine correlated orders as one opportunity to reconsider the permanent attribute. It needs a boundary and an assumption about how long a local fashion lasts. We tested that assumption.

## Results with independent day effects

| Reader | Next order correct | Default correct | Harmful edits per 1,000 days | Days to adapt |
|---|---:|---:|---:|---:|
| Freeze default, use it for every guess | 50.29% | 50.45% | 0.00 | 7.84* |
| Freeze default, cache today | 83.15% | 50.45% | 0.00 | 7.84* |
| Overwrite after every order | 80.76% | 82.06% | 146.96 | 1.24 |
| Overwrite daily, cache today | 86.67% | 90.25% | 87.17 | 1.08 |
| Three contrary days, no cache | 79.84% | 97.23% | 0.89 | 3.58 |
| Three contrary days, cache today | 87.27% | 97.23% | 0.89 | 3.58 |
| Majority of five days, cache today | 87.28% | 97.33% | 4.24 | 2.95 |

Two comparisons isolate different effects. Adding a temporary cache to the three-day rule raises prediction accuracy by 7.43 percentage points and leaves the stored bit unchanged on every day. Requiring three contrary days instead of one prevents most harmful edits at a cost of 2.5 days of extra delay. The five-day rolling majority is competitive and recovers faster.

\* Adaptation is the first evening on which the bit is correct following a real menu change, counting the day of change as day one. We cap at 14 days and count misses separately. The frozen readers miss 300 of 570 changes and are already right for the other 270. Their mean does not imply they actually learn. Neither three-day reader misses a change under independent day effects.

## Failure case

If a local fashion lasts eight days, three contrary days can all come from the same event. Now the three-day rule gets the default right **88.07%** of the time, worse than daily replacement at **89.53%**. The direction of the comparison reverses in all 30 paired runs. Next-order accuracy also favors daily replacement, 88.31% versus 87.66%.

Even identical observations can reward opposite rules. On the original streams, suppose we ask for today's popular drink instead of the menu. Reading the same end-of-day bit now gives daily replacement 99.92% accuracy and the three-day rule 88.42%. To choose what to consolidate, we need to say which fact the field should preserve.

## Protocol

- Thirty seeds generate 60,683 days and 546,147 orders per condition. Each stream starts with a known default of zero and has 20 alternating menu periods, each uniformly 64–136 days. The reader never sees the period boundaries.
- Draw a temporary reversal with probability 0.10 once per day or once per consecutive block of eight days. The local favorite is the menu bit XOR that reversal. Each of nine orders independently disagrees with the favorite with probability 0.10. The two experiments share menu durations and order noise. All readers see identical observations within an experiment.
- The scorer tests the stored bit after each day. A harmful edit means the bit starts the day correct for the current menu and ends wrong. Within-day flips that cancel do not count. The five-day window starts padded with the initial default. The two- and four-day variants are in the full output. Scores pool counts across seeds.
- The experiment gives the system clear boundaries and a binary choice. It does not infer synonyms, source independence or the truth of a sentence. The threshold is a design choice.

[Script](gate.py) · [Per-seed counts](raw.csv) · [Pooled results](summary.txt)

Run with Python 3.10 or newer from this directory.

```sh
python3 gate.py > raw.csv 2> summary.txt
```
