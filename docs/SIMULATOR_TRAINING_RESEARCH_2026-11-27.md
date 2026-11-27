# Improving braking and map availability in simulator navigation

## Signed velocity helped a predictor imitate the teacher near the goal

Two vehicles can be 0.5 m from the goal at the same ground speed while one is approaching and the other is drifting away. Loquercio and colleagues gave their drone policy velocity, attitude and a reference direction along with depth observations. Our experiment gives the recurrent RGB and Stella policy two additional numbers derived from its existing ideal simulator telemetry. One describes how quickly it is closing the horizontal distance to the goal. The other describes how quickly it is moving left across that direction. [Author's description of the architecture](https://rpg.ifi.uzh.ch/docs/PhD21_Loquercio.pdf) · [Original research project](https://rpg.ifi.uzh.ch/AgileAutonomy.html)

A CPU-only quadratic ridge regression fit 100,203 teacher controls from 203 training routes, with normalization learned on training data. The comparisons used the same action labels, splits, quadratic features and fixed ridge penalty. The 140 validation route records covered 80 layout seeds disjoint from training and 20 layout families. Twenty seeds appeared in four route records each. The second comparison gave both predictors backward differences spanning up to five control steps, which tests how much explicit velocity adds when the predictor can already infer motion. Error is root mean squared error across the three normalized expert actions, averaged over controls.

| Validation controls | Current state | With signed velocity | State and 0.25 s history | History and signed velocity |
| --- | ---: | ---: | ---: | ---: |
| All 87,169 | 0.0614 | 0.0543 | 0.0503 | 0.0459 |
| 11,514 within 1 m | 0.1229 | 0.1005 | 0.0908 | 0.0776 |
| 5,823 in the teacher stop segment and closing above 0.08 m/s | 0.1225 | 0.1125 | 0.0960 | 0.0906 |

With history, signed velocity reduced the full-route prediction error on 122 of 140 routes and the within-one-metre error on 130 of 140. Pooled error fell in all 20 layout families for both measures. The probe used telemetry alone. The full model also has recurrent memory, RGB and maps. Its first action can change its next observation, so a lower error on recordings gives a reason to run the flight comparison. The v6 launcher isolates signed velocity while keeping original correction sampling and the 96-pixel map. The new trainable projection starts at zero and receives gradients through both inputs.

## More unique controls fit in the existing budget

DAgger uses expert actions in states that the learner actually visits. Our eight recovery recordings provide those interventions, alongside eight perturbed expert demonstrations. The distinction matters when selecting the next collection batch: states visited by a future GPS policy can differ from failures collected with the earlier policy. [DAgger paper](https://proceedings.mlr.press/v15/ross11a.html) · [Drone project with a DAgger rollout pipeline](https://github.com/uzh-rpg/agile_autonomy)

The existing combined recipe fills 50,100 of 100,203 slots per epoch from the 16 additional recordings, which contain 16,280 distinct expert controls. We replayed the 50 planned epoch orders using the actual train manifest ordering and compared a second recipe that limits each correction label to one appearance per epoch. Each recipe keeps the 229 pre-takeover actions out of the imitation loss.

| Per epoch | Existing combined | Capped correction replay |
| --- | ---: | ---: |
| Distinct recorded expert controls | 66,383 | 100,203 |
| Original routes represented, mean over 50 epochs | 104.2 | 170.8 |
| Jitter / recovery slots | 25,050 / 25,050 | 8,158 / 8,122 |

These are counts of exposure to the training data. The capped launcher uses v5 observations so its comparison with the original v5 run isolates the sampling change. Use the registered 60 simulator flights at each fifth epoch for both comparisons, and inspect full-course completions, collisions and arena exits alongside the historical index.

## Most missing Stella observations occurred before the first fix

Of 100,203 original training exposures, 36,952 had no tracked map. Of those, 36,317 (98.3%) came before the first fix, counting every exposure on flights that never initialized. Stella never tracked on 46 of the 203 routes. Once a route had a fix, only 635 further exposures were unavailable. This motivated testing initialization on the original JPEGs. Stella uses parallax and triangulation to initialize a monocular map. [Stella parameter reference](https://stella-cv.readthedocs.io/en/stable/parameters.html)

The pilot feeds identical 448-pixel JPEG exposures through the native engine at the recorded 20 Hz cadence. It measures tracking coverage, time to the first fix, deadline overruns and radial displacement error on scoreable tracked segments. The radial error fits scale on the first half of each lineage and scores the second. Directional pose error and policy flight scores need separate measurements.

Giving the initializer four seconds per anchor instead of two raised tracking from 67 to 129 of 653 exposures on six training clips. All 62 extra fixes came from one Crate Yard recording. On six independently selected validation clips, both settings tracked the same 448 of 894 exposures, with identical first-fix times per clip in both playback orders. The validation radial error was about 0.227 m per setting on the 225 scoreable frames. The study supports keeping the two-second setting in the staged training comparisons.

A second candidate kept the two-second anchor and lowered Stella's ORB feature extraction node size from 800 to 400, allowing more image features. On the same six training clips it tracked 412/653 exposures versus 67/653. We then froze the setting and selected six fresh validation clips from six different seeds, with two baseline, two late cross-track and two DAgger starts. Each recording contributed up to its first nine seconds at 20 Hz. The denser setting tracked 738/894 exposures versus 437/894 in both playback orders. Four routes gained coverage and two lost coverage. On Warehouse Aisles, tracked frames fell from 74 to 56 out of 87. The denser setting missed 20 frame deadlines versus 18 on the first pass and two versus one when playback order was reversed. These measurements cover a single local replay stream and do not establish edge throughput.

Use `python -m drone_nav.stella_anchor_pilot --help` for the paired replay. `--candidate-min-size 400` selects the denser extractor. `--candidate-first` reverses the alternating playback order. A model comparison using these maps would need the same extractor for recorded training maps and closed-loop evaluation. The two staged policy experiments use the existing map dataset so their results isolate the input and sampling changes.
