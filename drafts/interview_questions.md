# Interview questions, with short answers to learn and then put in your own words

## The basics
1. **Why exchangeability?** Split conformal ranks the new score among the calibration scores. If the points are exchangeable every rank is equally likely, which gives the guarantee. Under shift the new point is not a typical member, so the ranks are not uniform.
2. **Which order statistic with n=200, alpha=0.1?** ceil(201 x 0.9) = the 181st smallest score. The +1 is the unseen test point.
3. **Why can an interval be infinite?** The test point's own weight sits at +infinity. If it exceeds 10% of the total weight, the calibration scores cannot reach 90%.

## Goal 2: the rule of thumb
1. **Why did the effective-size rule fail?** It depends on an average of the weights; infinite intervals depend on how often a weight passes a threshold, about n/9. Different tails can share an average.
2. **Is your tail formula a discovery?** No. It follows directly from the definition of the weighted quantile. What I did was test it and use it to show where my rule broke.
3. **Why can variance shift have zero effective size and still work?** E_Q[w] is infinite once the spread reaches sqrt(2), but only a few percent of points have weights above n/9.

## Goal 3: clipping
1. **What do you lose by clipping?** The guarantee. You target a different distribution from Q.
2. **Why is overall coverage misleading here?** The loss is concentrated on the points that were infinite before.
3. **When did clipping help?** When the fitted ratio's tail was wrong (California). From inputs alone you cannot easily tell which case you are in.

## Goal 4: CQR
1. **What is the score?** max(lo(x) - y, y - hi(x)). It is negative when y is inside the quantile band.
2. **Why are infinite intervals the same as with residuals?** They depend only on the weights.
3. **Does CQR give conditional coverage?** No. It improved the noisy group (61% to 84% without shift) but that is still below 90%.

## Goal 5: diagnostics
1. **Why is Kish's estimate optimistic?** A finite calibration sample rarely contains the large weights. The true ratio shows the same optimism, so it is not the classifier.
2. **Why use the test inputs?** E_Q[w] = E_P[w^2], and test inputs land where the large weights are.
3. **When does your check fail?** Variance shift with spread 2: it predicts almost no infinite intervals at n=5000, the truth is 3%.

## Hard questions to prepare for
1. **What did you do, and what did the AI do?** Answer truthfully. Be ready to open any script and explain it, or to rerun one experiment with a changed setting.
2. **What surprised you?** Pick one result you have reproduced yourself.
3. **What would you do next?** A dataset with real dates, and detecting a change in y given x.
