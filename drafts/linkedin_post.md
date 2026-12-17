# LinkedIn draft (figure to attach: families.png)

A model that promises "90% of outcomes fall in this range" can quietly stop keeping that promise when new data look different from old data. In my test, coverage fell to 67% and nothing in the output warned about it.

There is a known fix, weighted conformal prediction (Tibshirani et al., 2019). I spent a project measuring when it works and what it costs.

What I found:
- It restores coverage, but sometimes answers "I cannot bound this" for some points.
- My own rule of thumb for predicting how often was the wrong quantity. Tested on more kinds of shift, it was far too pessimistic. What matters is how extreme the largest weights get.
- A small error in the estimated weights made results worse than doing nothing.
- A geographic test that looked like a changed relationship was mostly a model extrapolating. Reviewer feedback caught that.

The most useful moment was seeing my first conclusion break. The figure shows it: four shifts that my rule called identical, behaving very differently.

I built this with help from an AI coding assistant. Code, data and limits are all in the repository: [link]

#MachineLearning #Statistics #DataScience
