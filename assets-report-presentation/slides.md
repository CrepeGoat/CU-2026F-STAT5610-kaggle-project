

# visualization

![[predictor-pairwise-plots.png]]

---
## $x _{1}$ doesn't look so good, Mr. Stark

![[x1-distr.png]]

Clear piecewise behavior across x1 = 0

-> manually set as a categorical predictor:

$$
X _{1a} := \mathbb{1} \lbrace X _{1} \geq 0\rbrace
$$

<!--
\*we don’t have to include this term for random forests - they’ll find an appropriate division by design
-->

---

## interactions

![[cond-corr-y=0.png]]

![[cond-corr-y=1.png]]

<!--
- Notable relations that are different based on Y - 1/7, 3/6, 4/6, 5/6, 5/7, 7/9
	- -> models that don’t permit interactions will miss some signal
- 1a/7 is stronger than 1/7
-->

---

# simplest model - just categoricals

$$
\begin{align}
\Pr \left(Y = 1 \mid \underline{X} = \underline{x}\right)
	&= \frac
		{\Pr \left(Y = 1, \underline{X} = \underline{x}\right)}
		{\Pr \left(\underline{X} = \underline{x}\right)}
		\\
	\\
	&\approx \frac
		{\text{count} _{\text{train}} \left(Y = 1, \underline{X} = \underline{x}\right)}
		{\text{count} _{\text{train}} \left(\underline{X} = \underline{x}\right)}
		\\
\end{align}
$$

![[model1-cdf.png]]

![[model1-f-scores.png]]

<!--
- dirt-simple model
	- nothing to go wrong -> high reliability
	- won't be ground-breaking -> should be our lowest-performing model
- bi-modality in prob. CDF - what does that mean?
-->

---

# "forward-search" for interactions

algorithm change:
- consider adding each predictor to the model
- ALSO consider adding each predictor to *each existing tensor group*


- \# of predictor combos for GLM's $= 2^{p}$
- \# of predictor combos for GAM's w/ interactions $\approx 2^{\left(2^{p}\right)}$

<!--
- best subset selection is ideal & feasible for GLM's
- not feasible for GLM's
-->

# GAM w/ interactions

- did \*part of a "forward search"
- non-linearity via (natural) splines

![[model4.3-cdf.png]]

<!--
- splines are very expensive to train under interactions
-->


---
# extra - calculating the threshold

---

https://www.desmos.com/calculator/q47pfwpmq4

---
# "while you were doing \_\_ I studied the F-score"

> Given probabilities for positive responses, how do we make predictions?

results:

1. optimal strategies will use a threshold
2. optimal threshold equations:

$$
T^{*} = \frac{1}{2} F _{1}^{*}
$$

3. estimating the optimal threshold:

$$
\begin{align}
T^{*}
	&= \frac
		{\int _{T^{*}}^{1} p \ f _{P} (p) \ dp}
		{
			\left(
				\int _{T^{*}}^{1} f _{P} (p) \ dp
			\right)
			+ 
			\left(
				\int _{0}^{1} p \ f _{P} (p) \ dp
			\right)
		}
		\\
	&\approx \frac
		{\sum _{i = 1}^{k} p _{\sigma (i)}}
		{k + \sum _{i = 1}^{n} p _{i}}
		\\
\end{align}
$$

-> these hold ***IFF the probabilities are correct***

---

## aside: MC simulations

$$
\begin{align}
p _{i} &= \Pr \left(Y = 1 \mid \underline{X} = \underline{x}\right) \\
\\
Y _{i} &\sim \text{Bernoulli}(p _{i})
\end{align}
$$

```python
y_i_sim = np.random.binomial(n=1, p=p_model)
```


---
## checking probability correctness

| quantity               | calculation                    | model probs. | threshold | responses / CV | other                                 |
| ---------------------- | ------------------------------ | :----------: | :-------: | :------------: | ------------------------------------- |
| response likelihoods   | MC-simulated empirical CI      | ✓            |           |                |                                       |
|                        | likelihood of actual responses |              |           |       ✓        |                                       |
| prob. of pos. response | unconditional prob.            |              |           |                | training sample average               |
|                        | average conditional prob.      | ✓            |           |                |                                       |
| **F-score**            | theoretically optimal          | ✓            |    \*     |                |                                       |
|                        | MC-simulated empirical CI      | ✓            |    \*     |                |                                       |
|                        | upper bound                    | ✓            |     ✓     |                | training & prediction sample averages |
|                        | CV estimate                    |              |           |       ✓        |                                       |
|                        | **reported from Kaggle**       | ✓            |     ✓     |                | **Kaggle score**                      |

<!--
techniques:

- Monte-Carlo - used for simulating responses from model probabilities -> can generate empirical CI's

notes:

- "theoretical F-score" and "MC-simulated F-score" are both derived from probabilities -> these are always consistent (at least they are in our work)
- "max F-score" and "reported F-score" both require predictions, which both require the probabilities and a threshold in order to generate
- "reported F-score" is THE ONLY measure that uses the test data
	- **if all checks pass and the reported Kaggle score check fails, maybe the test data is different from the training data**
-->


---

## ~~checking probability correctness~~ we did our best `¯\_(ツ)_/¯`

| quantity                 | calculation                        | model probs. | threshold | responses / CV | other                                 |
| ------------------------ | ---------------------------------- | :----------: | :-------: | :------------: | ------------------------------------- |
| ~~response likelihoods~~ | ~~MC-simulated empirical CI~~      |    ~~✓~~     |           |                |                                       |
|                          | ~~likelihood of actual responses~~ |              |           |     ~~✓~~      |                                       |
| prob. of pos. response   | unconditional prob.                |              |           |                | training sample average               |
|                          | average conditional prob.          |      ✓       |           |                |                                       |
| **F-score**              | theoretically optimal              |      ✓       |    \*     |                |                                       |
|                          | MC-simulated empirical CI          |      ✓       |    \*     |                |                                       |
|                          | ~~upper bound~~                        |      ~~✓~~       |     ~~✓~~     |                | ~~training & prediction sample averages~~ |
|                          | CV estimate                        |              |           |       ✓        |                                       |
|                          | **reported from Kaggle**           |      ✓       |     ✓     |                | **Kaggle score**                      |

---

## how to proceed

```d2
direction: right

is-correct: "are the probs.\nconsistent?"
is-correct.shape: diamond

"check prob.\nconsistencies" -> is-correct

is-correct -> "use theoretically\nopt. threshold": yes

"use theoretically\nopt. threshold".style: {
  fill: "lightgreen"
}

t-search: "manual search" {
  direction: down

  trial: "try threshold in CV\n& calculate F-score"
  error: "compare to other\nF-scores"

  trial -> error
  trial <- error

  style.fill: "pink"
}

is-correct -> t-search: no
t-search -> "empirically\nopt. threshold"
```

<!--
- non-consistent probabilities sus (if your model didn't optimize for probabilities... then what was it learning?)
- -> make sure the model optimizes for correct probabilities
	- choose a good objective function?
-->


---

# future work

- better evaluation of methods
- use RF's to investigate less performant methods
- ensemble methods
- better visualization (t-SNE)


<!--
- our random forest model predicts better than GAM's
	- -> use diff between the two as error, and analyze locality of error
	- can't do just w/ responses; need to compare prob. against prob.
-->


---

$$
\begin{align*}
\log \left(\frac{Y}{1 - Y}\right)
	&= \beta _{0} + \sum _{j = 1}^{p} \beta _{j} X _{j} + \varepsilon
\end{align*}
$$


$$
1 - \left(1 - \frac{1}{n}\right)^{n}
	\stackrel{n \to \infty}{\longrightarrow} 1 - \frac{1}{e}
$$


$$
\begin{align*}
\log \left(\frac{Y}{1 - Y}\right)
	&= \beta _{0} + \sum _{j = 1}^{p} f _{j} \left(X _{j}\right) + \varepsilon
\end{align*}
$$
